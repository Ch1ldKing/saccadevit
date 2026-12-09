"""Paired vehicle-box masking on DOTA: every small-vehicle box (difficult included) vs matched sham masks.

Pilot: the 109-scene 4K-tier validation cohort (annotations from the datasets-server pages).
Full scale (--split test): the dotafull test split, annotations from the manifest's boxes/difficult_boxes.
Full-image models score the image once; saccade models (a policy_budget config) score the last of K learned looks."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch

from prepare_dota4k import REV, fetch_page
from sea4k_paired import weighted_ap
from saccadevit.engine.common import disable_tf32
from saccadevit.config import load_config
from saccadevit.data.dota import DOTA
from saccadevit.models import build_model
from saccadevit.models.saccade import SaccadeViT

SHAMS = 3


def groups(boxes):
    """Connected components of overlapping pixel rectangles, largest union extents first."""
    remaining = set(range(len(boxes)))
    components = []
    while remaining:
        group = [remaining.pop()]
        for i in group:
            lo = np.maximum(boxes[i, :2], boxes[:, :2])
            hi = np.minimum(boxes[i, 2:], boxes[:, 2:])
            neighbors = remaining.intersection(np.flatnonzero((hi > lo).all(1)))
            remaining.difference_update(neighbors)
            group.extend(sorted(neighbors))
        components.append(boxes[group])
    return sorted(components, key=lambda b: -int(np.prod(b[:, 2:].max(0) - b[:, :2].min(0))))


def mask_boxes(mask, boxes):
    for x1, y1, x2, y2 in boxes:
        mask[y1:y2, x1:x2] = True


def sham_mask(target, components, content, rng):
    """Translate each component rigidly inside content, clear of target and earlier sham pixels."""
    sham = np.zeros_like(target)
    left, top, right, bottom = content
    for boxes in components:
        origin = boxes[:, :2].min(0)
        end = boxes[:, 2:].max(0)
        w, h = end - origin
        support = np.zeros((h, w), dtype=bool)
        mask_boxes(support, boxes - np.tile(origin, 2))
        lo = np.array([left, top])
        hi = np.array([right - w, bottom - h])
        # Prefer local background; broaden the search for parked-vehicle clusters.
        step = max(8, np.median(boxes[:, 2:] - boxes[:, :2]))
        angles = rng.uniform(-np.pi, np.pi, (7, 16))
        radii = step * 2 ** np.arange(7)[:, None]
        near = origin + np.rint(np.stack([np.cos(angles)*radii, np.sin(angles)*radii], -1)).astype(int).reshape(-1, 2)
        candidates = np.concatenate([near, rng.integers(lo, hi + 1, size=(384, 2))])
        for x, y in candidates[((candidates >= lo) & (candidates <= hi)).all(1)]:
            dest = np.s_[y:y+h, x:x+w]
            if not (target[dest] & support).any() and not (sham[dest] & support).any():
                sham[dest] |= support
                break
        else:
            raise ValueError(f"No matched placement for component starting at {origin}")
    if (target & sham).any() or target.sum() != sham.sum():
        raise ValueError("Sham overlap or unequal masked area")
    return sham


def geometry(row, objects, width, height):
    boxes = [(b, d) for c, b, d in zip(objects["category"], objects["bbox"], objects["difficult"]) if c == 10]
    if [b for b, d in boxes if not d] != row["boxes"]:
        raise ValueError(f"Manifest and non-difficult annotations differ for {row['id']}")
    w, h = row["width"], row["height"]
    s = min(width/w, height/h)
    rw, rh = round(w*s), round(h*s)
    x, y = (width-rw)//2, (height-rh)//2
    bounds = np.array([x, y, x+rw, y+rh])
    xywh = np.array([b for b, _ in boxes]).reshape(-1, 4)
    lo = np.floor(xywh[:, :2] * [rw/w, rh/h]).astype(int) + [x, y]
    hi = np.ceil((xywh[:, :2] + xywh[:, 2:]) * [rw/w, rh/h]).astype(int) + [x, y]
    boxes_px = np.concatenate([np.maximum(lo, bounds[:2]), np.minimum(hi, bounds[2:])], 1)
    if (boxes_px[:, 2:] <= boxes_px[:, :2]).any():
        raise ValueError(f"Empty transformed box in {row['id']}")
    return boxes_px, sum(bool(d) for _, d in boxes), bounds


def masked_image(image, mask):
    masked = image.clone()
    masked[:, torch.from_numpy(mask)] = 128
    return masked


def manifest_objects(row):
    """The datasets-server `objects` layout rebuilt from a full-protocol manifest row (small vehicles only)."""
    boxes = row["boxes"] + row["difficult_boxes"]
    return {"category": [10] * len(boxes), "bbox": boxes, "difficult": [False] * len(row["boxes"]) + [True] * len(row["difficult_boxes"])}


@torch.inference_mode()
def evaluate(cfg, cache, device="cpu", split="val"):
    # Load every trained parameter strictly. No external pretrained weights are needed.
    cfg.model.pretrained = False
    model = build_model(cfg.model)
    model.load_state_dict(torch.load(cfg.eval.ckpt, map_location="cpu", weights_only=True)["model"], strict=True)
    model.to(device).eval()
    ds = DOTA(cfg.data.root, split, cfg.data.img_size, *model.backbone.norm_stats, image_width=cfg.data.get("image_width") or 3840)
    pages, rows = {}, []
    for i, row in enumerate(ds.rows):
        source = ds[i]["image"]

        def score(img):
            x = img[None].to(device)
            if isinstance(model, SaccadeViT):
                logits = model(x, policy="learned", greedy=True, k=cfg.model.k_max, keep_ratio=cfg.eval.keep_ratio,
                               scale_index=cfg.eval.scale_index).logits[-1]
            else:
                logits = model(x)
            return logits.float().softmax(-1)[0, 1].item()

        orig = score(source)
        target_score, shams = orig, [orig] * SHAMS
        easy, difficult, pixels = len(row["boxes"]), 0, 0
        if easy:
            if "difficult_boxes" in row:
                objects = manifest_objects(row)
            else:
                page = (row["id"] // 50) * 50
                if page not in pages:
                    pages[page] = fetch_page(cache, "validation", page)
                raw = pages[page][row["id"] - page]
                if raw["row_idx"] != row["id"] or (raw["row"]["width"], raw["row"]["height"]) != (row["width"], row["height"]):
                    raise ValueError("Source image and manifest are misaligned")
                objects = raw["row"]["objects"]
            boxes, difficult, content = geometry(row, objects, ds.width, ds.height)
            target = np.zeros(source.shape[-2:], dtype=bool)
            mask_boxes(target, boxes)
            components = groups(boxes)
            target_score = score(masked_image(source, target))
            pixels = int(target.sum())
            shams = []
            for rep in range(SHAMS):
                sham = sham_mask(target, components, content, np.random.default_rng([0, row["id"], rep]))
                shams.append(score(masked_image(source, sham)))
        rows.append(dict(id=row["id"], positive=bool(easy), easy_boxes=easy, difficult_boxes=difficult,
                         pixels_each=pixels, original=orig, target=target_score, shams=shams))
    return rows


def reference_agreement(rows, path):
    with np.load(path) as reference:
        ids = [r["id"] for r in rows]
        y = [r["positive"] for r in rows]
        if not np.array_equal(reference["full_id"], ids) or not np.array_equal(reference["full_label"], y):
            raise ValueError("Different cohort in the archived predictions")
        scores = np.array([r["original"] for r in rows])
        return {"max_abs_score_difference": float(np.abs(scores-reference["full_score"]).max()),
                "different_decisions": int(((scores >= .5) != reference["full_pred"]).sum())}


def summarize(rows):
    y = np.array([r["positive"] for r in rows])
    scores = {k: np.array([r[k] for r in rows]) for k in ("original", "target", "shams")}
    scores = {"original": scores["original"], "target": scores["target"], **{
        f"sham{i}": s for i, s in enumerate(scores["shams"].T)}}
    # Resample images within each class, keeping conditions paired and prevalence fixed.
    rng = np.random.default_rng(0)
    weights = np.ones((10001, len(y)), dtype=int)
    for mask in (y, ~y):
        n = int(mask.sum())
        weights[1:, mask] = rng.multinomial(n, np.full(n, 1/n), size=len(weights)-1)
    ap = {k: weighted_ap(y, v, weights) for k, v in scores.items()}
    prob = {k: weights[:, y] @ v[y] / y.sum() for k, v in scores.items()}
    def interval(v):
        return [float(v[0]), *np.percentile(v[1:], [2.5, 97.5]).tolist()]
    def effect(table):
        sham = np.mean([table[f"sham{i}"] for i in range(SHAMS)], axis=0)
        return {"original_minus_target": interval(table["original"]-table["target"]),
                "original_minus_sham": interval(table["original"]-sham),
                "sham_minus_target": interval(sham-table["target"])}
    positive = [r for r in rows if r["positive"]]
    return dict(n=len(y), positive=int(y.sum()), easy_boxes=sum(r["easy_boxes"] for r in rows),
                difficult_boxes=sum(r["difficult_boxes"] for r in rows), matched_shams=SHAMS,
                pixels_per_condition=sum(r["pixels_each"] for r in rows),
                nonempty_matched_scenes=sum(r["pixels_each"] > 0 for r in positive),
                target_changed_score_scenes=sum(r["target"] != r["original"] for r in positive),
                ap={k: float(v[0]) for k,v in ap.items()}, positive_mean_score={k: float(v[0]) for k,v in prob.items()},
                positive_recalled_at_0_5={k: int((v[y] >= .5).sum()) for k,v in scores.items()},
                ap_effect_ci=effect(ap), positive_score_effect_ci=effect(prob))


def result_table(summary, device="cpu", title="B0-224 vehicle masking on DOTA-4K", what="one frozen seed-0 checkpoint"):
    lines = [f"# {title}", "",
             f"Supplementary {device.upper()} FP32 evaluation on letterboxed DOTA-v1.5 validation images, "
             f"{what}. Each sham translates groups of overlapping real boxes. "
             "All translated pixels stay inside scene content and outside every target mask. "
             "Negative images are unchanged in every condition.", "",
             "| Condition | Positive-class AP (%) | Mean positive score (%) | Positives recalled |",
             "|---|---:|---:|---:|"]
    for key, name in [("original", "Original"), ("target", "Vehicle boxes"),
                      *[(f"sham{i}", f"Sham {i+1}") for i in range(SHAMS)]]:
        lines.append(f"| {name} | {100*summary['ap'][key]:.2f} | {100*summary['positive_mean_score'][key]:.2f} "
                     f"| {summary['positive_recalled_at_0_5'][key]} / {summary['positive']} |")
    lines += ["", f"{summary['nonempty_matched_scenes']} positive scenes among {summary['n']} images. "
              f"The intervention covers {summary['easy_boxes']:,} non-difficult and "
              f"{summary['difficult_boxes']:,} difficult small-vehicle boxes. Each condition fills exactly "
              f"{summary['pixels_per_condition']:,} UHD pixels across these scenes, with RGB (128, 128, 128).",
              "", "| Mean sham minus vehicle-box masking | Difference (pp) | Paired 95% CI (pp) |",
              "|---|---:|---:|"]
    for key, name in [("ap_effect_ci", "AP"), ("positive_score_effect_ci", "Positive score")]:
        est, lo, hi = summary[key]["sham_minus_target"]
        lines.append(f"| {name} | {100*est:+.3f} | [{100*lo:+.3f}, {100*hi:+.3f}] |")
    lines += ["", "Uncertainty resamples positive and negative scenes separately in pairs "
              "(10,000 draws, seed 0). Sham metrics are averaged across three placements within each draw."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/exp/dota4k/b0_full.yaml")
    parser.add_argument("--cache", type=Path, default=Path("input/datasets/dota4k/rows"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--split", default="val", help="val (pilot cohort) or test (dotafull)")
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. seed=1")
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    cfg = load_config(args.config, args.overrides)
    torch.set_num_threads(4)
    if args.device == "cuda":
        disable_tf32(torch.device(args.device))
    rows = evaluate(cfg, args.cache, args.device, args.split)
    summary = summarize(rows)
    output = Path(cfg.out_dir)
    prior = output / "fixations_val_full.npz"
    if prior.is_file():
        summary["prior_gpu_reference"] = reference_agreement(rows, prior)
    result = dict(device=args.device, precision="float32", torch_version=str(torch.__version__),
                  hardware=torch.cuda.get_device_name() if args.device == "cuda" else platform.machine(),
                  cuda_version=torch.version.cuda if args.device == "cuda" else None, annotation_revision=REV,
                  checkpoint=str(cfg.eval.ckpt), sha256=hashlib.sha256(Path(cfg.eval.ckpt).read_bytes()).hexdigest(),
                  config=args.config, bootstrap="10000 scene-stratified paired draws; percentile 95%; seed 0",
                  fill_rgb=[128,128,128], summary=summary, images=rows)
    output.mkdir(parents=True, exist_ok=True)
    stem = f"vehicle_masking_{args.split}" + ("_cuda" if args.device == "cuda" else "")
    path = output / f"{stem}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    title = "B0-224 vehicle masking on DOTA-4K" if args.split == "val" else f"{cfg.name} vehicle masking, DOTA {args.split} split"
    (output / f"{stem}.md").write_text(result_table(summary, args.device, title, f"seed {cfg.seed}, `{cfg.eval.ckpt}`"))
    print(json.dumps(summary, indent=2))
