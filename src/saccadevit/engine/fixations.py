"""Paired one-look diagnostics. Only the two oracle controls receive target coordinates."""

import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from ..data import build_loader
from ..models.saccade import SaccadeViT
from .common import autocast, device, load_for_eval

ORACLES = {"gt", "gt_exact"}


def coverage(crop, targets):
    """Fraction of each target inside the crop. Padded/absent targets score zero."""
    size = (torch.minimum(crop[:, None, 2:], targets[..., 2:])
            - torch.maximum(crop[:, None, :2], targets[..., :2])).clamp_min(0)
    area = (targets[..., 2:] - targets[..., :2]).clamp_min(0).prod(-1)
    return size.prod(-1) / area.clamp_min(1e-12)


def average_precision(y, score):
    """Positive-class average precision, grouping equal scores at the same threshold."""
    if not y.any() or y.all():
        return None
    order = np.argsort(-score, kind="stable")
    tp = np.cumsum(y[order])
    ends = np.r_[score[order][:-1] != score[order][1:], True]
    recall = tp[ends] / tp[-1]
    precision = tp[ends] / np.arange(1, len(y) + 1)[ends]
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def mean_on(values, mask):
    return float(values[mask].mean()) if mask.any() else None


@torch.inference_mode()
def collect(model, loader, cfg, dev, scale_index, rho):
    saccade = isinstance(model, SaccadeViT)
    policies = ["learned", "grid_center", "gt", "gt_exact"] if saccade else ["full"]
    rows = {p: [] for p in policies}
    binary = cfg.model.num_classes == 2
    offset = 0
    for batch in loader:
        img = batch["image"].to(dev)
        y, gt = batch["label"], batch["box"]
        all_boxes = batch.get("all_boxes", gt[:, None])
        valid = (gt[:, 2:] > gt[:, :2]).all(1)
        height, width = img.shape[-2:]
        size_px = ((gt[:, 2:] - gt[:, :2]).clamp_min(0) * gt.new_tensor([width, height])).prod(1).sqrt()
        ids = batch.get("image_id", torch.arange(offset, offset + len(y)))
        offset += len(y)
        for policy in policies:
            # No oracle for negative frames. Never feed annotations to an ordinary predictor.
            keep = valid if policy in ORACLES else torch.ones_like(valid)
            if not keep.any():
                continue
            kwargs = {}
            if policy in ORACLES:
                kwargs = {"box": gt[keep].to(dev), "parts": batch["parts"][keep].to(dev)}
            with autocast(cfg, dev):
                x = img[keep.to(dev)] if policy in ORACLES else img
                if saccade:
                    r = model(x, policy=policy, k=1, keep_ratio=rho, scale_index=scale_index,
                              return_boxes=True, **kwargs)
                    logits = r.logits[-1].float().cpu()
                    boxes = r.boxes[0].float().cpu()
                else:
                    logits = model(x).float().cpu()
            values = {"id": ids[keep], "label": y[keep], "pred": logits.argmax(1),
                      "size_px": size_px[keep], "target": gt[keep], "has_target": valid[keep]}
            if binary:
                values["score"] = logits.softmax(1)[:, 1]
            if saccade:
                values.update(crop=boxes, coverage=coverage(boxes, gt[keep, None]).squeeze(1),
                              any_coverage=coverage(boxes, all_boxes[keep]).amax(1),
                              tokens=torch.full((len(boxes),), r.tokens[0]))
            rows[policy].append(values)
    if not offset:
        raise ValueError("No samples in the requested split")
    return {p: {key: torch.cat([v[key] for v in batches]).numpy() for key in batches[0]}
            for p, batches in rows.items() if batches}


def summarize(rows):
    summary = {}
    for policy, data in rows.items():
        y, pred = data["label"], data["pred"]
        valid = data["has_target"]
        correct = pred == y
        res = {"n": len(y), "targets": int(valid.sum()), "accuracy": float(correct.mean())}
        if "score" in data and policy not in ORACLES:
            res.update(pos=int(y.sum()), ap=average_precision(y, data["score"]),
                       recall=mean_on(correct, y == 1), specificity=mean_on(correct, y == 0))
        if "coverage" in data:
            hit = data["coverage"] >= 0.5
            res.update(hit=mean_on(hit, valid), any_hit=mean_on(data["any_coverage"] >= 0.5, valid),
                       acc_on_hit=mean_on(correct, valid & hit), acc_on_miss=mean_on(correct, valid & ~hit),
                       tokens=int(data["tokens"][0]))
        bins = {}
        for name, lo, hi in [("under32", 0, 32), ("32to64", 32, 64), ("64plus", 64, np.inf)]:
            mask = valid & (data["size_px"] >= lo) & (data["size_px"] < hi)
            item = {"n": int(mask.sum()), "accuracy": mean_on(correct, mask)}
            if "coverage" in data:
                item["hit"] = mean_on(hit, mask)
            bins[name] = item
        res["size_bins"] = bins
        summary[policy] = res
    return summary


def run(cfg, split):
    if split not in ("val", "test"):
        raise ValueError("Use a deterministic validation or test split for paired fixation measurements")
    dev = device()
    model = load_for_eval(cfg, dev)
    scale = int(cfg.eval.get("scale_index", 2))
    rho = cfg.eval.keep_ratio
    saccade = isinstance(model, SaccadeViT)
    if saccade and not 0 <= scale < len(cfg.model.scales):
        raise ValueError("eval.scale_index must reference a configured local crop")
    loader = build_loader(cfg, split, *model.backbone.norm_stats, batch_size=cfg.eval.batch_size)
    rows = collect(model, loader, cfg, dev, scale, rho)
    metrics = summarize(rows)
    run_info = {"split": split, "seed": cfg.seed, "checkpoint": str(cfg.eval.ckpt),
                "side_px": int(cfg.model.scales[scale]) if saccade else None,
                "keep_ratio": rho if saccade else None, "metrics": metrics}
    out = Path(cfg.out_dir)
    out.mkdir(exist_ok=True, parents=True)
    name = f"fixations_{split}_s{scale}_rho{rho}" if saccade else f"fixations_{split}_full"
    np.savez_compressed(out / f"{name}.npz", **{f"{p}_{k}": v for p, row in rows.items() for k, v in row.items()})
    (out / f"{name}.json").write_text(json.dumps(run_info, indent=2, allow_nan=False))
    OmegaConf.save(cfg, out / f"{name}.yaml")
    table = [f"# {cfg.name} · {split} · seed {cfg.seed}", "",
             "| Policy | Images | Accuracy (%) | AP (%) | Designated target hit (%) | Any target hit (%) |",
             "|---|---:|---:|---:|---:|---:|"]
    for p, row in metrics.items():
        cells = [f"{100 * row[k]:.2f}" if row.get(k) is not None else "—" for k in ("accuracy", "ap", "hit", "any_hit")]
        table.append(f"| {p} | {row['n']} | " + " | ".join(cells) + " |")
    table += ["", "A hit covers at least half of the target area. Oracle rows include only annotated target images."]
    (out / f"{name}.md").write_text("\n".join(table) + "\n")
    print("\n".join(table))
    return run_info
