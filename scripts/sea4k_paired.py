"""Paired whole-video bootstrap on the complete, labeled SeaDronesSee UHD validation set."""

import argparse
import json
from pathlib import Path

import numpy as np


MODELS = {
    "B0-224": ("b0_full", "full"),
    "B0-448": ("b0_448", "full"),
    "B5": ("b5_ours", "learned"),
    "B5 tiled": ("tiled", "learned"),
}


def weighted_ap(y, scores, weights):
    """One row per resample. Tied scores all enter at the same threshold."""
    order = np.argsort(-scores, kind="stable")
    w = weights[:, order]
    positives = w * y[order]
    ends = np.r_[scores[order][:-1] != scores[order][1:], True]
    tp = positives.cumsum(axis=1)[:, ends]
    selected = w.cumsum(axis=1)[:, ends]
    precision = np.divide(tp, selected, out=np.zeros_like(tp, dtype=float), where=selected > 0)
    gains = np.diff(tp, prepend=0, axis=1)
    return (precision * gains).sum(axis=1) / tp[:, -1]


def load_rows(annotations, output, seed):
    data = json.loads(annotations.read_text())
    positive_class, = [c["id"] for c in data["categories"] if c["name"] == "swimmer"]
    source = {r["id"]: r["source"]["video"] for r in data["images"] if (r["width"], r["height"]) == (3840, 2160)}
    ids = np.array(sorted(source))
    videos, group = np.unique([source[i] for i in ids], return_inverse=True)
    positive_ids = {a["image_id"] for a in data["annotations"] if a["category_id"] == positive_class}
    y = np.isin(ids, list(positive_ids))
    scores, hits = {}, {}
    for name, (exp, policy) in MODELS.items():
        suffix = "full" if policy == "full" else "s1_rho0.5"
        file = output / f"sea4k-{exp}" / f"seed{seed}/fixations_val_{suffix}.npz"
        with np.load(file) as table:
            order = np.argsort(table[f"{policy}_id"])
            if not np.array_equal(ids, table[f"{policy}_id"][order]) or not np.array_equal(y, table[f"{policy}_label"][order]):
                raise ValueError(f"{file}: IDs or labels differ from the published UHD validation set")
            scores[name] = table[f"{policy}_score"][order]
            if not np.isfinite(scores[name]).all():
                raise ValueError(f"{file}: non-finite scores")
            if policy == "learned":
                valid = table[f"{policy}_has_target"][order]
                coverage = table[f"{policy}_coverage"][order]
                if not np.array_equal(valid, y) or not np.isfinite(coverage).all():
                    raise ValueError(f"{file}: invalid target data")
                hits[name] = coverage >= 0.5
    return y, group, len(videos), scores, hits


def run(args):
    y, group, n_video, scores, hits = load_rows(args.annotations, args.output, args.seed)
    rng = np.random.default_rng(args.bootstrap_seed)
    # The first row contains the empirical point estimate. Each remaining row
    # samples exactly n_video videos, retaining all their frames with multiplicity.
    counts = rng.multinomial(n_video, np.ones(n_video) / n_video, size=args.resamples)
    counts = np.vstack([np.ones(n_video, dtype=int), counts])
    ap_chunks = {name: [] for name in scores}
    hit_chunks = {name: [] for name in hits}
    for i in range(0, len(counts), 128):
        weights = counts[i:i+128, group]
        positives = weights[:, y].sum(1)
        valid = (positives > 0) & (weights.sum(1) > positives)
        weights = weights[valid]
        for name, score in scores.items():
            ap_chunks[name].append(weighted_ap(y, score, weights))
        for name, hit in hits.items():
            hit_chunks[name].append((weights[:, y] * hit[y]).sum(1) / positives[valid])
    ap = {name: 100*np.concatenate(values) for name, values in ap_chunks.items()}
    hit = {name: 100*np.concatenate(values) for name, values in hit_chunks.items()}
    n_valid = len(ap["B5"])-1
    lines = [
        "# SeaDronesSee paired comparisons by video", "",
        f"Seed {args.seed}, {len(y)} native 3840×2160 validation frames from {n_video} videos, "
        f"{y.sum()} positive and {(~y).sum()} negative. Positive prevalence is {100*y.mean():.2f}%, "
        "the AP of a constant score. The two B5 variants use the same checkpoint, one 128 px look and 100 local tokens.", "",
        "| Model | Swimmer AP (%) | Designated target hit (%) |", "|---|---:|---:|",
    ]
    for name in scores:
        h = f"{hit[name][0]:.2f}" if name in hit else "—"
        lines.append(f"| {name} | {ap[name][0]:.2f} | {h} |")
    lines += ["", "Differences are percentage points. A positive value favours the first model.", "",
              "| Metric | First model | Second model | Difference | Paired 95% interval |", "|---|---|---|---:|---:|"]
    pairs = [("AP", ap, a, b) for a, b in [("B5", "B0-224"), ("B5", "B0-448"), ("B5 tiled", "B0-224"),
                                            ("B5 tiled", "B0-448"), ("B5 tiled", "B5"), ("B0-448", "B0-224")]]
    pairs.append(("Designated hit", hit, "B5 tiled", "B5"))
    for metric, samples, a, b in pairs:
        diff = samples[a] - samples[b]
        lo, hi = np.percentile(diff[1:], [2.5, 97.5])
        digits = 4 if metric == "AP" else 2
        lines.append(f"| {metric} | {a} | {b} | {diff[0]:+.{digits}f} | [{lo:+.{digits}f}, {hi:+.{digits}f}] |")
    lines += ["", f"The percentile intervals use {n_valid:,} of {args.resamples:,} paired draws "
              f"(NumPy bootstrap seed {args.bootstrap_seed}). Each draw samples {n_video} whole source videos with "
              "replacement and recomputes pooled frame AP, grouping tied scores at the same threshold. "
              "Draws with a single observed class are excluded from all paired contrasts. Hit rate uses positive "
              "frames and counts a hit when the crop covers at least 50% of the largest swimmer annotation. "
              "Each whole-image baseline supplies an image score and has no fixation prediction.", "",
              "The hit contrast uses the model’s saved float32 coverage values and the inclusive 0.5 threshold. "
              "Three oracle grid placements lie on the exact half-coverage boundary and round below it in model "
              "evaluation. Those cases do not change the learned-policy contrast. The affected frame IDs and "
              "crop arithmetic are recorded in [the geometry census](SEA4K_GEOMETRY.md).", "",
              "Twenty-four source videos contain only positive UHD frames, four contain only negative frames, and "
              "two contain both labels. The pooled AP depends on those clip proportions. The intervals quantify "
              "variation across source videos for these trained weights. Training seeds are fixed.", "",
              "Reproduce from the repository root after the four full-validation evaluations.", "",
              '```sh', f'uv run python scripts/sea4k_paired.py --seed {args.seed} --bootstrap-seed {args.bootstrap_seed} '
              f'--resamples {args.resamples}', '```', ""]
    args.report.write_text("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, default=Path("input/datasets/seadronessee/annotations/instances_val.json"))
    p.add_argument("--output", type=Path, default=Path("output"))
    p.add_argument("--report", type=Path, default=Path("docs/SEA4K_PAIRED.md"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bootstrap-seed", type=int, default=0)
    p.add_argument("--resamples", type=int, default=10000)
    run(p.parse_args())
