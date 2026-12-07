"""Re-evaluate archived DOTA scene rankings and the Canvas resolution-by-fixation interaction."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from sea4k_paired import MODELS, weighted_ap
from saccadevit.engine.stats import paired_bootstrap


def aligned(arrays, policy, ids, labels):
    order = np.argsort(arrays[f"{policy}_id"])
    if not np.array_equal(arrays[f"{policy}_id"][order], ids) or not np.array_equal(arrays[f"{policy}_label"][order], labels):
        raise ValueError(f"IDs or labels differ for {policy}")
    return order


def dota(root, annotations, n, bootstrap_seed):
    source = json.loads(annotations.read_text())
    eligible = sorted((r for r in source if not r["difficult_only"]), key=lambda r: r["id"])
    ids = np.array([r["id"] for r in eligible])
    y = np.array([bool(r["boxes"]) for r in eligible])
    if len(np.unique(ids)) != len(ids) or y.all() or not y.any():
        raise ValueError("Expected distinct native validation scenes containing both classes")
    sources, rows, models, scores = {}, {}, {}, {}
    for name, (exp, policy) in MODELS.items():
        suffix = "s1_rho0.5" if policy == "learned" else "full"
        path = root / f"dota4k-{exp}/seed0/fixations_val_{suffix}.npz"
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as arrays:
            order = aligned(arrays, policy, ids, y)
            score, pred = (arrays[f"{policy}_{key}"][order] for key in ("score", "pred"))
            if not np.isfinite(score).all() or not np.isin(pred, [0, 1]).all():
                raise ValueError(f"Invalid scores or predictions in {path}")
            scores[name] = score
            rows[name] = {"pred": pred.tolist(), "score": score.tolist()}
            models[name] = {"tp": int((y & (pred == 1)).sum()), "tn": int((~y & (pred == 0)).sum()),
                            "fp": int((~y & (pred == 1)).sum()), "fn": int((y & (pred == 0)).sum())}
            if policy == "learned":
                hit = arrays["learned_any_coverage"][order] >= 0.5
                models[name]["tp_with_any_hit"] = int((hit & y & (pred == 1)).sum())
    pairs = [("B5", "B0-224"), ("B5", "B0-448"), ("B5 tiled", "B5"), ("B5 tiled", "B0-224"), ("B5 tiled", "B0-448")]
    result = {}
    for scheme in ("scene", "class_stratified_scene"):
        rng = np.random.default_rng(bootstrap_seed)
        w = np.empty((n + 1, len(y)), dtype=np.uint16)
        w[0] = 1
        strata = [np.ones(len(y), dtype=bool)] if scheme == "scene" else [y, ~y]
        for mask in strata:
            count = mask.sum()
            w[1:, mask] = rng.multinomial(count, np.full(count, 1.0 / count), size=n)
        positives = w[:, y].sum(1)
        w = w[(positives > 0) & (positives < len(y))]
        ap = {name: np.concatenate([weighted_ap(y, score, w[i:i+256]) for i in range(0, len(w), 256)])
              for name, score in scores.items()}
        comparisons = []
        for a, b in pairs:
            diff = 100 * (ap[a] - ap[b])
            lo, hi = np.percentile(diff[1:], [2.5, 97.5])
            comparisons.append({"first": a, "second": b, "ap_diff_pp": float(diff[0]), "ci95_pp": [float(lo), float(hi)]})
        result[scheme] = {"valid_draws": len(w)-1, "contrasts": comparisons}
        for name in models:
            models[name]["ap_pct"] = float(100 * ap[name][0])
    summary = {"images": len(y), "positive": int(y.sum()), "models": models, **result}
    raw = {"id": ids.tolist(), "label": y.astype(int).tolist(), "models": rows, "archive_sha256": sources}
    return summary, raw


def canvas(root, n, bootstrap_seed):
    # The held-out CIFAR target identities are paired; backgrounds and placements depend on resolution.
    arrays, sources = {}, {}
    ids, labels = None, None
    for name in ["reference768", "fixations"]:
        correct = {"learned": [], "gt_exact": []}
        for seed in range(3):
            path = root / f"canvas4k-{name}/seed{seed}/fixations_test_s1_rho0.5.npz"
            sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path) as table:
                if ids is None:
                    order = table["learned_id"].argsort()
                    ids, labels = table["learned_id"][order], table["learned_label"][order]
                    if len(np.unique(ids)) != len(ids):
                        raise ValueError("Duplicate Canvas sample ID")
                for policy in correct:
                    order = aligned(table, policy, ids, labels)
                    correct[policy].append((table[f"{policy}_pred"][order] == labels).astype(float))
        arrays[name] = {policy: np.stack(data) for policy, data in correct.items()}

    ref, uhd = arrays["reference768"], arrays["fixations"]
    contrasts = {}
    pairs = {"UHD_minus_768_exact_oracle": (ref["gt_exact"], uhd["gt_exact"]),
             "UHD_minus_768_learned": (ref["learned"], uhd["learned"]),
             "UHD_minus_768_exact_minus_learned_gap": (ref["gt_exact"] - ref["learned"], uhd["gt_exact"] - uhd["learned"])}
    for name, (a, b) in pairs.items():
        est = paired_bootstrap(a, b, n, bootstrap_seed)
        contrasts[name] = {"diff_pp": 100*est["diff"], "ci95_pp": [100*est["lo"], 100*est["hi"]]}
    return {"n_targets": len(ids), "seeds": [0, 1, 2], "contrasts": contrasts,
            "accuracy_pct": {k: {p: float(100*v.mean()) for p, v in values.items()} for k, values in arrays.items()},
            "archive_sha256": sources}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("output"))
    p.add_argument("--dota-annotations", type=Path, default=Path("input/datasets/dota4k/native_val.json"))
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=0)
    args = p.parse_args()
    estimates, raw = dota(args.output, args.dota_annotations, args.resamples, args.bootstrap_seed)
    summary = {"resamples": args.resamples, "bootstrap_seed": args.bootstrap_seed, "DOTA": estimates,
               "Canvas": canvas(args.output, args.resamples, args.bootstrap_seed)}
    dest = args.output / "paired_resolution"
    dest.mkdir(exist_ok=True, parents=True)
    for name, data in [("dota4k_scene_rows", raw), ("paired_resolution_checks", summary)]:
        path = dest / f"{name}.json"
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        print(path)


if __name__ == "__main__":
    main()
