"""Paired DOTA scene comparison of learned 14×14 and tiled 28×28 fixation grids."""
import argparse
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from dota_policy_paired import aligned_order, ap_series, bootstrap_weights, contrast, digest


def load(directory):
    info = json.loads((directory / "policy_budget.json").read_text())
    path = directory / "policy_budget.npz"
    with np.load(path) as f:
        return info, f["image_id"], f["label"], f["learned"], digest(path)


def baseline_contrasts(root, seed, ids, y, weights, base, tiled_ap):
    """Read both full-image arms from each available official ToMe paired archive."""
    results = {}
    for res, merges in [(224, 13), (448, 52)]:
        directory = root / f"dota4k-tome_{res}" / f"seed{seed}"
        path = directory / "paired_val.npz"
        if not path.is_file():
            continue
        info = json.loads((directory / "paired_val.json").read_text())
        cfg = OmegaConf.load(directory / "config.yaml")
        if (info["device"] != base["device"] or info["torch"] != base["torch"] or info["dtype"] != "float32"
                or info["dataset"] != "dota4k" or info["split"] != "val" or info["seed"] != seed
                or info["resolution"] != res or cfg.model.vit_res != res or info["r"] != merges
                or info["tome_commit"] != cfg.eval.tome_revision or merges != cfg.eval.tome_r
                or cfg.data.img_size != base["height"] or cfg.data.get("image_width", 3840) != base["width"]):
            raise ValueError(f"Incompatible evaluation protocol in {directory}")
        ckpt = Path(info["checkpoint"])
        expected = "dota4k-b0_full" if res == 224 else "dota4k-b0_448"
        if (ckpt != Path(cfg.eval.ckpt) or ckpt.parent.name != f"seed{seed}" or ckpt.parent.parent.name != expected
                or len(info["checkpoint_sha256"]) != 64 or (ckpt.is_file() and digest(ckpt) != info["checkpoint_sha256"])):
            raise ValueError(f"Incompatible checkpoint provenance in {directory}")
        with np.load(path) as archive:
            order = aligned_order(archive["id"], archive["label"], ids, y)
            for arm, name in [("dense", f"B0-{res}"), ("tome", f"ToMe-{res}")]:
                ap = ap_series(y, archive[f"{arm}_score"][order], weights)
                np.testing.assert_allclose(ap[0], 100*info["metrics"][arm]["ap"], atol=1e-5, rtol=0)
                results[name] = {"baseline_ap_pct": float(ap[0]), "tiled_k3_ap_pct": float(tiled_ap[0]),
                                 "tiled_minus_baseline": contrast(tiled_ap, ap), "prediction_sha256": digest(path),
                                 "checkpoint_sha256": info["checkpoint_sha256"], "checkpoint": info["checkpoint"],
                                 "tome_revision": info["tome_commit"] if arm == "tome" else None}
    return results


def run(root, seed=0):
    names = ["dota4k-policy_budget", "dota4k-policy_budget_tiled"]
    arms = [load(root / name / f"seed{seed}") for name in names]
    base, ids, labels, _, _ = arms[0]
    if len(np.unique(ids)) != len(ids) or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Expected unique scene IDs and both labels")
    order = ids.argsort()
    ids, y = ids[order], labels[order].astype(bool)
    weights = bootstrap_weights(y, 10000, 0)
    protocol = ("device", "hardware", "precision", "torch", "checkpoint_sha256", "width", "height",
                "crop_px", "keep_ratio", "n", "positives")
    if any(base[key] != arms[1][0][key] for key in protocol):
        raise ValueError("Mismatched checkpoint, hardware, resolution, crop, or score protocol")
    if (base["width"], base["height"], base["precision"], base["crop_px"], base["keep_ratio"]) != (3840, 2160, "fp32", 128, .5):
        raise ValueError("Expected UHD FP32 predictions with 128 px / 100-token looks")

    values, last_look_hits = [], {}
    for expected_grid, (info, arm_ids, arm_y, records, _) in zip([14, 28], arms):
        order = aligned_order(arm_ids, arm_y, ids, y)
        if (info["grid"] != expected_grid or records.shape != (3, len(y), 2)
                or info["n"] != len(y) or info["positives"] != int(y.sum())):
            raise ValueError("Unexpected grid, budget or scene count")
        hit = records[:, order, 1]
        if not np.isin(hit, [0, 1]).all() or (np.diff(hit, axis=0) < 0).any():
            raise ValueError("Hits must be cumulative binary observations")
        new_hits = y & (hit[2] > hit[1])
        last_look_hits[str(expected_grid)] = {"k2_hit": int(hit[1, y].sum()), "k3_hit": int(hit[2, y].sum()),
                                             "first_hit_on_look3_ids": ids[new_hits].tolist()}
        metrics = []
        for i in range(3):
            ap = ap_series(y, records[i, order, 0], weights)
            any_hit = 100 * (weights[:, y] @ hit[i, y].astype(float)) / y.sum()
            expected, = [r for r in info["results"] if r["policy"] == "learned" and r["k"] == i + 1]
            np.testing.assert_allclose([ap[0], any_hit[0]], [100*expected["ap"], 100*expected["any_hit"]], rtol=0, atol=1e-5)
            metrics.append((ap, any_hit))
        values.append(metrics)

    results = []
    for k, (original, tiled) in enumerate(zip(*values), 1):
        row = {"k": k}
        for name, a, b in zip(["ap", "cumulative_any_hit"], original, tiled):
            row[name] = {"original_pct": float(a[0]), "tiled_pct": float(b[0]), "tiled_minus_original": contrast(b, a)}
        results.append(row)
    summary = {**{key: base[key] for key in protocol}, "model_seed": seed, "scene_bootstrap_seed": 0,
               "class_stratified_resamples": 10000, "prediction_hashes": {name: arm[-1] for name, arm in zip(names, arms)},
               "results": results, "third_look_by_grid": last_look_hits,
               "tiled_k3_vs_full_image": baseline_contrasts(root, seed, ids, y, weights, base, values[1][2][0])}
    dest = root / "policy_comparisons" / f"dota4k_tiled_seed{seed}.json"
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.root, args.seed)
