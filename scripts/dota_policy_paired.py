"""Class-stratified, paired DOTA scene bootstrap for frozen policy/budget runs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from sea4k_paired import weighted_ap


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aligned_order(ids, labels, expected_ids, expected_labels):
    order = np.argsort(ids)
    if not np.array_equal(ids[order], expected_ids) or not np.array_equal(labels[order], expected_labels):
        raise ValueError("Different image IDs or labels in paired predictions")
    return order


def bootstrap_weights(y, n, seed):
    rng = np.random.default_rng(seed)
    weights = np.ones((n + 1, len(y)), dtype=np.uint16)
    for mask in (y, ~y):
        count = mask.sum()
        weights[1:, mask] = rng.multinomial(count, np.full(count, 1.0/count), size=n)
    return weights


def ap_series(y, score, weights):
    if not np.all(np.isfinite(score)) or np.any((score < 0) | (score > 1)):
        raise ValueError("Invalid class probabilities")
    return 100 * np.concatenate([weighted_ap(y, score, weights[i:i+256]) for i in range(0, len(weights), 256)])


def contrast(series_a, series_b):
    diff = series_a - series_b
    return {"estimate_pp": float(diff[0]), "ci95_pp": np.percentile(diff[1:], [2.5, 97.5]).tolist()}


def run_policy(root, suffix, ids, y, weights):
    directory = root / f"dota4k-policy_budget{suffix}/seed0"
    path = directory / "policy_budget.npz"
    info = json.loads((directory / "policy_budget.json").read_text())
    cfg = OmegaConf.load(directory / "config.yaml")
    draws = list(cfg.eval.random_seeds)
    if (len(set(draws)) != 5 or len(draws) != 5 or info["precision"] != "fp32"
            or cfg.model.k_max != 3 or cfg.eval.keep_ratio != 0.5):
        raise ValueError("Expected five distinct random trajectories and FP32 scores")
    ap, hits = {}, {}
    with np.load(path) as archive:
        order = aligned_order(archive["image_id"], archive["label"], ids, y)
        for k in (1, 2, 3):
            for name in ("learned", "saliency", "random"):
                keys = [f"random_{s}" for s in draws] if name == "random" else [name]
                draws_ap, draws_hit = [], []
                for key in keys:
                    score, hit = archive[key][k - 1, order].T
                    if not np.isin(hit, [0, 1]).all():
                        raise ValueError("Invalid hit flag")
                    draws_ap.append(ap_series(y, score, weights))
                    draws_hit.append(100 * np.sum(weights[:, y] * hit[y], axis=1, dtype=float)/y.sum())
                arm = f"{name}_K{k}"
                ap[arm], hits[arm] = np.mean(draws_ap, axis=0), np.mean(draws_hit, axis=0)

    files = {str(path): digest(path)}
    for res in (224, 448) if not suffix else (224,):
        ref_dir = root / f"dota4k-tome_{res}{suffix}/seed0"
        ref_path = ref_dir / "paired_val.npz"
        if not ref_path.exists():
            continue
        ref = json.loads((ref_dir / "paired_val.json").read_text())
        ref_cfg = OmegaConf.load(ref_dir / "config.yaml")
        if (ref["dtype"] != "float32" or ref["device"] != info["device"] or ref["torch"] != info["torch"]
                or ref["resolution"] != res or ref_cfg.data.img_size != cfg.data.img_size
                or ref_cfg.data.get("image_width", 3840) != cfg.data.get("image_width", 3840)
                or ref["tome_commit"] != ref_cfg.eval.tome_revision or ref["r"] != ref_cfg.eval.tome_r):
            raise ValueError("ToMe baseline uses a different evaluation protocol")
        with np.load(ref_path) as archive:
            order = aligned_order(archive["id"], archive["label"], ids, y)
            if res == 224:
                ap["dense_B0_224"] = ap_series(y, archive["dense_score"][order], weights)
            if not suffix:
                ap[f"ToMe_{res}"] = ap_series(y, archive["tome_score"][order], weights)
                if not np.isclose(ap[f"ToMe_{res}"][0], 100*ref["metrics"]["tome"]["ap"], atol=1e-5, rtol=0):
                    raise ValueError(f"ToMe-{res} disagrees with archived AP")
        files[str(ref_path)] = digest(ref_path)
    expected = {}
    for row in info["results"]:
        key = f"{row['policy']}_K{row['k']}"
        expected.setdefault(key, []).append(row["ap"])
    for key, values in expected.items():
        if not np.isclose(ap[key][0], 100 * np.mean(values), rtol=0, atol=1e-5):
            raise ValueError(f"{key} disagrees with archived AP")
    pairs = [("learned_K3", "learned_K1"), ("saliency_K2", "learned_K2"),
             ("saliency_K2", "learned_K3"), ("saliency_K3", "learned_K3")]
    pairs += [(f"learned_K{k}", f"random_K{k}") for k in (1, 2, 3)]
    if "dense_B0_224" in ap:
        pairs += [(f"{policy}_K{k}", "dense_B0_224") for policy in ("learned", "saliency") for k in (1, 2, 3)]
    for ref_name in ("ToMe_224", "ToMe_448"):
        if ref_name in ap:
            pairs += [(arm, ref_name) for arm in ("learned_K3", "saliency_K2")]
    result = {"archive_sha256": files, "device": info["device"], "hardware": info["hardware"],
              "precision": info["precision"], "checkpoint": info["checkpoint"], "random_seeds": draws,
              "crop_px": cfg.model.scales[cfg.eval.scale_index], "keep_ratio": cfg.eval.keep_ratio,
              "dense_baseline_available": "dense_B0_224" in ap,
              "ap_pct": {arm: float(values[0]) for arm, values in ap.items()},
              "any_hit_pct": {arm: float(values[0]) for arm, values in hits.items()},
              "contrasts": [{"first": a, "second": b, "ap": contrast(ap[a], ap[b]),
                             **({"any_hit": contrast(hits[a], hits[b])} if b in hits else {})} for a, b in pairs]}
    return result, ap, hits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("output"))
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=0)
    args = p.parse_args()
    path = args.root / "dota4k-policy_budget/seed0/policy_budget.npz"
    with np.load(path) as archive:
        order = archive["image_id"].argsort()
        ids, labels = archive["image_id"][order], archive["label"][order]
    if len(np.unique(ids)) != len(ids) or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Expected distinct scene IDs and two observed classes")
    y = labels.astype(bool)
    weights = bootstrap_weights(y, args.resamples, args.bootstrap_seed)
    uhd, uhd_ap, uhd_hit = run_policy(args.root, "", ids, y, weights)
    low, low_ap, low_hit = run_policy(args.root, "_960", ids, y, weights)
    if any(uhd[key] != low[key] for key in ("checkpoint", "hardware", "device", "precision", "random_seeds", "keep_ratio")):
        raise ValueError("Resolution runs use different checkpoints or execution protocols")
    cross = {key: {"ap": contrast(uhd_ap[key], low_ap[key]),
                   **({"any_hit": contrast(uhd_hit[key], low_hit[key])} if key in uhd_hit else {})}
             for key in uhd_ap if key in low_ap}
    budget_interaction = contrast(uhd_ap["learned_K3"] - uhd_ap["learned_K1"],
                                  low_ap["learned_K3"] - low_ap["learned_K1"])
    out = {"n": len(ids), "positive": int(y.sum()), "resamples": args.resamples, "seed": args.bootstrap_seed,
           "random_summary": "mean of five draw-specific APs within each shared stratified scene resample",
           "uhd": uhd, "960": low, "uhd_minus_960": cross,
           "uhd_minus_960_learned_K3_minus_K1": budget_interaction}
    dest = args.root / "policy_comparisons"
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / "dota4k_paired.json"
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
