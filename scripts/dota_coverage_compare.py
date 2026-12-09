"""Coverage-reward ablation on DOTA 4K: tiled K=3 hits, AP and latency against the first-round arms.

Reads the frozen first-round tiled run (learned + saliency, b5_ours) and the coverage-reward run
(b5_coverage) on the same 109 validation scenes, plus the same-session runtime JSONs."""
import argparse
import json
from pathlib import Path

import numpy as np

from dota_policy_paired import aligned_order, ap_series, bootstrap_weights, contrast


def arms(directory):
    info = json.loads((directory / "policy_budget.json").read_text())
    with np.load(directory / "policy_budget.npz") as f:
        return info, f["image_id"], f["label"].astype(bool), {k: f[k] for k in ("learned", "saliency")}


def latency(root, batch):
    path = root / ("dota4k-runtime_coverage" if batch == 1 else "dota4k-runtime_coverage_b4") / "seed0" / "runtime_cuda.json"
    return json.loads(path.read_text())["metrics"] if path.is_file() else {}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("output"))
    p.add_argument("--resamples", type=int, default=10000)
    args = p.parse_args()
    base, ids, y, first = arms(args.root / "dota4k-policy_budget_tiled/seed0")
    cov, cov_ids, cov_y, new = arms(args.root / "dota4k-policy_budget_tiled_coverage/seed0")
    ctl, ctl_ids, ctl_y, rerun = arms(args.root / "dota4k-policy_budget_tiled_rerun/seed0")
    protocol = ("hardware", "precision", "width", "height", "grid", "crop_px", "keep_ratio", "n", "positives")
    if any(base[k] != other[k] for other in (cov, ctl) for k in protocol):
        raise ValueError("A new run differs from the first round in protocol")
    order = ids.argsort()
    ids, y = ids[order], y[order]
    first = {k: v[:, order] for k, v in first.items()}
    new = {k: v[:, aligned_order(cov_ids, cov_y, ids, y)] for k, v in new.items()}
    rerun = {k: v[:, aligned_order(ctl_ids, ctl_y, ids, y)] for k, v in rerun.items()}
    w = bootstrap_weights(y, args.resamples, 0)
    series = {"tiled learned K3 (b5_ours)": first["learned"][2], "tiled saliency K3": first["saliency"][2],
              "tiled learned K3 (b5_ours_rerun)": rerun["learned"][2],
              "tiled coverage K3 (b5_coverage)": new["learned"][2]}
    lat1, lat4 = latency(args.root, 1), latency(args.root, 4)
    keys = {"tiled learned K3 (b5_ours)": "tiled-learned-K3", "tiled saliency K3": "tiled-saliency-K3",
            "tiled learned K3 (b5_ours_rerun)": "policy_budget_tiled_rerun-learned-K3",
            "tiled coverage K3 (b5_coverage)": "policy_budget_tiled_coverage-learned-K3"}
    ap = {name: ap_series(y, s[:, 0], w) for name, s in series.items()}
    rows = []
    for name in ["B0-224", *series]:
        key = keys.get(name, name)
        row = {"method": name, "p50_ms": lat1.get(key, {}).get("p50_ms"), "img_per_s_b4": lat4.get(key, {}).get("images_per_second")}
        if name in series:
            row.update(ap_pct=float(ap[name][0]), hits=int(series[name][y, 1].sum()), positives=int(y.sum()))
        rows.append(row)
    cov_name = "tiled coverage K3 (b5_coverage)"
    # Hits of the coverage policy vs the same-Stage-A control on the same positives (discordant pairs).
    hc, hr = series[cov_name][y, 1] > 0, series["tiled learned K3 (b5_ours_rerun)"][y, 1] > 0
    out = {"hits_coverage_only": int((hc & ~hr).sum()), "hits_rerun_only": int((hr & ~hc).sum()), "hardware": cov["hardware"], "rows": rows,
           "coverage_minus_learned": contrast(ap[cov_name], ap["tiled learned K3 (b5_ours)"]),
           "coverage_minus_rerun": contrast(ap[cov_name], ap["tiled learned K3 (b5_ours_rerun)"]),
           "coverage_minus_saliency": contrast(ap[cov_name], ap["tiled saliency K3"]),
           "coverage_hit_ids": ids[y & (series[cov_name][:, 1] > 0)].tolist()}
    dest = args.root / "dota4k-policy_budget_tiled_coverage/seed0/compare.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    for r in rows:
        print(r)
    print(dest)


if __name__ == "__main__":
    main()
