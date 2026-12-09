"""Full-scale DOTA report (configs/exp/dotafull): test AP of every method over seeds, hits, paired contrasts.

Test = all eligible DOTA v1.5 validation scenes. Every checkpoint is best.pt by validation AP on the held-out
part of the DOTA train split. AP differences average per-seed differences, with a 95% interval from a
class-stratified scene bootstrap shared by every seed and method (scene sampling only; the per-seed values
show training noise). The 4K-tier column restricts the test set to scenes at least 3840x2160 (the pilot cohort)."""
import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

from dota_policy_paired import ap_series, bootstrap_weights
from saccadevit.engine.fixations import average_precision

B5 = [("b5_ours", "policy_budget_tiled", "γ = 0"), ("b5_cov2", "policy_budget_tiled_cov2", "γ = 2")]
DENSE = [("tome_224", "dense_score", "B0-224, 10 epochs (chain init)"), ("tome_224", "tome_score", "ToMe-224, 10 epochs"),
         ("tome_224_long", "dense_score", "B0-224, 30 epochs"), ("tome_224_long", "tome_score", "ToMe-224, 30 epochs"),
         ("tome_448_long", "dense_score", "B0-448, 30 epochs"), ("tome_448_long", "tome_score", "ToMe-448, 30 epochs")]
TRAIN = {"tome_224": "b0_full", "tome_224_long": "b0_full_long", "tome_448_long": "b0_448_long"}
LRS = [("", "3e-4"), ("_lr1e4", "1e-4"), ("_lr3e5", "3e-5")]  # baseline lr sweep (tune_dota_full); "" = default
for _suffix, _lr in LRS[1:]:
    for _res, _run in ((224, "b0_full_long"), (448, "b0_448_long")):
        DENSE += [(f"tome_{_res}_long{_suffix}", "dense_score", f"B0-{_res}, 30 epochs, lr {_lr}"),
                  (f"tome_{_res}_long{_suffix}", "tome_score", f"ToMe-{_res}, 30 epochs, lr {_lr}")]
        TRAIN[f"tome_{_res}_long{_suffix}"] = f"{_run}{_suffix}"
MASKED = [("b0_full_long", "B0-224, 30 epochs"), ("b0_448_long", "B0-448, 30 epochs"),
          ("policy_budget_tiled", "B5 γ = 0, learned K=3"), ("policy_budget_tiled_cov2", "B5 γ = 2, learned K=3")]


def sign_test(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def fmt(xs, digits=2):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "—"
    return f"{np.mean(xs):.{digits}f} ± {np.std(xs, ddof=1):.{digits}f}" if len(xs) > 1 else f"{xs[0]:.{digits}f}"


def best_epoch(root, run, seed):
    path = root / f"dotafull-{run}" / f"seed{seed}" / "metrics.jsonl"
    if not path.is_file():
        return None
    recs = [json.loads(line) for line in path.read_text().splitlines()]
    i = int(np.argmax([r["val_ap"] for r in recs]))
    return recs[i]["epoch"], recs[i]["val_ap"], len(recs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("output"))
    p.add_argument("--data", type=Path, default=Path("input/datasets/dota_full"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--dest", type=Path, default=Path("docs/DOTA_FULL.md"))
    args = p.parse_args()

    test = sorted(json.loads((args.data / "test.json").read_text()), key=lambda r: r["id"])
    ids = np.array([r["id"] for r in test])
    y = np.array([bool(r["boxes"]) for r in test])
    four_k = np.array([r["four_k"] for r in test])
    w = bootstrap_weights(y, args.resamples, 0)
    pos = int(y.sum())

    def aligned(npz_ids, labels, what):
        order = np.argsort(npz_ids)
        if not (np.array_equal(npz_ids[order], ids) and np.array_equal(labels[order].astype(bool), y)):
            raise ValueError(f"{what}: scenes differ from test.json")
        return order

    scores = {}  # (method label, seed) -> test scores in id order
    hits = {}    # (method label, seed) -> any-hit per positive scene
    info = None
    for run, ev, tag in B5:
        for s in args.seeds:
            d = args.root / f"dotafull-{ev}" / f"seed{s}"
            if not (d / "policy_budget.npz").is_file():
                continue
            info = json.loads((d / "policy_budget.json").read_text())
            with np.load(d / "policy_budget.npz") as f:
                order = aligned(f["image_id"], f["label"], d)
                arms = {k: f[k][:, order] for k in f.files if k not in ("image_id", "label")}
            rnd = [k for k in arms if k.startswith("random")]
            for k in (1, 2, 3):
                for arm in ("learned", "saliency"):
                    scores[f"B5 {tag}, {arm}, K={k}", s] = arms[arm][k - 1, :, 0]
                    hits[f"B5 {tag}, {arm}, K={k}", s] = arms[arm][k - 1, y, 1] > 0
                for r in rnd:
                    scores[f"B5 {tag}, {r}, K={k}", s] = arms[r][k - 1, :, 0]
                    hits[f"B5 {tag}, {r}, K={k}", s] = arms[r][k - 1, y, 1] > 0
    for exp, key, label in DENSE:
        for s in args.seeds:
            path = args.root / f"dotafull-{exp}" / f"seed{s}" / "paired_test.npz"
            if path.is_file():
                with np.load(path) as f:
                    scores[label, s] = f[key][aligned(f["id"], f["label"], path)]

    cache = {}

    def ap(label, s, mask=None):
        if mask is not None:
            return 100 * average_precision(y[mask], scores[label, s][mask])
        if (label, s) not in cache:
            cache[label, s] = ap_series(y, scores[label, s], w)  # already in %
        return cache[label, s]

    def seeds_of(label):
        return [s for s in args.seeds if (label, s) in scores]

    lines = ["# DOTA full scale (generated)", "",
             f"Generated by `scripts/dota_full_report.py` from `{args.root}`. Test: {len(y)} DOTA v1.5 validation scenes "
             f"({pos} with a non-difficult small vehicle); {int(four_k.sum())} of them ({int(y[four_k].sum())} positive) are "
             f"4K-tier. Seeds {', '.join(map(str, args.seeds))}; values are mean ± SD over seeds. Every checkpoint is "
             "`best.pt` by validation AP (122 held-out training scenes); training uses a fixed 1,024-scene subset of the "
             "1,093-scene train manifest (`data.train_limit`). Protocol: RUNBOOK \"Full-scale DOTA\"."]
    if info:
        lines[-1] += (f" B5 evaluation: {info['hardware']}, FP32, tiled {info['grid']}×{info['grid']} grid, "
                      f"{info['crop_px']} px crops, keep ratio {info['keep_ratio']}.")
    lines += ["", "## Test AP", "",
              "| Method | Test AP % per seed | Test AP % | 4K-tier AP % | Best epoch / epochs (val AP %) |", "|---|---|---|---|---|"]
    for exp, key, label in DENSE:
        ss = seeds_of(label)
        if ss:
            be = [best_epoch(args.root, TRAIN[exp], s) for s in ss]
            be_txt = " / ".join(f"{b[0] + 1}/{b[2]} ({100 * b[1]:.1f})" for b in be if b) if key == "dense_score" else ""
            lines.append(f"| {label} | {' / '.join(f'{ap(label, s)[0]:.2f}' for s in ss)} | {fmt([ap(label, s)[0] for s in ss])} | "
                         f"{fmt([ap(label, s, four_k) for s in ss])} | {be_txt} |")
    for run, ev, tag in B5:
        for k in (1, 2, 3):
            label = f"B5 {tag}, learned, K={k}"
            ss = seeds_of(label)
            if not ss:
                continue
            be = [best_epoch(args.root, run, s) for s in ss]
            be_txt = " / ".join(f"{b[0] + 1}/{b[2]} ({100 * b[1]:.1f})" for b in be if b) if k == 3 else ""
            lines.append(f"| {label} | {' / '.join(f'{ap(label, s)[0]:.2f}' for s in ss)} | {fmt([ap(label, s)[0] for s in ss])} | "
                         f"{fmt([ap(label, s, four_k) for s in ss])} | {be_txt} |")
        for arm in ("saliency", "random"):
            ss = seeds_of(f"B5 {tag}, {arm if arm == 'saliency' else 'random_0'}, K=3")
            if not ss:
                continue
            if arm == "saliency":
                vals = [ap(f"B5 {tag}, saliency, K=3", s)[0] for s in ss]
                vals4 = [ap(f"B5 {tag}, saliency, K=3", s, four_k) for s in ss]
            else:
                draws = [k for (k, s0) in scores if s0 == ss[0] and k.startswith(f"B5 {tag}, random_") and k.endswith("K=3")]
                vals = [np.mean([ap(d, s)[0] for d in draws]) for s in ss]
                vals4 = [np.mean([ap(d, s, four_k) for d in draws]) for s in ss]
            lines.append(f"| B5 {tag}, {arm} positions (same weights), K=3 | {' / '.join(f'{v:.2f}' for v in vals)} | "
                         f"{fmt(vals)} | {fmt(vals4)} | |")

    lines += ["", f"## Any-vehicle hits on positives (out of {pos} per seed)", "",
              "A hit: one of the looks so far covers at least half of a non-difficult small-vehicle box.", "",
              "| Policy | K=1 | K=2 | K=3 |", "|---|---|---|---|"]
    for _, _, tag in B5:
        for arm in ("learned", "saliency", "random"):
            cells = []
            for k in (1, 2, 3):
                if arm == "random":
                    draws = sorted({lab for (lab, _) in hits if lab.startswith(f"B5 {tag}, random_") and lab.endswith(f"K={k}")})
                    per = [np.mean([hits[d, s].sum() for d in draws]) for s in args.seeds if draws and (draws[0], s) in hits]
                else:
                    per = [hits[f"B5 {tag}, {arm}, K={k}", s].sum() for s in args.seeds if (f"B5 {tag}, {arm}, K={k}", s) in hits]
                cells.append(f"{fmt(per, 1)} ({100 * np.mean(per) / pos:.1f}%)" if per else "—")
            lines.append(f"| B5 {tag}, {arm} | {' | '.join(cells)} |")

    def contrast(a, b):
        ss = [s for s in args.seeds if (a, s) in scores and (b, s) in scores]
        if not ss:
            return None
        per = [ap(a, s) - ap(b, s) for s in ss]
        diff = np.mean(per, axis=0)
        lo, hi = np.percentile(diff[1:], [2.5, 97.5])
        return f"{diff[0]:+.2f} [{lo:+.2f}, {hi:+.2f}] | {' / '.join(f'{d[0]:+.2f}' for d in per)}"

    lines += ["", "## Paired contrasts, B5 learned K = 3 minus each baseline (AP pp)", "",
              "| B5 | Baseline | ΔAP mean over seeds [95% scene bootstrap] | Per-seed ΔAP |", "|---|---|---|---|"]
    for _, _, tag in B5:
        a = f"B5 {tag}, learned, K=3"
        for _, _, label in DENSE:
            c = contrast(a, label)
            if c:
                lines.append(f"| {tag} | {label} | {c} |")
        c = contrast(a, f"B5 {tag}, saliency, K=3")
        if c:
            lines.append(f"| {tag} | saliency positions, same weights | {c} |")
    c = contrast("B5 γ = 2, learned, K=3", "B5 γ = 0, learned, K=3")
    if c:
        g2 = [hits["B5 γ = 2, learned, K=3", s] for s in args.seeds if ("B5 γ = 2, learned, K=3", s) in hits]
        g0 = [hits["B5 γ = 0, learned, K=3", s] for s in args.seeds if ("B5 γ = 0, learned, K=3", s) in hits]
        gained = sum(int((a & ~b).sum()) for a, b in zip(g2, g0))
        lost = sum(int((b & ~a).sum()) for a, b in zip(g2, g0))
        lines += ["", "## Coverage reward: γ = 2 minus γ = 0, K = 3", "",
                  f"- AP: {c.replace(' | ', ' pp; per seed ')}.",
                  f"- Hits gained / lost, pooled over seeds: {gained} / {lost} (sign test p = {sign_test(gained, lost):.3g}; "
                  "positives recur across seeds, so p is optimistic)."]
    # Baseline learning rate, chosen by mean validation AP over seeds (never by test AP).
    tuned = {}
    rows = []
    for res, run in ((224, "b0_full_long"), (448, "b0_448_long")):
        cands = []
        for suffix, lr in LRS:
            be = [best_epoch(args.root, run + suffix, s) for s in args.seeds]
            if not all(be):
                continue
            label = f"B0-{res}, 30 epochs" + (f", lr {lr}" if suffix else "")
            cands.append((np.mean([b[1] for b in be]), lr, label, be))
        if not cands:
            continue
        best = max(cands)
        tuned[res] = best[2]
        for val, lr, label, be in cands:
            dense = [ap(label, s)[0] for s in seeds_of(label)]
            tome = [ap(label.replace("B0-", "ToMe-"), s)[0] for s in seeds_of(label.replace("B0-", "ToMe-"))]
            rows.append(f"| B0-{res} | {lr}{' (chosen)' if lr == best[1] else ''} | {100 * val:.2f} | "
                        f"{' / '.join(str(b[0] + 1) for b in be)} | {fmt(dense)} | {fmt(tome)} |")
    if rows:
        lines += ["", "## Baseline learning rate (chosen by validation AP)", "",
                  "Each 30-epoch baseline was retrained at lr 1e-4 and 3e-5 (default 3e-4). The lr with the highest mean "
                  "validation AP over seeds is kept; test AP is shown for all of them.", "",
                  "| Baseline | lr | Mean best val AP % | Best epoch per seed | Test AP % (B0) | Test AP % (ToMe) |",
                  "|---|---|---|---|---|---|", *rows, "",
                  "| B5 | Tuned baseline | ΔAP mean over seeds [95% scene bootstrap] | Per-seed ΔAP |", "|---|---|---|---|"]
        for _, _, tag in B5:
            for res, label in tuned.items():
                for name in (label, label.replace("B0-", "ToMe-")):
                    c = contrast(f"B5 {tag}, learned, K=3", name)
                    if c:
                        lines.append(f"| {tag} | {name} | {c} |")

    # Vehicle masking: does the decision depend on the vehicles themselves?
    mask_rows = []
    for exp, label in MASKED:
        got = [args.root / f"dotafull-{exp}" / f"seed{s}" / "vehicle_masking_test_cuda.json" for s in args.seeds]
        got = [json.loads(g.read_text())["summary"] for g in got if g.is_file()]
        if not got:
            continue
        orig = [100 * g["ap"]["original"] for g in got]
        target = [100 * g["ap"]["target"] for g in got]
        sham = [100 * np.mean([v for k, v in g["ap"].items() if k.startswith("sham")]) for g in got]
        rec = [g["positive_recalled_at_0_5"]["target"] for g in got]
        eff = [100 * g["ap_effect_ci"]["sham_minus_target"][0] for g in got]
        lo = [100 * g["ap_effect_ci"]["sham_minus_target"][1] for g in got]
        hi = [100 * g["ap_effect_ci"]["sham_minus_target"][2] for g in got]
        mask_rows.append(f"| {label} | {len(got)} | {fmt(orig)} | {fmt(sham)} | {fmt(target)} | {fmt(rec, 1)} / {got[0]['positive']} | "
                         f"{' / '.join(f'{e:+.1f} [{a:+.1f}, {b:+.1f}]' for e, a, b in zip(eff, lo, hi))} |")
    if mask_rows:
        lines += ["", "## Vehicle masking on the test split", "",
                  "Every small-vehicle box (difficult included) of each positive scene is filled with grey (RGB 128). Each "
                  "sham fills the same number of pixels elsewhere in the scene by rigidly moving each group of overlapping "
                  "boxes (three placements). Negatives are unchanged. A model that reads the vehicles loses more AP under the "
                  "vehicle mask than under the sham.", "",
                  "| Model | Seeds | AP % original | AP % sham mask | AP % vehicle mask | Positives recalled, vehicle mask | "
                  "Sham − vehicle ΔAP pp per seed [95% CI] |", "|---|---|---|---|---|---|---|", *mask_rows]

    # Same-session timing.
    timing = {}
    for batch, exp in ((1, "runtime"), (4, "runtime_b4")):
        path = args.root / f"dotafull-{exp}" / "seed0" / "runtime_cuda.json"
        if not path.is_file():
            continue
        rt = json.loads(path.read_text())
        if batch == 1:
            lines += ["", "## Eager FP32 timing (same session, arms interleaved)", "",
                      f"{rt['hardware']}, four test canvases, {rt['warmup']} warm-up and {rt['iters']} measured iterations per arm. "
                      "Median batch time and images/s.", "", "| Arm | Batch 1 p50 ms | Batch 4 img/s |", "|---|---|---|"]
            timing.update({k: [f"{v['p50_ms']:.2f}", "—"] for k, v in rt["metrics"].items()})
        else:
            for k, v in rt["metrics"].items():
                timing.setdefault(k, ["—", "—"])[1] = f"{v['images_per_second']:.0f}"
    if timing:
        lines += [f"| {k.replace('policy_budget_tiled_cov2', 'tiled γ = 2')} | {a} | {b} |" for k, (a, b) in timing.items()]
    lines += ["", "Bootstrap intervals cover scene sampling only. Each table compares several methods, so a few intervals "
              "excluding zero can arise by chance.", ""]
    args.dest.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
