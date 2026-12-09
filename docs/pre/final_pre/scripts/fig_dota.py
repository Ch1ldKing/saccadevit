"""Full-scale DOTA figures in the deck's style.

    dota_full.png      slide 15: where the looks land (hits per number of looks) and test AP
    dota_example.png   slide 16: one native-4K test scene, the three looks of three policies
    dota_training.png  appendix: Stage-B and baseline training curves (data/dota_swanlab.json, from fetch_swanlab.py)
    dota_stageb.png    slide 5: the two Stage-B curves, small

Numbers: docs/DOTA_FULL.md (394 test scenes, 211 positive, seeds 0-2, tiled 28x28 grid, K = 3, 128 px looks).
The example (scene 430, seed 1) is docs/results_review/dota_examples.json; its boxes are normalised to the
3840x2160 canvas and are mapped back onto assets/web/dota_430.jpg, the same scene at native resolution."""
import json
from pathlib import Path

import matplotlib.patheffects as pe
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from style import ACCENT, AMBER, ASSETS, BLUE, INK, LIGHT, MUTED, NAVY, ROOT, fig_pt, save

SOFT = "#C47A74"            # ours without the coverage reward
YELLOW = "#FFD23F"          # annotated vehicles, as in tile_dota.png
REPO = ROOT.parents[2]


# ------------------------------------------------------------------ slide 15: hits and AP
def full():
    fig = fig_pt(500, 292)
    ax = fig.add_axes([0.09, 0.15, 0.36, 0.77])
    lines = [("Ours + hint", ACCENT, [26.2, 40.6, 50.9], "-"),
             ("Ours, no hint", SOFT, [15.3, 24.8, 32.4], "-"),
             ("Saliency looks", AMBER, [9.5, 15.2, 20.4], "-"),
             ("Random looks", "#A7B0BD", [3.5, 5.6, 9.2], "-")]
    for name, c, ys, ls in lines:
        ax.plot([1, 2, 3], ys, ls, color=c, lw=1.8, marker="o", ms=4.5, label=name)
        ax.text(3.12, ys[-1], f"{ys[-1]:.0f} %", va="center", fontsize=9, color=c if c != "#A7B0BD" else MUTED,
                fontweight="bold" if c == ACCENT else "normal")
    ax.set_xlim(0.8, 3.45); ax.set_xticks([1, 2, 3], ["1 look", "2 looks", "3 looks"]); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 60); ax.set_yticks(range(0, 61, 20)); ax.set_ylabel("Car images where a look\nfinds a car (%)")
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_title("Where the looks land", pad=8)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.0), fontsize=8, handlelength=1.2, borderpad=0, labelspacing=0.3)

    bx = fig.add_axes([0.70, 0.15, 0.28, 0.77])
    rows = [("Shrink to 224²", 90.20, 2.05, NAVY, "o"),
            ("Shrink to 448²", 91.96, 1.09, BLUE, "o"),
            ("Shrink to 448², tuned", 94.90, 1.68, BLUE, "D"),
            ("Ours, no hint", 90.75, 1.10, SOFT, "o"),
            ("Ours + hint", 94.00, 1.83, ACCENT, "o")]
    for i, (name, m, sd, c, mk) in enumerate(rows):
        bx.errorbar(m, i, xerr=sd, fmt=mk, color=c, ms=5.5, lw=1.1, capsize=2.2, mfc="white" if mk == "D" else c, mew=1.3)
        bx.text(m, i - 0.34, f"{m:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK,
                fontweight="bold" if c == ACCENT else "normal")
    bx.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5); bx.tick_params(axis="y", length=0)
    bx.set_ylim(len(rows) - 0.4, -0.85); bx.set_xlim(86, 98); bx.set_xticks([88, 92, 96])
    bx.set_xlabel("AP (%), mean ± SD over three seeds")
    bx.xaxis.grid(True); bx.set_axisbelow(True)
    bx.set_title("Accuracy", pad=8)
    save(fig, "dota_full.png")


# ------------------------------------------------------------------ slide 16: one scene, three policies
def example():
    e = next(x for x in json.load(open(REPO / "docs/results_review/dota_examples.json")) if x["id"] == 430)
    img = np.asarray(Image.open(ASSETS / "web/dota_430.jpg").convert("RGB"))
    H, W = img.shape[:2]
    s = min(3840 / W, 2160 / H); ox, oy = (3840 - W * s) / 2, (2160 - H * s) / 2

    def src(b):                                  # canvas-normalised box -> source pixels
        return ((b[0] * 3840 - ox) / s, (b[1] * 2160 - oy) / s, (b[2] * 3840 - ox) / s, (b[3] * 2160 - oy) / s)

    truth = [src(b) for b in e["truth"]]
    cols = [("Saliency looks", AMBER, "#8A6412", "saliency_2"),
            ("Ours, no hint", SOFT, SOFT, "learned_0"),
            ("Ours + hint", ACCENT, ACCENT, "learned_2")]
    fig = fig_pt(852, 300)
    cw, gap = 268 / 852, 24 / 852
    for j, (name, c, tc, key) in enumerate(cols):
        m = e["models"][key]
        left = j * (cw + gap)
        hits = sum(v >= 0.5 for v in m["coverage"])
        fig.text(left, 0.985, name, fontsize=10, fontweight="bold", color=tc, va="top")
        fig.text(left + cw, 0.985, f"looks on a car: {hits} of 3", fontsize=9, color=INK if hits else MUTED,
                 va="top", ha="right", fontweight="bold" if hits else "normal")
        oh = 268 * H / W / 300
        ax = fig.add_axes([left, 0.925 - oh, cw, oh]); ax.imshow(img); ax.set_axis_off()
        for x0, y0, x1, y1 in truth:
            ax.add_patch(Rectangle((x0 - 10, y0 - 10), x1 - x0 + 20, y1 - y0 + 20, fill=False, ec=YELLOW, lw=0.45))
        for k, b in enumerate(m["boxes"]):
            x0, y0, x1, y1 = src(b)
            r = Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=c, lw=1.6)
            r.set_path_effects([pe.Stroke(linewidth=3.0, foreground="white"), pe.Normal()]); ax.add_patch(r)
            ax.text(x1 + 25, y0 - 10, str(k + 1), fontsize=8, fontweight="bold", color="white", va="center",
                    bbox=dict(boxstyle="square,pad=0.15", fc=c, ec="none"))
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
        zw = (cw - 2 * 8 / 852) / 3; zh = zw * 852 / 300
        for k, (b, cov) in enumerate(zip(m["boxes"], m["coverage"])):
            x0, y0, x1, y1 = src(b)
            az = fig.add_axes([left + k * (zw + 8 / 852), 0.10, zw, zh])
            pad = 0.25 * (x1 - x0)
            az.set_facecolor("#808080"); az.imshow(img); az.set_xlim(x0 - pad, x1 + pad); az.set_ylim(y1 + pad, y0 - pad)
            az.set_xticks([]); az.set_yticks([])
            for t in truth:
                az.add_patch(Rectangle((t[0], t[1]), t[2] - t[0], t[3] - t[1], fill=False, ec=YELLOW, lw=1.0))
            az.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=c, lw=1.4, ls=(0, (3, 2))))
            for sp in az.spines.values():
                sp.set_visible(True); sp.set_color(ACCENT if cov >= 0.5 else "#B8C0CC"); sp.set_linewidth(1.6 if cov >= 0.5 else 0.8)
            az.text(0.0, -0.05, f"Look {k + 1}: " + ("car" if cov >= 0.5 else "no car"), transform=az.transAxes,
                    fontsize=8.5, va="top", color=ACCENT if cov >= 0.5 else MUTED, fontweight="bold" if cov >= 0.5 else "normal")
    save(fig, "dota_example.png")


# ------------------------------------------------------------------ appendix: training curves
def training():
    d = json.load(open(ROOT / "data/dota_swanlab.json"))

    def runs(exp, key, scale=1.0):
        a = [d[f"{exp}/seed{k}"][key] for k in range(3) if key in d.get(f"{exp}/seed{k}", {})]
        n = min(map(len, a))
        return np.array([r[:n] for r in a]) * scale

    def band(ax, a, c, label, ls="-"):
        x = np.arange(1, a.shape[1] + 1)
        ax.plot(x, a.mean(0), ls, color=c, lw=1.6, label=label)
        ax.fill_between(x, a.min(0), a.max(0), color=c, alpha=0.15, lw=0)

    fig = fig_pt(852, 250)
    panels = [0.05, 0.30, 0.55, 0.80]
    ax = fig.add_axes([panels[0], 0.2, 0.19, 0.64])
    band(ax, runs("b5_ours", "ent"), SOFT, "No hint")
    band(ax, runs("b5_cov2", "ent"), ACCENT, "+ hint")
    ax.axhline(6.66, color=MUTED, lw=0.8, ls=(0, (3, 2))); ax.text(10, 6.4, "evenly spread", ha="right", va="top", fontsize=8, color=MUTED)
    ax.set_ylim(0, 7.2); ax.set_title("Stage B: spread of the looks", fontsize=9); ax.set_ylabel("Policy entropy (nats)")
    ax.legend(loc="lower left", fontsize=7.5)

    ax = fig.add_axes([panels[1], 0.2, 0.19, 0.64])
    band(ax, runs("b5_cov2", "cover"), ACCENT, "+ hint")
    ax.set_ylim(0, 0.6); ax.set_title("Stage B: car covered by the looks", fontsize=9)
    ax.set_ylabel("Best share of a car box")

    ax = fig.add_axes([panels[2], 0.2, 0.19, 0.64])
    band(ax, runs("b0_full_long", "acc", 100), NAVY, "Shrink to 224²")
    band(ax, runs("b0_448_long", "acc", 100), BLUE, "Shrink to 448²")
    band(ax, runs("stage_a", "acc", 100), LIGHT, "Stage A (ours)")
    ax.set_ylim(70, 102); ax.set_title("Training accuracy", fontsize=9); ax.set_ylabel("%")
    ax.legend(loc="lower right", fontsize=7.5)

    ax = fig.add_axes([panels[3], 0.2, 0.19, 0.64])
    band(ax, runs("b0_full_long", "val_ap", 100), NAVY, "Shrink to 224²")
    band(ax, runs("b0_448_long", "val_ap", 100), BLUE, "Shrink to 448²")
    band(ax, runs("b5_cov2", "val_ap", 100), ACCENT, "Ours + hint")
    ax.set_ylim(80, 100); ax.set_title("Validation AP (122 scenes)", fontsize=9); ax.set_ylabel("%")
    ax.legend(loc="lower right", fontsize=7.5)
    for a in fig.axes:
        a.set_xlabel("Epoch"); a.yaxis.grid(True); a.set_axisbelow(True)
    save(fig, "dota_training.png")


def stage_b():
    """Slide 5 strip: Stage-B policy entropy and vehicle coverage per epoch on DOTA (mean, range over seeds)."""
    d = json.load(open(ROOT / "data/dota_swanlab.json"))
    get = lambda exp, key: np.array([d[f"{exp}/seed{k}"][key] for k in range(3)])
    fig = fig_pt(504, 100)
    x = np.arange(1, 11)
    ax = fig.add_axes([0.075, 0.27, 0.36, 0.56])
    for exp, c, name in (("b5_ours", SOFT, "no hint"), ("b5_cov2", ACCENT, "+ hint")):
        a = get(exp, "ent")
        ax.plot(x, a.mean(0), color=c, lw=1.5, label=name); ax.fill_between(x, a.min(0), a.max(0), color=c, alpha=0.15, lw=0)
    ax.axhline(6.66, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    ax.text(10, 6.2, "evenly spread", ha="right", va="top", fontsize=7.5, color=MUTED)
    ax.set_ylim(-2.6, 7.4); ax.set_yticks([0, 3, 6]); ax.set_title("Spread of the looks (entropy)", fontsize=8.5, pad=4)
    ax.legend(loc="lower left", ncol=2, fontsize=7, handlelength=1.2, borderpad=0.1, columnspacing=1.0)
    bx = fig.add_axes([0.585, 0.27, 0.36, 0.56])
    a = get("b5_cov2", "cover")
    bx.plot(x, a.mean(0), color=ACCENT, lw=1.5); bx.fill_between(x, a.min(0), a.max(0), color=ACCENT, alpha=0.15, lw=0)
    bx.set_ylim(0, 0.6); bx.set_yticks([0, 0.25, 0.5]); bx.set_title("Share of a car covered", fontsize=8.5, pad=4)
    for a_ in (ax, bx):
        a_.set_xticks([2, 4, 6, 8, 10]); a_.tick_params(labelsize=7.5); a_.set_xlabel("Stage B epoch", fontsize=7.5, labelpad=1)
        a_.yaxis.grid(True); a_.set_axisbelow(True)
    save(fig, "dota_stageb.png")


if __name__ == "__main__":
    full(); example(); training(); stage_b()
