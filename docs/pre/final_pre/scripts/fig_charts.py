"""Result charts. Every number is copied from docs/CURRENT_RESULTS.md, docs/EXPERIMENT_LOG.md,
docs/UHD_RESULTS.md, docs/CANVAS4K_SEEDS.md, docs/SEA4K_PAIRED.md and docs/DOTA4K_HW02.md."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from style import ACCENT, AMBER, BLUE, GREEN, GREY, INK, LIGHT, MUTED, NAVY, RULE, RULE2, fig_pt, save

plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9})


def bar_labels(ax, xs, ys, fmt="{:.1f}", dy=0.8, **kw):
    for x, y in zip(xs, ys):
        ax.text(x, y + dy, fmt.format(y), ha="center", va="bottom", fontsize=kw.pop("fontsize", 8.5), color=kw.get("color", INK))


# ------------------------------------------------------------------ H1: where to look
def h1():
    fig = fig_pt(520, 286)
    ax = fig.add_axes([0.085, 0.14, 0.60, 0.74])
    pol = [("Random", LIGHT, [22.91, 32.88, 39.52], [0.42, 0.65, 0.45]),
           ("Saliency", AMBER, [38.72, 46.53, 50.86], [0.21, 0.64, 0.15]),
           ("Learned (ours)", ACCENT, [58.58, 64.22, 66.44], [0.86, 0.37, 0.29]),
           ("Annotation oracle", GREEN, [60.48, 65.87, 68.83], [0.70, 0.23, 0.27])]
    w = 0.19
    for k, (name, c, ys, es) in enumerate(pol):
        xs = np.arange(3) + (k - 1.5) * (w + 0.015)
        ax.bar(xs, ys, w, color=c, label=name, yerr=es, error_kw=dict(lw=0.7, capsize=1.5, ecolor=INK))
        bar_labels(ax, xs, ys, dy=1.2)
    ax.axhline(76.30, color=NAVY, lw=0.9, ls=(0, (4, 3)))
    ax.text(2.46, 77.3, "B0-224, full image: 76.3", ha="right", va="bottom", fontsize=8.5, color=NAVY)
    ax.set_xticks(range(3), ["1 look", "2 looks", "3 looks"]); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100); ax.set_yticks(range(0, 81, 20)); ax.set_ylabel("Top-1 accuracy (%)")
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_title("CUB-200 · same weights, 25 tokens per look", pad=8)
    ax.legend(loc="upper left", ncol=4, bbox_to_anchor=(0.0, 0.995), columnspacing=1.1, handlelength=1.0, handletextpad=0.45, borderpad=0)

    ax2 = fig.add_axes([0.775, 0.14, 0.215, 0.74])
    ys = [6.41, 15.25, 47.99]; es = [0.22, 0.13, 0.30]
    ax2.bar(range(3), ys, 0.62, color=[LIGHT, AMBER, ACCENT], yerr=es, error_kw=dict(lw=0.7, capsize=1.5, ecolor=INK))
    bar_labels(ax2, range(3), ys, dy=1.2)
    ax2.axhline(34.56, color=NAVY, lw=0.9, ls=(0, (4, 3)))
    ax2.text(-0.42, 35.6, "B0-224: 34.6", ha="left", va="bottom", fontsize=8.5, color=NAVY)
    ax2.set_xticks(range(3), ["Random", "Saliency", "Learned"]); ax2.tick_params(axis="x", length=0, labelsize=8.5)
    ax2.set_ylim(0, 100); ax2.set_yticks(range(0, 81, 20)); ax2.yaxis.grid(True); ax2.set_axisbelow(True)
    ax2.set_title("Canvas 512² · 3 looks", pad=8)
    save(fig, "h1_where.png")


# ------------------------------------------------------------------ Pareto data
CUB = dict(
    b0n=(84.08, 5762), b0=(76.30, 19394), b4=(70.96, 23772),
    seq={"1.0K3": (80.70, 5463), "1.0K2": (80.03, 7510), "0.5K3": (79.67, 7259), "0.5K2": (78.76, 10145), "1.0K1": (77.25, 13007),
         "0.5K1": (75.57, 16789), "0.25K3": (74.87, 9831), "0.25K2": (73.90, 13371), "0.25K1": (70.30, 20903),
         "0.15K3": (66.44, 13272), "0.15K2": (64.22, 17476), "0.15K1": (58.58, 25685)},
    par={"1.0K3": (80.82, 5490), "1.0K2": (80.22, 8233), "0.5K3": (79.96, 10155), "0.5K2": (79.09, 13682), "1.0K1": (77.68, 12951),
         "0.5K1": (76.12, 16666), "0.25K3": (74.82, 14042), "0.25K2": (74.05, 16038), "0.25K1": (70.57, 20728),
         "0.15K3": (66.43, 16717), "0.15K2": (64.76, 19315), "0.15K1": (59.30, 25422)})
C512 = dict(
    b0n=(59.67, 3980), b0=(34.56, 17166), b4=(33.66, 19421),
    seq={"1.0K3": (59.59, 5585), "0.5K3": (58.93, 7229), "1.0K2": (56.51, 7493), "0.5K2": (55.98, 9726), "0.25K3": (55.23, 9416),
         "0.25K2": (52.42, 12256), "1.0K1": (49.32, 12099), "0.5K1": (48.81, 14864), "0.15K3": (47.99, 12470),
         "0.25K1": (45.72, 17642), "0.15K2": (45.58, 16562), "0.15K1": (39.62, 20748)},
    par={"1.0K3": (59.37, 5487), "0.5K3": (59.18, 9850), "1.0K2": (56.23, 8117), "0.5K2": (56.17, 12617), "0.25K3": (55.33, 12864),
         "0.25K2": (52.50, 14312), "1.0K1": (48.70, 12053), "0.5K1": (48.31, 14791), "0.15K3": (47.98, 14950),
         "0.15K2": (45.58, 16649), "0.25K1": (45.35, 17526), "0.15K1": (39.27, 20598)})
C768 = dict(
    b0n=(57.44, 979), b0=(24.91, 9863), b4=None,
    seq={"1.0K3": (52.50, 4153), "0.5K3": (51.77, 6103), "1.0K2": (48.83, 5467), "0.5K2": (48.10, 7581), "0.25K3": (47.70, 7497),
         "0.25K2": (44.28, 8964), "1.0K1": (41.07, 7976), "0.5K1": (40.42, 10019), "0.15K3": (39.96, 8668),
         "0.15K2": (37.35, 10026), "0.25K1": (37.34, 11164), "0.15K1": (31.61, 11671)},
    par={})
TOK = {"1.0": 196, "0.5": 100, "0.25": 49, "0.15": 25}


def tok(key):
    rho, k = key.split("K")
    return f"{k}×{TOK[rho]}"


def front(points):
    """Pareto set for (accuracy up, throughput up)."""
    out = [p for p in points if not any((q[0] >= p[0] and q[1] >= p[1]) and (q[0] > p[0] or q[1] > p[1]) for q in points)]
    return sorted(out, key=lambda p: p[1])


def pareto_axes(ax, d, labels, title, xlim, ylim, native_name):
    pts = [d["b0n"], d["b0"]] + ([d["b4"]] if d["b4"] else []) + list(d["seq"].values()) + list(d["par"].values())
    f = front(pts)
    ax.plot([p[1] / 1000 for p in f], [p[0] for p in f], color=INK, lw=0.8, ls=(0, (1, 2)), zorder=1)
    if d["seq"]:
        ax.scatter([v[1] / 1000 for v in d["seq"].values()], [v[0] for v in d["seq"].values()], s=20, color=ACCENT, zorder=3, lw=0)
    if d["par"]:
        ax.scatter([v[1] / 1000 for v in d["par"].values()], [v[0] for v in d["par"].values()], s=22, facecolor="white",
                   edgecolor=ACCENT, lw=1.1, zorder=3)
    ax.scatter(d["b0n"][1] / 1000, d["b0n"][0], s=42, marker="s", color=BLUE, zorder=4)
    ax.scatter(d["b0"][1] / 1000, d["b0"][0], s=42, marker="s", color=NAVY, zorder=4)
    if d["b4"]:
        ax.scatter(d["b4"][1] / 1000, d["b4"][0], s=44, marker="D", color=GREY, zorder=4)
    for (kind, key, dx, dy, ha) in labels:
        if kind == "b0n":
            p, text, c = d["b0n"], native_name, BLUE
        elif kind == "b0":
            p, text, c = d["b0"], "B0-224", NAVY
        elif kind == "b4":
            p, text, c = d["b4"], "B4 merge", GREY
        else:
            p, text, c = d[kind][key], tok(key) + (" par" if kind == "par" else ""), ACCENT
        ax.annotate(text, (p[1] / 1000, p[0]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=8.5,
                    color=c, fontweight="bold" if kind in ("b0n", "b0", "b4") else "normal")
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.grid(True); ax.set_axisbelow(True)
    ax.set_title(title, pad=8)
    ax.set_xlabel("Throughput at batch 64 (thousand images / s)")


def legend_handles(par=True, b4=True):
    h = [Line2D([], [], marker="o", ls="", color=ACCENT, ms=5, label="Ours, sequential")]
    if par:
        h.append(Line2D([], [], marker="o", ls="", mfc="white", mec=ACCENT, mew=1.1, ms=5, label="Ours, parallel"))
    h += [Line2D([], [], marker="s", ls="", color=BLUE, ms=6, label="B0 native res."),
          Line2D([], [], marker="s", ls="", color=NAVY, ms=6, label="B0 at 224²")]
    if b4:
        h.append(Line2D([], [], marker="D", ls="", color=GREY, ms=5.5, label="B4 token merging"))
    h.append(Line2D([], [], color=INK, lw=0.8, ls=(0, (1, 2)), label="Pareto front"))
    return h


def pareto_canvas():
    fig = fig_pt(600, 300)
    ax = fig.add_axes([0.072, 0.155, 0.415, 0.735])
    pareto_axes(ax, C512, [("b0n", None, 2, -12, "center"), ("b0", None, -7, -1, "right"), ("b4", None, 2, -11, "center"),
                           ("seq", "0.15K1", -2, 11, "center"), ("par", "0.5K3", 8, 4, "left"), ("par", "0.5K2", 8, 3, "left"),
                           ("seq", "0.25K1", 8, 3, "left"), ("par", "0.15K3", 8, 2, "left")],
                "Canvas 512² · RTX 5090 D", (2, 23.5), (28, 64), "B0-512")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.legend(handles=legend_handles(), loc="lower left", bbox_to_anchor=(0.0, 0.0), handletextpad=0.3, labelspacing=0.3, borderpad=0.2)
    ax2 = fig.add_axes([0.572, 0.155, 0.415, 0.735])
    pareto_axes(ax2, C768, [("b0n", None, 7, 0, "left"), ("b0", None, -2, -11, "center"), ("seq", "0.15K1", -9, 2, "right"),
                            ("seq", "0.5K3", 8, 3, "left"), ("seq", "0.5K1", 8, 3, "left"), ("seq", "1.0K3", 8, 3, "left")],
                "Canvas 768² · RTX 4090", (0, 13.2), (20, 62), "B0-768")
    save(fig, "pareto_canvas.png")


def pareto_cub():
    fig = fig_pt(520, 300)
    ax = fig.add_axes([0.083, 0.155, 0.90, 0.735])
    pareto_axes(ax, CUB, [("b0n", None, 8, 0, "left"), ("b0", None, 8, 2, "left"), ("b4", None, -8, -2, "right"),
                          ("par", "0.5K2", 6, 7, "left"), ("par", "0.5K3", 0, 10, "center"),
                          ("seq", "0.15K1", -8, 0, "right"), ("par", "0.15K3", -8, -3, "right"), ("seq", "0.15K3", -8, -1, "right")],
                "CUB-200 · one checkpoint per variant, (ρ, K) set at test time · RTX 5090 D", (4, 27.5), (55, 87), "B0-448")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.legend(handles=legend_handles(), loc="lower left", bbox_to_anchor=(0.0, 0.0), handletextpad=0.3, labelspacing=0.3, borderpad=0.2)
    save(fig, "pareto_cub.png")


# ------------------------------------------------------------------ size strata (T6)
def strata():
    fig = fig_pt(300, 300)
    ax = fig.add_axes([0.175, 0.155, 0.80, 0.735])
    names = ["All birds", "Smallest\nthird", "Middle\nthird", "Largest\nthird"]
    d = [2.78, 7.94, 2.7, -2.30]; lo = [2.16, 6.7, 1.7, -3.3]; hi = [3.42, 9.2, 3.7, -1.3]
    cols = [GREY, ACCENT, ACCENT, ACCENT]
    ax.bar(range(4), d, 0.6, color=cols, alpha=0.92)
    ax.errorbar(range(4), d, yerr=[np.array(d) - lo, np.array(hi) - d], fmt="none", ecolor=INK, lw=0.8, capsize=2.5)
    for x, y, h, l in zip(range(4), d, hi, lo):
        ax.text(x, (h + 0.35) if y > 0 else (l - 0.35), f"{y:+.1f}".replace("-", "−"), ha="center", va="bottom" if y > 0 else "top", fontsize=9, fontweight="bold")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(range(4), names); ax.tick_params(axis="x", length=0)
    ax.set_ylim(-5, 11.5); ax.set_ylabel("Accuracy difference vs B0-224 (points)")
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_title("By object area · 2×100 par − B0-224", pad=8)
    save(fig, "strata.png")


# ------------------------------------------------------------------ ablation
def ablation():
    fig = fig_pt(500, 300)
    ax = fig.add_axes([0.345, 0.125, 0.625, 0.86])
    rows = [("Full model (B5)", 66.44, 0.29, ACCENT),
            ("A1 · no offset position code", 65.52, 0.21, GREY),
            ("A5 · no task signal q", 66.43, 0.28, GREY),
            ("A2 · entropy stop, τ = 0.2", 66.40, 0.0, GREY),
            ("Parallel looks (B5-par)", 66.43, 0.21, GREY),
            None,
            ("Resize glimpse (default)", 40.14, 0.10, ACCENT),
            ("A6 · learned top-K glimpse", 25.01, 1.03, GREY),
            None,
            ("A4 · coarse pass only", 8.23, 0.15, LIGHT)]
    y = 0; ticks = []; labels = []; heads = [0]
    for r in rows:
        if r is None:
            y += 0.95; heads.append(y); continue
        name, v, e, c = r
        ax.barh(y, v, 0.66, color=c, xerr=e if e else None, error_kw=dict(lw=0.7, capsize=1.5, ecolor=INK))
        ax.text(v + 1.4, y, f"{v:.1f}", va="center", ha="left", fontsize=9, fontweight="bold" if c == ACCENT else "normal")
        ticks.append(y); labels.append(name); y += 1
    ax.set_yticks(ticks, labels); ax.set_ylim(y - 0.4, -1.15); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 80); ax.set_xticks(range(0, 81, 20)); ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.set_xlabel("CUB-200 top-1 after 3 looks, 25 tokens each (%)")
    for h, t in zip(heads, ["LEARNED POLICY (STAGE B)", "GLIMPSE TYPE, RANDOM LOOKS (STAGE A)", "NO LOOK"]):
        ax.text(0.8, h - 0.74, t, fontsize=7.5, fontweight="bold", color=MUTED, va="center")
    save(fig, "ablation.png")


# ------------------------------------------------------------------ latency small multiples
def latency():
    fig = fig_pt(852, 232)
    panels = [("Compute per image", "GFLOPs", ["B0-224", "B4", "Ours"], [2.51, 1.41, 1.38], [NAVY, GREY, ACCENT], "{:.2f}", "lower is cheaper"),
              ("Batch 1 · eager · RTX 3090", "ms (p50)", ["B0-224", "B4", "Ours"], [4.19, 4.79, 23.75], [NAVY, GREY, ACCENT], "{:.1f}", "ours: 2.6 looks on average"),
              ("Batch 1 · CUDA graph · RTX 5090 D", "ms (p50)", ["B0-224", "B4", "Ours", "Ours par"], [0.72, 0.69, 2.22, 1.30],
               [NAVY, GREY, ACCENT, ACCENT], "{:.2f}", "graphs applied to every model"),
              ("Batch 64 · CUDA graph · RTX 5090 D", "thousand images / s", ["B0-224", "B4", "Ours", "Ours par"],
               [19.394, 23.772, 13.272, 16.717], [NAVY, GREY, ACCENT, ACCENT], "{:.1f}", "higher is faster")]
    lefts = [0.045, 0.290, 0.535, 0.780]
    for (title, ylabel, names, vals, cols, fmt, note), left in zip(panels, lefts):
        ax = fig.add_axes([left, 0.20, 0.205, 0.62])
        bars = ax.bar(range(len(vals)), vals, 0.6, color=cols)
        for b, n in zip(bars, names):
            if n == "Ours par":
                b.set_facecolor("white"); b.set_edgecolor(ACCENT); b.set_linewidth(1.2); b.set_hatch("////")
        for x, v in enumerate(vals):
            ax.text(x, v + max(vals) * 0.025, fmt.format(v), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(vals)), names); ax.tick_params(axis="x", length=0, labelsize=8.5)
        ax.set_ylim(0, max(vals) * 1.18); ax.set_ylabel(ylabel)
        ax.yaxis.grid(True); ax.set_axisbelow(True)
        ax.set_title(title, pad=8, fontsize=9)
        ax.text(0.0, -0.225, note, transform=ax.transAxes, fontsize=8.5, color=MUTED, va="top")
    save(fig, "latency.png")


# ------------------------------------------------------------------ UHD first-look hit rate
def uhd_hits():
    fig = fig_pt(420, 300)
    ax = fig.add_axes([0.115, 0.215, 0.87, 0.675])
    groups = ["Canvas-4K\n64 px look", "SeaDronesSee\n128 px look"]
    series = [("Learned, 14×14 grid", "#D9A6A3", [2.80, 6.05]),
              ("Learned, 28×28 tiled grid", ACCENT, [12.76, 20.83]),
              ("Target's cell, 14×14", "#A9C9B7", [9.38, 29.68]),
              ("Target's cell, 28×28", GREEN, [33.20, 84.66]),
              ("Exact target centre", "#3A4350", [100.0, 90.59])]
    w = 0.15
    for k, (name, c, ys) in enumerate(series):
        xs = np.arange(2) + (k - 2) * (w + 0.012)
        ax.bar(xs, ys, w, color=c, label=name)
        bar_labels(ax, xs, ys, dy=1.5)
    ax.set_xticks(range(2), groups); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 25)); ax.set_ylabel("First look covers ≥ 50% of the target (%)")
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_title("Where the first look lands at 3840 × 2160", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.46, -0.155), ncol=3, columnspacing=1.0, handlelength=1.0, handletextpad=0.4,
              borderpad=0, fontsize=8.5)
    save(fig, "uhd_hits.png")


# ------------------------------------------------------------------ DOTA: AP vs latency
def dota():
    fig = fig_pt(480, 300)
    ax = fig.add_axes([0.095, 0.155, 0.885, 0.735])
    pts = [("B0-224", 4.38, 92.03, NAVY, "s", True, (8, 3, "left")),
           ("B0-448", 5.85, 86.37, BLUE, "s", True, (8, -1, "left")),
           ("ToMe-224", 10.62, 89.76, GREY, "D", True, (8, 1, "left")),
           ("ToMe-448", 10.54, 87.63, GREY, "D", True, (8, -1, "left")),
           ("Ours, 1 look", 5.96, 72.27, ACCENT, "o", True, (8, 0, "left")),
           ("Ours, 3 looks", 15.16, 88.53, ACCENT, "o", True, (0, -11, "center")),
           ("Tiled grid, 1 look", 6.58, 83.10, ACCENT, "o", False, (8, 0, "left")),
           ("Tiled grid, 3 looks", 16.09, 90.87, ACCENT, "o", False, (8, 1, "left")),
           ("Saliency, 2 looks", 10.47, 89.91, AMBER, "^", True, (-8, 5, "right")),
           ("Tiled saliency, 3 looks", 15.73, 89.38, AMBER, "^", False, (8, -2, "left"))]
    for name, x, y, c, m, filled, (dx, dy, ha) in pts:
        ax.scatter(x, y, s=46 if m == "s" else 40, marker=m, facecolor=c if filled else "white", edgecolor=c, lw=1.2, zorder=3)
        ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=8.5,
                    color={AMBER: "#8A6412", GREY: "#5B6470"}.get(c, c), fontweight="bold" if name == "B0-224" else "normal")
    ax.set_xlim(2.5, 21.5); ax.set_ylim(68, 95.5); ax.set_xticks(range(4, 21, 4))
    ax.set_xlabel("Batch-1 latency, p50 (ms) · RTX 6000 Ada, FP32, shared GPU"); ax.set_ylabel("Image-level AP (%)")
    ax.grid(True); ax.set_axisbelow(True)
    ax.set_title("DOTA-v1.5 at 3840 × 2160 · small-vehicle presence · 109 scenes, 19 positive", pad=8)
    save(fig, "dota.png")


if __name__ == "__main__":
    h1(); pareto_canvas(); pareto_cub(); strata(); ablation(); latency(); uhd_hits(); dota()
