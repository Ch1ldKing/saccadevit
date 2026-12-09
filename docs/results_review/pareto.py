"""Accuracy–throughput Pareto comparison for the measured DOTA and Canvas runs."""
import argparse
from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from render import AMBER, PLUM, SLATE, TEAL, grid, heading, rows, save, stats, tables


@dataclass(frozen=True)
class Point:
    name: str
    family: str
    speed: float
    score: float
    measured: bool = True


STYLE = {
    "ViT": ("s", SLATE),
    "Token merging": ("D", PLUM),
    "B5": ("o", TEAL),
    "B5 parallel": ("^", AMBER),
    "B5 control": ("X", "#7d6f6d"),
}
DISPLAY_NAMES = {
    "ViT": "ViT-Tiny/16",
    "Token merging": "ToMe / CAiT-style merging",
    "B5": "SaccadeViT",
    "B5 parallel": "SaccadeViT parallel",
    "B5 control": "SaccadeViT controls",
}


def display(name):
    return (name.replace("B0-224", "ViT-Tiny/16 · 224 px")
            .replace("B0-448", "ViT-Tiny/16 · 448 px")
            .replace("B0 native", "ViT-Tiny/16 · native")
            .replace("B4 merge", "CAiT-style merging")
            .replace("B5-par", "SaccadeViT parallel")
            .replace("B5", "SaccadeViT"))


def frontier(points):
    """Keep measured points unless another matches or improves both axes and improves one."""
    measured = [point for point in points if point.measured]
    ordered = sorted(measured, key=lambda point: (point.speed, point.score), reverse=True)
    front = []
    for point in ordered:
        if not front or point.score > front[-1].score:
            front.append(point)
    return front[::-1]


def dota_points(dota, comparison=False):
    ap = {row[0]: stats(row[2])[0] for row in dota}
    timing = {name.strip(): int(fps) for name, _, fps
              in rows("DOTA_FULL.md", "## Eager FP32 timing", "Bootstrap intervals")}
    baselines = [("B0-224", "ViT"), ("ToMe-224", "Token merging"),
                 ("B0-448", "ViT"), ("ToMe-448", "Token merging")]
    points = [Point(name, family, timing[name], ap[f"{name}, 30 epochs"]) for name, family in baselines]
    looks = [
        ("B5 γ=0, K=1", "B5 control", "tiled-learned-K1", "B5 γ = 0, learned, K=1"),
        ("B5 γ=0, K=3", "B5 control", "tiled-learned-K3", "B5 γ = 0, learned, K=3"),
        ("Saliency γ=0, K=3", "B5 control", "tiled-saliency-K3", "B5 γ = 0, saliency positions (same weights), K=3"),
        ("B5, K=1", "B5", "tiled γ = 2-learned-K1", "B5 γ = 2, learned, K=1"),
        ("B5, K=3", "B5", "tiled γ = 2-learned-K3", "B5 γ = 2, learned, K=3"),
    ]
    points.extend(Point(name, family, timing[arm], ap[config]) for name, family, arm, config in looks)
    if comparison:
        return points
    # Alternate weights have AP measurements only. The open points are placed
    # at the corresponding default model's measured speed for reference.
    for name, family in baselines[2:]:
        for rate in ("1e-4", "3e-5"):
            score = ap[f"{name}, 30 epochs, lr {rate}"]
            points.append(Point(f"{name}, LR {rate}", family, timing[name], score, measured=False))
    return points


def canvas_points(canvas):
    points = []
    for name, tokens, accuracy, _, throughput, *_ in canvas:
        if name.startswith("B5"):
            family = "B5 parallel" if name.startswith("B5-par") else "B5"
            label = f"{'B5-par' if family == 'B5 parallel' else 'B5'}, {tokens}"
        else:
            family = "Token merging" if name == "B4 merge" else "ViT"
            label = {"B0 native": "B0 native", "B0 224": "B0-224", "B4 merge": "B4 merge"}[name]
        points.append(Point(label, family, int(throughput), float(accuracy)))
    return points


def draw_panel(ax, points, labels, scale=1):
    front = frontier(points)
    ax.plot([p.speed / scale for p in front], [p.score for p in front],
            color="#142538", lw=1.4, linestyle=(0, (4, 3)), zorder=2)
    for point in points:
        marker, color = STYLE[point.family]
        ax.scatter(point.speed / scale, point.score, marker=marker, s=49,
                   facecolors=color if point.measured else "white", edgecolors=color,
                   linewidths=1.5, alpha=.87 if point.measured else 1, zorder=3)
        if point.name in labels:
            dx, dy, anchor = labels[point.name]
            ax.annotate(display(point.name), (point.speed / scale, point.score), xytext=(dx, dy),
                        textcoords="offset points", ha=anchor, va="center", color=color, fontsize=8.4,
                        weight="bold", zorder=4)
    grid(ax)
    return front


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-only", action="store_true")
    comparison = parser.parse_args().comparison_only
    dota, _, canvas, _ = tables()
    fig, (left, right) = plt.subplots(1, 2, figsize=(14.2, 6.6))
    fig.subplots_adjust(left=.074, right=.972, bottom=.225, top=.753, wspace=.22)
    heading(fig, "Accuracy–throughput Pareto comparison",
            "Higher and farther right is better. Dashed lines connect the nondominated measured settings within each dataset.")

    left.set_title("A   DOTA v1.5", loc="left", fontweight="bold", fontsize=13, pad=24)
    left.text(0, 1.018, "394 scenes · RTX 6000 Ada · batch 4 · FP32 eager",
              transform=left.transAxes, color=SLATE, fontsize=9)
    ld = {
        "B5, K=3": (8, 1, "left"), "B5, K=1": (7, -13, "left"),
        "B0-448": (8, 2, "left"), "B0-224": (-6, 14, "right"),
        "ToMe-448": (-7, -5, "right"), "ToMe-224": (0, -10, "center"),
        "B0-448, LR 1e-4": (7, 0, "left"), "B0-448, LR 3e-5": (7, 0, "left"),
        "ToMe-448, LR 3e-5": (7, 0, "left"),
    }
    points = dota_points(dota, comparison)
    dota_front = draw_panel(left, points, ld)
    left.set(xlabel="Throughput (images/s)", ylabel="Image-level AP (%)",
             xlim=(168, 346), ylim=(88.65, 95.65), xticks=[180, 220, 260, 300, 340])

    right.set_title("B   Canvas 512²", loc="left", fontweight="bold", fontsize=13, pad=24)
    right.text(0, 1.018, "RTX 5090 D · batch 64 · BF16 CUDA Graph",
               transform=right.transAxes, color=SLATE, fontsize=9)
    rc = {
        "B0 native": (2, 12, "center"), "B5-par, 3×100": (8, 11, "left"),
        "B5-par, 2×49": (9, 6, "left"), "B5, 1×25": (-9, 7, "right"),
        "B0-224": (-7, -10, "right"), "B4 merge": (9, -9, "left"),
    }
    canvas_front = draw_panel(right, canvas_points(canvas[0]), rc, scale=1000)
    right.set(xlabel="Throughput (thousand images/s)", ylabel="Top-1 accuracy (%)",
              xlim=(2.4, 25.0), ylim=(31.0, 62.6), xticks=[4, 8, 12, 16, 20])

    handles = [Line2D([], [], linestyle="none", marker=marker, color=color, label=DISPLAY_NAMES[family])
               for family, (marker, color) in STYLE.items()]
    if not comparison:
        handles.append(Line2D([], [], linestyle="none", marker="s", markerfacecolor="white",
                              markeredgecolor=SLATE, label="AP only; default-model speed shown"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .093), ncol=len(handles),
               frameon=False, fontsize=9, columnspacing=1.5)
    fig.text(.045, .05,
             "Accuracy is averaged across 3 training seeds. DOTA timing was interleaved on a shared GPU. "
             + ("" if comparison else "Open points are excluded from the front."), fontsize=9, color=SLATE)
    save(fig, "comparison_pareto" if comparison else "pareto_dota_canvas")
    print("DOTA:", [(p.name, p.speed, p.score) for p in dota_front])
    print("Canvas:", [(p.name, p.speed, p.score) for p in canvas_front])


if __name__ == "__main__":
    main()
