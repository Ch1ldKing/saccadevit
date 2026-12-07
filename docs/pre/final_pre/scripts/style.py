"""Shared look for every figure in the final deck (matches the reference slides)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figs"
ASSETS = ROOT / "assets"
FIGS.mkdir(exist_ok=True)

INK = "#111418"
MUTED = "#5B6470"
RULE = "#D8DEE6"
RULE2 = "#E5E9EF"
ACCENT = "#8C1D18"        # ours
NAVY = "#1F3A5F"          # B0-224
BLUE = "#4C78A8"          # B0 native
GREY = "#8A94A3"          # B4 / ToMe
LIGHT = "#C3CAD5"         # random
AMBER = "#C28F2C"         # saliency
GREEN = "#3B7A57"         # oracle

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 9,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "grid.color": RULE2,
    "grid.linewidth": 0.6,
    "savefig.dpi": 300,
    "figure.dpi": 100,
    "mathtext.fontset": "stix",
})


def fig_pt(w, h):
    """Figure whose size in points equals its placement on the 960x540 pt slide."""
    return plt.figure(figsize=(w / 72, h / 72))


def save(fig, name, **kw):
    path = FIGS / name
    fig.savefig(path, facecolor="white", **kw)
    plt.close(fig)
    print("saved", path.name)
    return path
