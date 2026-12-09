"""Figures for the training slide: the three loss formulas and what each training stage adds.
All numbers are test top-1 (%) from docs/CURRENT_RESULTS.md, mean of three seeds, 3 looks of 25 tokens."""
import matplotlib.pyplot as plt

from style import ACCENT, FIGS, GREEN, INK, LIGHT, MUTED, NAVY, fig_pt, save

# ------------------------------------------------------------------ formulas (rendered at slide size)
FORMULAS = {
    "eq_stage0.png": r"$\mathcal{L}_0 = \mathrm{CE}_\epsilon\left(f(\mathrm{resize}_{224}(x)),\ y\right)$",
    "eq_stageA.png": r"$\mathcal{L}_A = \frac{1}{k}\sum_{t=1}^{k}\mathrm{CE}_\epsilon(p_t,\,y) \;+\; 0.5\,\mathrm{CE}_\epsilon(p_0,\,y)$",
    "eq_stageB_reward.png": r"$r_t = \log p_t(y) - \log p_{t-1}(y)$",
    "eq_stageB_loss.png": r"$\mathcal{L}_B = -\,\hat{A}_t \log \pi(a_t) \;-\; 0.01\,H(\pi) \;+\; \frac{1}{K}\sum_{t}\mathrm{CE}_\epsilon(p_t,\,y)$",
}


def formulas(size=13):
    for name, tex in FORMULAS.items():
        fig = plt.figure(figsize=(6, 0.6))
        fig.text(0, 0.5, tex, fontsize=size, color=INK, va="center")
        fig.savefig(FIGS / name, dpi=400, bbox_inches="tight", pad_inches=0.02, transparent=True)
        plt.close(fig)
        print("saved", name)


# ------------------------------------------------------------------ what each stage adds
def stages():
    """Stage A bars use random looks; on CUB the dashed outline is the same Stage-A model with ground-truth looks."""
    fig = fig_pt(320, 176)
    panels = [("CUB-200", [76.30, 40.14, 66.44], 68.62, 90), ("Canvas 512²", [34.56, 6.41, 47.99], None, 60)]
    colors = [NAVY, LIGHT, ACCENT]
    for j, (title, vals, oracle, top) in enumerate(panels):
        ax = fig.add_axes([0.10 + j * 0.47, 0.14, 0.39, 0.70])
        if oracle is not None:
            ax.bar(1, oracle, 0.62, facecolor="none", edgecolor=GREEN, lw=1.0, ls=(0, (3, 2)), zorder=1)
            ax.text(1, oracle + top * 0.02, f"{oracle:.1f}", ha="center", va="bottom", fontsize=8.5, color=GREEN)
        ax.bar(range(3), vals, 0.62, color=colors, zorder=2)
        for x, v in enumerate(vals):
            inside = oracle is not None and x == 1
            ax.text(x, v + (-top * 0.075 if inside else top * 0.02), f"{v:.1f}", ha="center", va="bottom", fontsize=8.5,
                    fontweight="bold" if x == 2 else None, color=INK)
        ax.set_xticks(range(3), ["Stage 0", "Stage A", "Stage B"])
        ax.tick_params(axis="x", length=0, labelsize=8)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.set_ylim(0, top)
        ax.set_yticks(range(0, top + 1, 20 if top > 60 else 15))
        ax.yaxis.grid(True); ax.set_axisbelow(True)
        ax.set_title(title, fontsize=8.5, pad=6)
        if j == 0:
            ax.set_ylabel("Test top-1 (%)", fontsize=8)
    save(fig, "training_stages.png")


if __name__ == "__main__":
    formulas()
    stages()
