"""Slide 5: the three training stages, their losses, what each stage adds, and what is logged.
`build(s)` draws onto a slide that already has its title; it is used by build_deck.py and edit_slide5.py."""
from PIL import Image

from deckkit import ACCENT, FIGS, INK, MUTED, RULE2, X0, CW, caption, card, label, pic, rule, tb

TITLE = "Training: three stages, one label"
EQ_DPI = 400


def eq(s, name, x, y_mid, alt):
    """Place a formula image at its rendered size (points), vertically centred on y_mid."""
    w, h = Image.open(FIGS / name).size
    w, h = w / EQ_DPI * 72, h / EQ_DPI * 72
    pic(s, name, x, y_mid - h / 2, w, alt)
    return w


STAGES = [
    dict(tag="Stage 0 · full image", head="Learn the classes from the resized image",
         eq=("eq_stage0.png", "L0 equals label-smoothed cross-entropy of the full-image ViT on the 224 pixel image")),
    dict(tag="Stage A · read glimpses", head="Learn to read a look; a teacher picks where",
         eq=("eq_stageA.png", "LA equals the mean cross-entropy over k looks plus 0.5 times the cross-entropy of the coarse guess")),
    dict(tag="Stage B · where to look", head="Learn where to look; reward = gain in log p(y)",
         eq=("eq_stageB_reward.png", "Reward r_t equals log p_t of y minus log p_t-1 of y")),
]


def build(s):
    lx, lw, y0, h, gap = X0, 504, 104, 96, 14
    for i, st in enumerate(STAGES):
        y = y0 + i * (h + gap)
        card(s, lx, y, lw, h, accent=i == 2)
        label(s, lx + 16, y + 12, 300, st["tag"], color=ACCENT, size=8.5)
        tb(s, lx + 16, y + 28, lw - 32, 22, st["head"], size=14.5, bold=True)
        eq(s, *st["eq"][:1], lx + 16, y + 70, st["eq"][1])

    rx, rw = 588, CW - (588 - X0)
    label(s, rx, 104, rw, "What each stage adds")
    pic(s, "training_stages.png", rx, 122, rw, "Test accuracy after Stage 0, Stage A and Stage B on CUB-200 and Canvas 512")
    caption(s, rx, 302, rw, "Dashed bar: Stage A with ground-truth looks.", h=16)
    rule(s, rx, 330, rw, RULE2)
    tb(s, rx, 344, rw, 50, ["Stage A learns to read.", "Stage B learns where."], font="Georgia", size=17, bold=True,
       color=ACCENT, ls=1.2)
