"""Slide 5: the three training stages, their losses, what each stage adds, and the Stage-B training curves on DOTA.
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
    dict(tag="Stage A · read glimpses", head="Learn how to read a look; a teacher picks where",
         eq=("eq_stageA.png", "LA equals the mean cross-entropy over k looks plus 0.5 times the cross-entropy of the coarse guess")),
    dict(tag="Stage B · where to look", head="Learn where to look; reward = gain in log p(y)",
         eq=("eq_stageB_reward.png", "Reward r_t equals log p_t of y minus log p_t-1 of y")),
]


def build(s):
    lx, lw, y0, h, gap = X0, 504, 100, 82, 6
    for i, st in enumerate(STAGES):
        y = y0 + i * (h + gap)
        card(s, lx, y, lw, h, accent=i == 2)
        label(s, lx + 16, y + 10, 300, st["tag"], color=ACCENT, size=8.5)
        tb(s, lx + 16, y + 24, lw - 32, 22, st["head"], size=14.5, bold=True)
        eq(s, *st["eq"][:1], lx + 16, y + 58, st["eq"][1])
    tb(s, lx + 220, y0 + 2 * (h + gap) + 44, lw - 236, 30, "On DOTA: + a hint, a reward for covering the car "
                                                           "(needs the boxes).", size=11.5, ls=1.2)
    pic(s, "dota_stageb.png", lx, 366, lw, "Two line charts of Stage B training on DOTA over ten epochs: policy entropy "
                                           "falls from evenly spread, faster with the hint; the share of a "
                                           "car covered by the looks rises to about one half")
    tb(s, lx, 470, lw, 32, "Stage B training on the aerial images, three seeds. The looks narrow down from evenly "
                           "spread, and with the hint they cover about half a car.", size=11.5, ls=1.2)

    rx, rw = 588, CW - (588 - X0)
    label(s, rx, 104, rw, "What each stage adds")
    pic(s, "training_stages.png", rx, 122, rw, "Test accuracy after Stage 0, Stage A and Stage B on CUB-200 and Canvas 512")
    caption(s, rx, 302, rw, "Dashed bar: Stage A with ground-truth looks.", h=16)
    rule(s, rx, 330, rw, RULE2)
    tb(s, rx, 344, rw, 50, ["Stage A learns how to read.", "Stage B learns where to look."], font="Georgia", size=17, bold=True,
       color=ACCENT, ls=1.2)
