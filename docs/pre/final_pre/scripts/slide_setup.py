"""Slide 8: who we compare against, how we score, and the setup, in plain words.
The B/A codes stay in small grey type because the result charts use them."""
from deckkit import ACCENT, INK, MUTED, RULE2, X0, label, rule, tb

TITLE = "Baselines, Metrics and Setup"

BASELINES = [
    ("Shrink the image", "B0-224", "The usual way: the whole image at 224², 196 tokens. On DOTA also 448²."),
    ("Read every pixel", "B0-native", "The whole image at full resolution. Accurate but slow."),
    ("Random looks", "B1", "Our looks, placed at random."),
    ("Saliency looks", "B2", "Our looks, placed where the image is most striking."),
    ("Oracle looks", "Oracle", "Our looks, placed on the true object box: the upper bound."),
    ("Token merging", "B4 · ToMe", "Shrink the image, then merge similar tokens to save time."),
]
METRICS = [
    ("Accuracy", "Share of test images classified correctly"),
    ("AP", "Average precision, for the yes/no 4K tasks: are images with the target ranked above those without? 100 = perfect."),
    ("Hit rate", "Share of looks that cover half of the target"),
    ("Speed", "Images per second, and time per image"),
]
SETUP = [
    ("Model", "ViT-Tiny, 5.7 M parameters, ImageNet weights"),
    ("Budget", "25 to 196 tokens per look, up to 3 looks"),
    ("Repeats", "Three seeds, 95 % confidence intervals"),
    ("GPUs", "RTX 5090 D, RTX 4090, RTX 6000 Ada"),
]


def rows(s, x, y, w, items, key_w=72, pitch=30, tall=(), extra=16):
    """Key / value rows; rows whose key is in `tall` get `extra` pt for a second line. Returns the bottom."""
    yy = y
    for k, v in items:
        h = pitch + (extra if k in tall else 0)
        tb(s, x, yy + 7, key_w, h - 8, k, size=11.5, bold=True)
        tb(s, x + key_w + 6, yy + 7, w - key_w - 6, h - 8, v, size=11.5)
        rule(s, x, yy + h, w, RULE2)
        yy += h
    return yy


def build(s):
    lx, lw, kw, pitch = X0, 470, 150, 42
    label(s, lx, 100, lw, "Who we compare against")
    rule(s, lx, 118, lw, INK)
    for i, (name, code, desc) in enumerate(BASELINES):
        yy = 118 + i * pitch
        tb(s, lx, yy + 7, kw, 16, name, size=12.5, bold=True)
        tb(s, lx, yy + 24, kw, 12, code, size=9, color=MUTED)
        tb(s, lx + kw + 8, yy + 8, lw - kw - 8, pitch - 10, desc, size=11.5, ls=1.2)
        rule(s, lx, yy + pitch, lw, RULE2)
    tb(s, lx, 384, lw, 20, "Same ViT-Tiny for all. The looks differ only in where they land.", size=14, bold=True, color=ACCENT)
    tb(s, lx, 410, lw, 30, "Grey codes are the labels used in the result charts. Further variants (B3, A1–A6) "
                           "appear in the ablation and the appendix.", size=10, color=MUTED, ls=1.25)

    rx, rw = 570, 336
    label(s, rx, 100, rw, "How we score")
    rule(s, rx, 118, rw, INK)
    rows(s, rx, 118, rw, METRICS, tall=("AP",), extra=30)
    label(s, rx, 292, rw, "Setup")
    rule(s, rx, 310, rw, INK)
    rows(s, rx, 310, rw, SETUP)
