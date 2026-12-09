"""Slide 7: all six benchmarks on one slide, two rows of three, one plain sentence each.
Top row: the controlled benchmarks of the main results. Bottom row: the 4K benchmarks (one seed)."""
from deckkit import ACCENT, CW, MUTED, RULE2, X0, label, pic, rule, tb

TITLE = "Benchmarks"
ROWS = [
    ("Main benchmarks · 224² to 768² · three seeds", [
        ("tile_cub_wide.png", "CUB-200", "200 bird species; telling them apart needs fine detail.",
         "Six bird photographs from CUB-200"),
        ("tile_canvas_wide.png", "Canvas 512² and 768²", "Our own: one tiny object in a large noisy picture.",
         "Synthetic canvas with one boxed target, shown at native resolution and after resizing to 224"),
        ("tile_cifar_wide.png", "CIFAR-100", "Control: the object fills the picture, nothing small to find.",
         "Six upsampled CIFAR-100 images"),
    ]),
    ("4K · 3840 × 2160 · one seed", [
        ("tile_canvas4k.png", "Canvas-4K", "The Canvas model, tested on 4K pictures without retraining.",
         "4K synthetic canvas with a magnified inset of the target"),
        ("tile_sea.png", "SeaDronesSee", "Real drone video of the sea: is a swimmer in the frame?",
         "Drone frame of open water with two swimmers magnified in an inset"),
        ("tile_dota.png", "DOTA", "Real aerial images: is a small vehicle in the scene?",
         "Aerial image of an industrial site with small vehicles boxed in yellow"),
    ]),
]


def build(s):
    pitch, iw, tw = 288, 232, 276
    for r, (row_label, items) in enumerate(ROWS):
        y = 88 + r * 204
        label(s, X0, y, 420, row_label, color=ACCENT, size=8.5)
        if r == 0:
            tb(s, X0 + CW - 420, y - 1, 420, 14, "Fig. 4. Red and yellow boxes mark the targets.", size=9,
               color=MUTED, align="r")
        rule(s, X0, y + 15, CW, RULE2)
        for i, (f, name, line, alt) in enumerate(items):
            x = X0 + i * pitch
            pic(s, f, x, y + 22, iw, alt)
            tb(s, x, y + 158, tw, 18, name, size=13.5, bold=True)
            tb(s, x, y + 177, tw, 30, line, size=11, color=MUTED, ls=1.25)
