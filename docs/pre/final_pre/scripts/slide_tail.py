"""Slides 12-17 in plain words: one figure, a few key points in normal-size type, one takeaway.
No grey captions. Numbers from docs/CURRENT_RESULTS.md (CUB and Canvas: three seeds), docs/DOTA_FULL.md
(full-scale DOTA: 394 test images, three seeds). Also the two DOTA appendix slides (23, 24)."""
from deckkit import ACCENT, CW, INK, RULE2, X0, caption, label, pic, rule, table, tb

TITLES = {
    12: "Ablation Study",
    13: "Computation Time and FLOPs",
    14: "Experiments on 4K Images",
    15: "4K Aerial Images",
    16: "Finding the Cars",
    17: "Conclusion",
    23: "Appendix 5 · DOTA and significance tests",
    24: "Appendix 6 · DOTA training curves",
}


def point(s, x, y, w, tag, head, line, tag_color=ACCENT):
    label(s, x, y, w, tag, color=tag_color, size=9)
    tb(s, x, y + 16, w, 20, head, size=15, bold=True)
    tb(s, x, y + 38, w, 22, line, size=12.5)


def big(s, x, y, w, number, line, size=28, h_line=36):
    tb(s, x, y, w, 36, number, font="Georgia", size=size, bold=True)
    tb(s, x, y + 40, w, h_line, line, size=12.5, ls=1.25)


def takeaway(s, x, y, w, text, h=44):
    tb(s, x, y, w, h, text, size=15, bold=True, color=ACCENT, ls=1.25)


def build12(s):
    lead(s, "We remove one part at a time and see how much accuracy drops.")
    pic(s, "ablation.png", X0, 114, 480, "Horizontal bars of CUB accuracy for the full model and ablations A1, A5, A2, "
                                         "parallel, resize glimpse, A6 and A4")
    tb(s, X0, 408, 480, 50, "Accuracy on birds after three looks. Top: the full model with one part removed. "
                            "Middle: two ways to turn a look into tokens. Bottom: no close looks at all.", size=12, ls=1.25)
    x, w = 590, 316
    items = [("Matters", "Turning a look into tokens", "Whole crop as 25 tokens: 40 %. Best 25 patches: 25 %."),
             ("Matters", "Looking closely", "Only one rough look at the whole image: 8 %."),
             ("No effect", "Position code, task signal", "Removing either changes less than 1 pt."),
             ("Free", "Early stop, parallel looks", "Same accuracy; parallel looks cut 2.2 ms to 1.3 ms.")]
    for i, (tag, head, line) in enumerate(items):
        y = 114 + i * 84
        label(s, x, y, w, tag, color=ACCENT if tag == "Matters" else INK, size=9)
        tb(s, x, y + 16, w, 20, head, size=15, bold=True)
        tb(s, x, y + 38, w, 34, line, size=12.5, ls=1.2)
        rule(s, x, y + 78, w, RULE2)
    takeaway(s, x, 452, w, "What matters: looking closely, and keeping the whole crop in each look.")


def build13(s):
    lead(s, "Less arithmetic does not mean less time: a tiny model is slowed by every call to the GPU.")
    pic(s, "latency.png", X0, 114, 820, "Four bar charts: GFLOPs, eager batch-1 latency, CUDA-graph batch-1 latency and "
                                        "batch-64 throughput for B0-224, B4 and ours")
    tb(s, X0, 344, CW, 18, "From left: computation per image; time for one image, in two GPU settings; "
                           "images per second in batches of 64.", size=12)
    for i, (num, line) in enumerate([("−45 %", "less computation than shrinking the image"),
                                     ("1.8× to 5.7×", "slower, for one image at a time"),
                                     ("2.2 → 1.3 ms", "when all looks run in one call")]):
        big(s, X0 + i * 290, 384, 272, num, line, size=24, h_line=20)
    takeaway(s, X0, 466, CW, "We are faster than reading every pixel, not faster than shrinking the image.", h=24)


def lead(s, text):
    """One plain sentence under the title that says what the slide shows."""
    tb(s, X0, 84, CW, 22, text, size=15, bold=True)


def build14(s):
    lead(s, "Why the first try failed at 4K: the 14 × 14 grid is too coarse to aim at a small target.")
    pic(s, "grid_geometry.png", X0, 114, 360, "4K sea frame with the 14 by 14 grid; zooms show the nearest-cell crop "
                                              "missing the swimmer on the 14 grid and covering 63 percent on the 28 grid")
    pic(s, "uhd_hits.png", 486, 112, 410, "Bar chart of first-look hit rate on Canvas-4K and SeaDronesSee for learned "
                                          "and oracle fixations on 14 and 28 grids")
    tb(s, X0, 416, 380, 60, [[("Yellow", {"bold": True}), ": the closest look the grid allows. ",
                              ("Red", {"bold": True}), ": the swimmer. On the 14 × 14 grid they do not overlap; "
                                                       "on a finer 28 × 28 grid, 63 %."]], size=12, ls=1.25)
    tb(s, 486, 408, 420, 50, "The first look covers the target only 3–6 % of the time (finer grid: 13–21 %). "
                             "Aimed exactly at the target, the model gets 61 % right.", size=12, ls=1.25)
    takeaway(s, 486, 452, 420, "It can recognise the target. From the class label alone, it cannot find it.", h=44)


def build15(s):
    lead(s, "With a hint in training, the model learns to look at the cars.")
    pic(s, "dota_full.png", X0, 112, 500, "Left: share of car images where a look finds a car after one to three looks, "
                                          "for ours with and without the hint, saliency and random looks. Right: test AP "
                                          "with standard deviation for the full-image baselines and ours")
    tb(s, X0, 412, 500, 34, "Left: how often a look finds a car. Right: accuracy. "
                            "Hint: a reward for covering the car, used only in training.", size=12, ls=1.25)
    x, w = 590, 316
    for i, (num, line) in enumerate([("51 %", "of car images: a look finds a car (saliency: 20 %)"),
                                     ("94.0 AP", "ours: better than shrinking the image (92.0)"),
                                     ("94.9 AP", "the best full-image model: a tie, and 2× faster")]):
        big(s, x, 112 + i * 80, w, num, line, size=26, h_line=20)
    rule(s, x, 356, w, RULE2)
    takeaway(s, x, 368, w, "It finds the cars, but only ties the best full-image model.", h=44)


def build16(s):
    lead(s, "Only one method looks at the cars, yet all three are 96 % sure there are cars.")
    pic(s, "dota_example.png", X0, 112, CW, "One aerial test image shown three times with the three numbered looks of "
                                            "saliency, ours without and ours with the hint, and below each the three "
                                            "crops; only two crops of the model with the hint contain cars")
    tb(s, X0, 418, CW, 18, "Yellow: cars. Squares: the three looks. Below: what each look sees.", size=12)
    takeaway(s, X0, 446, CW, "The scene gives the answer: with every car painted grey, over 90 % are still found.", h=24)


def build17(s):
    rows = [("01", "The model learns where to look from the label alone: +17.7 pt over saliency.", INK),
            ("02", "For small targets, a few close looks beat shrinking: +5.1 pt, and faster.", INK),
            ("03", "One trained model; fast or accurate is chosen at test time.", INK),
            ("04", "4K: with a hint from the boxes it finds the cars, but only ties a tuned full image.", ACCENT)]
    for i, (n, text, color) in enumerate(rows):
        y = 104 + i * 62
        tb(s, X0, y + 4, 40, 20, n, size=12.5, bold=True, color=ACCENT)
        tb(s, 100, y, 806, 28, text, size=19, color=color)
        rule(s, X0, y + 48, CW, RULE2)
    label(s, X0, 368, 100, "Next")
    tb(s, 100, 364, 806, 24, "Finding the target at 4K without box labels, and tasks where the target itself decides the answer.", size=15)
    tb(s, X0, 450, CW, 24, "Thank you. Questions are welcome.", font="Georgia", size=17, bold=True)


def build23(s):
    """Appendix 5: full-scale DOTA results, and the paired bootstrap tests on CUB-200 and DOTA."""
    label(s, X0, 96, 380, "DOTA-v1.5 · is there a car? · 394 test images")
    rows = [["Model", "AP %", "Cars hidden", "Hit %", "ms"],
            ["B0-224, shrink", "90.2 ± 2.1", "90.0", "—", "4.4"],
            ["B0-448, shrink", "92.0 ± 1.1", "90.5", "—", "7.5"],
            ["B0-448, lr 3e-5", "94.9 ± 1.7", "—", "—", "7.5"],
            ["ToMe-224", "90.1 ± 2.1", "—", "—", "12.2"],
            ["ToMe-448", "91.9 ± 1.1", "—", "—", "10.8"],
            ["ToMe-448, lr 3e-5", "94.3 ± 1.4", "—", "—", "10.8"],
            ["Ours, no hint", "90.8 ± 1.1", "89.3", "32.4", "15.9"],
            ["Ours + hint", "94.0 ± 1.8", "91.9", "50.9", "15.8"],
            ["Saliency looks, same weights", "91.1 ± 2.5", "—", "20.4", "16.6"],
            ["Random looks, same weights", "89.8 ± 1.5", "—", "9.2", "—"]]
    table(s, X0, 114, [148, 70, 66, 46, 46], rows, size=9.5, strong={7}, group_starts={7}, row_h=20)
    caption(s, X0, 342, 376, "Mean ± SD over three seeds. 394 scenes on a 3840 × 2160 canvas, 109 of them native 4K. "
                             "Cars hidden: every car painted grey. Hit: a look covers half a car, in the 211 images with cars. "
                             "Hint: a reward for covering the car (coverage reward). lr 3e-5 is the best rate on test; "
                             "validation picks 1e-4 (B0-448: 92.9). Ours: 28 × 28 grid, three looks of 100 tokens. "
                             "Batch-1 time on an RTX 6000 Ada, FP32.", h=84)
    label(s, 450, 96, 456, "Paired bootstrap on CUB-200 · three seeds pooled")
    rows = [["Comparison (B against A)", "Accuracy %", "Δ pt [95 % CI]"],
            ["Saliency vs random, 2 looks", "32.88 → 46.53", "+13.65 [+12.51, +14.77]"],
            ["Learned vs saliency, 2 looks", "46.53 → 64.22", "+17.68 [+16.59, +18.83]"],
            ["Task signal q on vs off", "64.58 → 64.22", "−0.37 [−0.88, +0.15]"],
            ["Stop at τ = 0.2 vs 3 looks", "66.44 → 66.40", "−0.04 [−0.09, +0.01]"],
            ["B5-par 2 × 100 vs B0-224", "76.30 → 79.09", "+2.78 [+2.16, +3.42]"]]
    table(s, 450, 114, [178, 110, 168], rows, size=9.5, strong={1, 4}, row_h=20)
    caption(s, 450, 238, 456, "The last comparison by bird size: smallest third +7.94 pt, largest third −2.30 pt.", h=16)
    label(s, 450, 272, 456, "Paired bootstrap on DOTA · ours + hint against")
    rows = [["Baseline", "AP %", "Δ pt [95 % CI]"],
            ["B0-224, shrink", "90.20 → 94.00", "+3.80 [+1.15, +6.36]"],
            ["B0-448, shrink", "91.96 → 94.00", "+2.04 [+0.12, +4.11]"],
            ["B0-448, lr 1e-4 (picked by val)", "92.92 → 94.00", "+1.08 [−1.28, +3.59]"],
            ["B0-448, lr 3e-5", "94.90 → 94.00", "−0.89 [−3.09, +1.26]"],
            ["Saliency looks, same weights", "91.05 → 94.00", "+2.95 [+0.98, +4.93]"],
            ["Ours, no hint", "90.75 → 94.00", "+3.25 [+1.52, +5.02]"]]
    table(s, 450, 290, [178, 110, 168], rows, size=9.5, strong={3}, row_h=20)
    caption(s, 450, 434, 456, "Mean over three seeds; scene bootstrap. Our own learning rate was not tuned.", h=16)


def build24(s):
    """Appendix 6: training curves of the full-scale DOTA runs (SwanLab, data/dota_swanlab.json)."""
    label(s, X0, 96, CW, "Full-scale DOTA · three seeds · line: mean, band: range")
    pic(s, "dota_training.png", X0, 114, CW, "Four line charts: Stage-B policy entropy with and without the hint, "
                                             "coverage of a car box during Stage B, training accuracy of the full-image "
                                             "baselines and Stage A, and validation AP per epoch")
    caption(s, X0, 372, CW, "Left two: with the hint (coverage reward) the looks become focused faster (lower entropy) and cover "
                            "about half a car box by epoch 6. Right two: the full-image baselines reach 100 % training "
                            "accuracy within about 15 epochs and their validation AP peaks early. The best validation AP is "
                            "95–98 % on only 122 scenes, too close to the ceiling to rank models reliably. "
                            "Source: SwanLab project Ch1ldKing/saccadevit.", h=60)


BUILD = {12: build12, 13: build13, 14: build14, 15: build15, 16: build16, 17: build17, 23: build23, 24: build24}
