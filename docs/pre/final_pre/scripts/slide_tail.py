"""Slides 12-16 in plain words: one figure, a few key points in normal-size type, one takeaway.
No grey captions. Numbers from docs/CURRENT_RESULTS.md (CUB and Canvas: three seeds; 4K: one seed)."""
from deckkit import ACCENT, CW, INK, RULE2, X0, label, pic, rule, tb

TITLES = {
    12: "Ablation Study",
    13: "Computation Time and FLOPs",
    14: "Experiments on 4K Images",
    15: "4K Aerial Images",
    16: "Conclusion",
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
    lead(s, "Why it fails at 4K: the 14 × 14 grid is too coarse to aim at a small target.")
    pic(s, "grid_geometry.png", X0, 114, 360, "4K sea frame with the 14 by 14 grid; zooms show the nearest-cell crop "
                                              "missing the swimmer on the 14 grid and covering 63 percent on the 28 grid")
    pic(s, "uhd_hits.png", 486, 112, 410, "Bar chart of first-look hit rate on Canvas-4K and SeaDronesSee for learned "
                                          "and oracle fixations on 14 and 28 grids")
    tb(s, X0, 416, 380, 60, [[("Yellow", {"bold": True}), ": the closest look the grid allows. ",
                              ("Red", {"bold": True}), ": the swimmer. On the 14 × 14 grid they do not overlap; "
                                                       "on a finer 28 × 28 grid, 63 %."]], size=12, ls=1.25)
    tb(s, 486, 408, 420, 50, "The first look covers the target only 3–6 % of the time (finer grid: 13–21 %). "
                             "Aimed exactly at the target, the model gets 61 % right.", size=12, ls=1.25)
    takeaway(s, 486, 462, 420, "It can recognise the target. It cannot find it.", h=22)


def build15(s):
    lead(s, "Why shrinking wins: the scene, not the vehicle, gives the answer.")
    pic(s, "dota.png", X0, 118, 480, "Scatter of image-level AP against batch-1 latency on DOTA for B0, ToMe, saliency "
                                     "and our configurations")
    x, w = 590, 316
    for i, (num, line) in enumerate([("92.0 AP", "shrinking the image: the best, and the fastest"),
                                     ("90.9 AP", "ours, best setting, almost 4× slower"),
                                     ("91.8 AP", "shrinking, with every vehicle painted out")]):
        big(s, x, 118 + i * 80, w, num, line, size=26, h_line=20)
    rule(s, x, 370, w, RULE2)
    takeaway(s, x, 382, w, "Without seeing a single vehicle, the model still knows: a parking lot means cars. "
                           "Looking closely cannot help here.", h=84)


def build16(s):
    rows = [("01", "The model learns where to look from the label alone: +17.7 pt over saliency.", INK),
            ("02", "For small targets, a few close looks beat shrinking: +5.1 pt, and faster.", INK),
            ("03", "One trained model; fast or accurate is chosen at test time.", INK),
            ("04", "Not solved yet: finding the target in 4K images.", ACCENT)]
    for i, (n, text, color) in enumerate(rows):
        y = 104 + i * 62
        tb(s, X0, y + 4, 40, 20, n, size=12.5, bold=True, color=ACCENT)
        tb(s, 100, y, 806, 28, text, size=19, color=color)
        rule(s, X0, y + 48, CW, RULE2)
    label(s, X0, 368, 100, "Next")
    tb(s, 100, 364, 806, 24, "A finer search for 4K, and tasks where the target itself decides the answer.", size=15)
    tb(s, X0, 450, CW, 24, "Thank you. Questions are welcome.", font="Georgia", size=17, bold=True)


BUILD = {12: build12, 13: build13, 14: build14, 15: build15, 16: build16}
