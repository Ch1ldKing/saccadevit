"""Slide 6: key findings in plain words. Each column: what it is about, the number, what the number means,
and what it is compared with. Numbers from docs/CURRENT_RESULTS.md (mean of three seeds)."""
from deckkit import ACCENT, CW, INK, MUTED, X0, card, label, rect, rule, tb

TITLE = "Key Findings"

FINDINGS = [
    ("Where to look", "+17.7 pt", "Learned looks beat a saliency map",
     "CUB-200, two looks: 64.2 % against 46.5 %. Same model, same number of tokens."),
    ("Small targets", "+5.1 pt", "More accurate than shrinking the image, and faster",
     "Canvas 512², one look of 25 tokens: 39.6 % against 34.6 %, at 1.2× the speed."),
    ("High resolution", "6.2×", "Much faster than reading every pixel",
     "Canvas 768²: 6.2× the images per second of the full-resolution ViT, 5.7 pt lower accuracy."),
    ("Flexible budget", "1 model", "One trained model, many speed settings",
     "Choose looks and tokens per look at test time: 59 % to 81 % on CUB-200."),
]


def build(s):
    w, gap = 198, 20
    for i, (tag, num, head, detail) in enumerate(FINDINGS):
        x = X0 + i * (w + gap)
        rule(s, x, 106, w, INK, h=1)
        label(s, x, 118, w, tag, color=MUTED, size=9)
        tb(s, x, 136, w, 48, num, font="Georgia", size=36, bold=True, color=INK)
        tb(s, x, 190, w - 4, 40, head, size=13.5, bold=True, ls=1.15)
        tb(s, x, 236, w - 6, 58, detail, size=11, color=MUTED, ls=1.3)

    card(s, X0, 318, CW, 114, accent=True)
    label(s, X0 + 18, 331, 300, "Not solved yet", color=ACCENT)
    tb(s, X0 + 18, 350, CW - 36, 62, ["With the class label alone, the first look finds the target in only 3–6 % of 4K images "
                                      "(13–21 % with a finer grid).",
                                      "With a hint from the boxes, it finds the cars in half the aerial images, but only ties the "
                                      "best full-image model, at half its speed."],
       size=14, ls=1.25, after=6)

    tb(s, X0, 444, CW, 32, [[("pt", {"bold": True}), " = percentage points of top-1 accuracy.   ",
                             ("Speed", {"bold": True}), " = images per second at batch 64.   Mean of three seeds."]],
       size=10.5, color=MUTED)
