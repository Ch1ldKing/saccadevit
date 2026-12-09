"""One-off: plain-language text for slides 9-11, applied in place (figures and layout kept).
Also rewrites the same strings in build_deck.py so a rebuild gives the same text."""
import pathlib
import sys

from pptx import Presentation
from pptx.util import Pt

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from deckkit import OUT  # noqa: E402
from notes import NOTES  # noqa: E402

EDITS = {
    9: {
        2: ("Learned fixations come close to the oracle", "The model learns where to look"),
        6: ("Fig. 5. Same weights and glimpse, different fixations (25 tokens per look). Canvas random and saliency bars use Stage-A weights.",
            "Fig. 5. Same model, same looks; only where they land changes (25 tokens per look). Canvas random and saliency bars use the Stage-A model."),
        8: ("learned against saliency on CUB-200, two looks (CI 16.6 to 18.8)",
            "learned looks over saliency looks on CUB-200, two looks each"),
        10: ("from the ground-truth oracle after three looks (66.4 against 68.8)",
             "below the oracle, which is told where the bird is (66.4 % against 68.8 %)"),
        12: ("Canvas 512²: 48.0 % learned, 15.2 % saliency, 6.4 % random.",
             "On Canvas the gap is larger: 48 % learned against 15 % for saliency, which the distractors fool."),
        13: ("The class label alone teaches the model where to look.",
             "From the class label alone, the model learns where to look."),
    },
    10: {
        6: ("Fig. 6. Accuracy against batch-64 throughput on Canvas. Labels give looks × tokens per look. Mean of three seeds.",
            "Fig. 6. Each dot is one setting of our model (looks × tokens per look). Up and to the right is better: more accurate and faster. Mean of three seeds."),
        8: ("over B0-224 at 1.2× its throughput (512², one look of 25 tokens)",
            "more accurate than shrinking the image, and 1.2× as fast (512², one look of 25 tokens)"),
        10: ("the throughput of native-resolution B0 at 768², for −5.7 pt",
             "faster than reading every pixel at 768², for 5.7 pt lower accuracy"),
        12: ("Token merging (B4) reaches 33.7 %: no better than plain resizing.",
             "Token merging reaches 33.7 %, no better than shrinking: the detail is already gone."),
    },
    11: {
        2: ("One checkpoint, budget chosen at test time", "One model, speed chosen at test time"),
        7: ("Fig. 7. Left: CUB-200 operating points from one checkpoint. Right: gain of 2 × 100 tokens (parallel) over B0-224 by bird size, with 95 % CI.",
            "Fig. 7. Left: one trained model, run with different numbers of looks and tokens. Right: gain over shrinking the image, by bird size, with 95 % CI."),
        10: ("two parallel looks of 100 tokens against B0-224",
             "two looks of 100 tokens, run together, against shrinking the image"),
        12: ("smallest and largest third of the birds", "small birds gain; large birds lose a little"),
        14: ("CIFAR-100 control: without local detail, no benefit",
             "CIFAR-100: the object fills the picture, so looking closer does not help"),
    },
}
MOVE = {9: {12: (300, 48), 13: (360, 44)}}  # shape id: (top, height) in pt

prs = Presentation(OUT)
slides = list(prs.slides)
for n, edits in EDITS.items():
    s = slides[n - 1]
    shapes = {sh.shape_id: sh for sh in s.shapes}
    for sid, (old, new) in edits.items():
        tf = shapes[sid].text_frame
        assert tf.text == old, (n, sid, tf.text)
        for p in tf.paragraphs[1:]:
            p._p.getparent().remove(p._p)
        runs = tf.paragraphs[0].runs
        for r in runs[1:]:
            r._r.getparent().remove(r._r)
        runs[0].text = new
    for sid, (top, h) in MOVE.get(n, {}).items():
        shapes[sid].top, shapes[sid].height = Pt(top), Pt(h)
    s.notes_slide.notes_text_frame.text = NOTES[n]
prs.save(OUT)

src = pathlib.Path(__file__).with_name("build_deck.py")
t = src.read_text(encoding="utf-8")
for edits in EDITS.values():
    for old, new in edits.values():
        assert t.count(old) == 1, old
        t = t.replace(old, new)
t = t.replace('tb(s, 646, 304, 260, 40, "On Canvas', 'tb(s, 646, 300, 260, 48, "On Canvas')
t = t.replace('tb(s, 646, 356, 260, 44, "From the class', 'tb(s, 646, 360, 260, 44, "From the class')
src.write_text(t, encoding="utf-8")
print("slides 9-11 updated")
