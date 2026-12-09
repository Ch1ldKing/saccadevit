"""One-off (2026-12-09): bring the deck in line with the full-scale DOTA results (docs/DOTA_FULL.md).

Inserts an empty slide 16 (DOTA example) and an empty last slide (Appendix 6), each with the frame of its
neighbour (title, logo, bottom rule), and edits the few DOTA-dependent sentences on slides 5-8 and 14 in place,
so the group's PowerPoint edits elsewhere are kept. Then fill the new and rebuilt slides with

    python scripts/apply_tail.py 15 16 17 23 24
"""
import copy
import io
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu

sys.path.insert(0, str(Path(__file__).parent))
from deckkit import OUT, tb  # noqa: E402
from notes import NOTES  # noqa: E402

prs = Presentation(OUT)
assert len(prs.slides) == 22, "run once, on the 22-slide deck"


def framed_copy(src, position):
    """Empty slide with src's layout, title, logo and bottom rule, moved to 0-based `position`."""
    s = prs.slides.add_slide(src.slide_layout)
    s.shapes.title._element.getparent().replace(s.shapes.title._element, copy.deepcopy(src.shapes.title._element))
    for sh in src.shapes:
        if sh.shape_type == 13 and sh.top / 12700 < 60:
            p = s.shapes.add_picture(io.BytesIO(sh.image.blob), Emu(sh.left), Emu(sh.top), Emu(sh.width), Emu(sh.height))
            p._element.nvPicPr.cNvPr.set("descr", sh._element.nvPicPr.cNvPr.get("descr", ""))
        elif sh.shape_type == 1 and sh.top / 12700 > 500:
            s.shapes._spTree.append(copy.deepcopy(sh._element))
    ids = prs.slides._sldIdLst
    el = ids[-1]; ids.remove(el); ids.insert(position, el)
    return s


def set_para(slide, old, new):
    """Replace the text of the one paragraph that contains `old`, keeping its first run's formatting."""
    hits = [p for sh in slide.shapes if sh.has_text_frame for p in sh.text_frame.paragraphs if old in p.text]
    assert len(hits) == 1, (old, len(hits))
    runs = hits[0].runs
    runs[0].text = hits[0].text.replace(old, new)
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


slides = list(prs.slides)
framed_copy(slides[14], 15)                       # new slide 16, frame of slide 15
framed_copy(slides[21], 23)                       # new slide 24, frame of Appendix 5
slides = list(prs.slides)

set_para(slides[5], "On 4K aerial images, our model does not yet beat the resized-image baseline.",
         "On 4K aerial images, a reward for covering the target finds the vehicles in half the images, "
         "but only ties a tuned full-image model.")
set_para(slides[6], "4K · 3840 × 2160 · ONE SEED", "4K · 3840 × 2160")
set_para(slides[7], "The usual way: the whole image at 224², 196 tokens.",
         "The usual way: the whole image at 224², 196 tokens. On DOTA also 448².")
set_para(slides[7], "RTX 5090 D, RTX 4090", "RTX 5090 D, RTX 4090, RTX 6000 Ada")
set_para(slides[13], "It can recognise the target. It cannot find it.",
         "It can recognise the target. From the class label alone, it cannot find it.")
tb(slides[4], 54 + 220, 104 + 2 * 110 + 58, 504 - 236, 30, "On DOTA: + a reward for covering the vehicle (needs the boxes).",
   size=11.5, ls=1.2)
for n in (5, 6, 7, 8, 14):
    slides[n - 1].notes_slide.notes_text_frame.text = NOTES[n]
prs.save(OUT)
print("slides", len(prs.slides))
