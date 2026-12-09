"""Replace slides 12-17, 23 and 24 (or those given as arguments) in place with the plain versions from slide_tail (title, logo and bottom rule kept)."""
import copy
import sys
from pathlib import Path

from pptx import Presentation

sys.path.insert(0, str(Path(__file__).parent))
import slide_tail  # noqa: E402
from deckkit import OUT  # noqa: E402
from notes import NOTES  # noqa: E402

prs = Presentation(OUT)
slides = list(prs.slides)
only = [int(a) for a in sys.argv[1:]] or list(slide_tail.BUILD)
for n, build in ((k, slide_tail.BUILD[k]) for k in only):
    s = slides[n - 1]
    for sh in list(s.shapes):
        keep = sh.is_placeholder or (sh.shape_type == 13 and sh.top / 12700 < 60) or sh.top / 12700 > 500
        if not keep:
            sh._element.getparent().remove(sh._element)
    runs = s.shapes.title.text_frame.paragraphs[0].runs
    for r in runs[1:]:
        r._r.getparent().remove(r._r)
    runs[0].text = slide_tail.TITLES[n]
    build(s)
    ns = s.notes_slide
    if ns.notes_text_frame is None:                     # a slide added by python-pptx gets a notes page without a body box
        ref = next(x.notes_slide for x in slides if x.has_notes_slide and x.notes_slide.notes_text_frame is not None)
        ns.shapes._spTree.append(copy.deepcopy(ref.notes_placeholder._element))
    ns.notes_text_frame.text = NOTES[n]
prs.save(OUT)
print("replaced slides", only)
