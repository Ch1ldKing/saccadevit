"""Replace slide 5 of the saved deck with the training slide, in place, keeping every other slide,
the logo and the bottom rule. Run with PowerPoint closed (or the deck closed in it)."""
import sys
from pathlib import Path

from pptx import Presentation

sys.path.insert(0, str(Path(__file__).parent))
import slide_training  # noqa: E402
from deckkit import OUT, _frame, INK  # noqa: E402
from notes import NOTES  # noqa: E402

prs = Presentation(OUT)
s = list(prs.slides)[4]
for sh in list(s.shapes):
    keep = sh.is_placeholder or (sh.shape_type == 13 and sh.top / 12700 < 60) or sh.top / 12700 > 500
    if not keep:
        sh._element.getparent().remove(sh._element)
# the title is kept as edited in PowerPoint
slide_training.build(s)
s.notes_slide.notes_text_frame.text = NOTES[5]
prs.save(OUT)
print("slide 5 replaced in", OUT.name)
