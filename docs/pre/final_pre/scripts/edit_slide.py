"""Replace the body of one slide in the saved deck, in place, keeping every other slide and, on that slide,
its title (as edited in PowerPoint), the logo and the bottom rule. Close the deck in PowerPoint first.

    python scripts/edit_slide.py 5 slide_training
    python scripts/edit_slide.py 6 slide_findings
"""
import importlib
import sys
from pathlib import Path

from pptx import Presentation

sys.path.insert(0, str(Path(__file__).parent))
from deckkit import OUT  # noqa: E402
from notes import NOTES  # noqa: E402

n, module = int(sys.argv[1]), importlib.import_module(sys.argv[2])
prs = Presentation(OUT)
s = list(prs.slides)[n - 1]
for sh in list(s.shapes):
    keep = sh.is_placeholder or (sh.shape_type == 13 and sh.top / 12700 < 60) or sh.top / 12700 > 500
    if not keep:
        sh._element.getparent().remove(sh._element)
module.build(s)
s.notes_slide.notes_text_frame.text = NOTES[n]
prs.save(OUT)
print(f"slide {n} replaced with {module.__name__} in {OUT.name}")
