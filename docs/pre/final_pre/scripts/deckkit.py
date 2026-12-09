"""Shared slide primitives for the final deck (geometry in points on a 960 x 540 slide)."""
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Pt


ROOT = Path(__file__).resolve().parents[1]
FIGS, ASSETS = ROOT / "figs", ROOT / "assets"
OUT = ROOT / "SaccadeViT_Final_Presentation.pptx"

INK, MUTED, ACCENT = "111418", "5B6470", "8C1D18"
RULE, RULE2, BORDER = "D8DEE6", "E5E9EF", "B8C0CC"
X0, CW = 54, 852
ALIGN = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}
ANCHOR = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}

prs = Presentation()
prs.slide_width, prs.slide_height = Pt(960), Pt(540)
prs.core_properties.title = "Saccade-style sampling for a light-weight ViT: final report"
prs.core_properties.author = "Group 3, ADBRC2"
LAYOUT = prs.slide_layouts[5]                      # title only


# ------------------------------------------------------------------ primitives
def _runs(p, para, d):
    for r in (para if isinstance(para, list) else [para]):
        text, o = (r, {}) if isinstance(r, str) else r
        o = {**d, **o}
        run = p.add_run(); run.text = text
        f = run.font
        f.name, f.size, f.bold, f.italic = o["font"], Pt(o["size"]), o["bold"], o["italic"]
        f.color.rgb = RGBColor.from_string(o["color"])
        rPr = run._r.get_or_add_rPr()
        if o.get("spc"):
            rPr.set("spc", str(int(o["spc"] * 100)))
        if o.get("sub"):
            rPr.set("baseline", "-25000")
        if o.get("sup"):
            rPr.set("baseline", "30000")


def _frame(tf, paras, align, anchor, ls, after, d):
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = ANCHOR[anchor]
    for i, para in enumerate([paras] if isinstance(paras, (str, tuple)) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = ALIGN[align]
        if ls:
            p.line_spacing = ls
        p.space_after = Pt(after)
        _runs(p, para, d)


def tb(s, x, y, w, h, paras, size=12.5, color=INK, font="Arial", bold=False, italic=False, align="l", anchor="t",
       ls=None, after=0, spc=None):
    """Text box. `paras` is a string, a (text, opts) run, or a list of paragraphs; a paragraph may be a list of runs."""
    box = s.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    _frame(box.text_frame, paras, align, anchor, ls, after, dict(font=font, size=size, bold=bold, italic=italic, color=color, spc=spc))
    return box


def rect(s, x, y, w, h, fill=None, line=None, lw=0.75):
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
    r.shadow.inherit = False
    if fill:
        r.fill.solid(); r.fill.fore_color.rgb = RGBColor.from_string(fill)
    else:
        r.fill.background()
    if line:
        r.line.color.rgb = RGBColor.from_string(line); r.line.width = Pt(lw)
    else:
        r.line.fill.background()
    return r


def rule(s, x, y, w, color=RULE, h=0.75):
    return rect(s, x, y, w, h, fill=color)


def pic(s, name, x, y, w, alt, folder=FIGS):
    p = s.shapes.add_picture(str(folder / name), Pt(x), Pt(y), width=Pt(w))
    p._element.nvPicPr.cNvPr.set("descr", alt)
    return p


def label(s, x, y, w, text, color=INK, size=9.5, align="l"):
    return tb(s, x, y, w, 14, text.upper(), size=size, bold=True, color=color, spc=1.3, align=align)


def caption(s, x, y, w, text, h=30):
    return tb(s, x, y, w, h, text, size=10.5, color=MUTED, ls=1.2)


def stat(s, x, y, w, number, text, size=30, color=INK, cap_h=44, cap_size=11.5):
    tb(s, x, y, w, size * 1.3, number, font="Georgia", size=size, bold=True, color=color)
    tb(s, x, y + size * 1.3 + 4, w, cap_h, text, size=cap_size, color=MUTED, ls=1.25)


def card(s, x, y, w, h, accent=False):
    rect(s, x, y, w, h, fill="FFFFFF", line=BORDER)
    if accent:
        rect(s, x, y, 2.25, h, fill=ACCENT)


def arrow(s, x, y, w=10, h=8):
    a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Pt(x), Pt(y), Pt(w), Pt(h))
    a.shadow.inherit = False
    a.fill.solid(); a.fill.fore_color.rgb = RGBColor.from_string(INK); a.line.fill.background()


def base(title, notes, logo=True, bottom=True):
    s = prs.slides.add_slide(LAYOUT)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Pt(X0), Pt(30), Pt(616), Pt(38)
    t.text_frame.clear()
    _frame(t.text_frame, title, "l", "t", None, 0, dict(font="Georgia", size=25.5, bold=True, italic=False, color=INK, spc=None))
    if logo:
        pic(s, "cuhksz_logo.png", 688, 17, 218, "The Chinese University of Hong Kong, Shenzhen", folder=ASSETS)
    if bottom:
        rule(s, X0, 510, CW, RULE2)
    s.notes_slide.notes_text_frame.text = notes
    return s


def _border(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    for k, (tag, spec) in enumerate([("a:lnL", None), ("a:lnR", None), ("a:lnT", top), ("a:lnB", bottom)]):
        ln = etree.Element(qn(tag))
        if spec:
            ln.set("w", str(int(spec[1] * 12700))); ln.set("cap", "flat"); ln.set("cmpd", "sng"); ln.set("algn", "ctr")
            etree.SubElement(etree.SubElement(ln, qn("a:solidFill")), qn("a:srgbClr")).set("val", spec[0])
            etree.SubElement(ln, qn("a:prstDash")).set("val", "solid")
        else:
            ln.set("w", "0"); etree.SubElement(ln, qn("a:noFill"))
        tcPr.insert(k, ln)


def table(s, x, y, widths, rows, size=10, row_h=20, aligns=None, strong=(), accent=(), group_starts=()):
    """Hairline table: spaced small-cap header, one rule under each row. `strong`/`accent` are body-row indices."""
    n, m = len(rows), len(widths)
    aligns = aligns or ["l"] + ["r"] * (m - 1)
    gf = s.shapes.add_table(n, m, Pt(x), Pt(y), Pt(sum(widths)), Pt(row_h * n))
    t = gf.table
    tblPr = t._tbl.tblPr
    tblPr.set("firstRow", "0"); tblPr.set("bandRow", "0")
    tblPr.find(qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"       # no style, no grid
    for j, w in enumerate(widths):
        t.columns[j].width = Pt(w)
    for i, row in enumerate(rows):
        t.rows[i].height = Pt(row_h)
        head = i == 0
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Pt(4); c.margin_top = c.margin_bottom = Pt(1)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            d = dict(font="Arial", size=size - 1.5 if head else size, bold=head or (i - 1) in strong, italic=False,
                     color=ACCENT if (i - 1) in accent else INK, spc=0.9 if head else None)
            tf = c.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]; p.alignment = ALIGN[aligns[j]]
            _runs(p, str(val).upper() if head else (str(val) or " "), d)
            _border(c, bottom=(INK, 0.75) if head or i == n - 1 else ("8A94A3", 0.75) if i in group_starts else (RULE, 0.5))
            c.fill.background()
    return gf


def kv_rows(s, x, y, w, items, key_w=92, pitch=26, size=11.5):
    """Key / value rows separated by hairlines (reference table style)."""
    for i, (k, v) in enumerate(items):
        yy = y + i * pitch
        tb(s, x, yy + 6, key_w, pitch - 8, k, size=size, bold=True)
        tb(s, x + key_w + 6, yy + 6, w - key_w - 6, pitch - 8, v, size=size, color=INK)
        rule(s, x, yy + pitch, w, RULE2)


SUB = lambda t: (t, {"sub": True})
