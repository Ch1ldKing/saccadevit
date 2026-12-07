"""Build the final-presentation deck. Geometry is in points on a 960 x 540 slide, matching the
reference deck (Georgia titles, Arial body, 54 pt margins, red accent 8C1D18, hairline rules)."""
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Pt

from notes import NOTES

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

# =================================================================== 1 · title
s = base(["Saccade-style sampling", "for a light-weight ViT"],
         NOTES[1],
         bottom=False)
t = s.shapes.title
t.top, t.width, t.height = Pt(156), Pt(420), Pt(100)
for p in t.text_frame.paragraphs:
    p.line_spacing = 1.12
    for r in p.runs:
        r.font.size = Pt(33)
label(s, X0, 129, 420, "Computational Neuroscience · Project 3 · Final report", size=9.5)
rect(s, X0, 268, 42, 2, fill=ACCENT)
tb(s, X0, 286, 420, 22, "Learned fixations, measured cost, and tests up to 4K", size=14.5)
tb(s, X0, 322, 420, 20, "Group 3 · ADBRC2", size=14.5, bold=True)
tb(s, X0, 348, 420, 60, ["Jiayi Yu · Linhan Li · Xiaodong Liu", "Xinyi Liao · Haoyan Yang"], size=14.5, ls=1.35)
pic(s, "cover_sea.png", 502, 150, 404, "4K drone frame of open water with a boat and a swimmer; an inset magnifies the swimmer")
caption(s, 502, 385, 404, "Fig. 1. A 3840 × 2160 frame from SeaDronesSee. The swimmer covers about 0.05 % of the pixels.")

# =================================================================== 2 · motivation
s = base("Small targets vanish when resized",
         NOTES[2])
pic(s, "resize_vs_native.png", X0, 100, 404, "A 768 pixel canvas with one small target; the target after resizing to 224 is blurred, the native crop is sharp")
caption(s, X0, 394, 404, "Fig. 2. The same target after resizing the image to 224² and at native resolution.")
for i, (n, c) in enumerate([("196", "tokens at 224²"), ("2,304", "tokens at 768²"), ("32,400", "tokens at 3840 × 2160")]):
    stat(s, 494 + i * 140, 104, 134, n, c, cap_h=18)
rule(s, 494, 178, 412)
tb(s, 494, 194, 412, 110, ["A ViT pays for every 16 × 16 patch, and attention is quadratic in the token count.",
                          "Resizing to 224² keeps the cost at 196 tokens, but a 49 px target shrinks to about 14 px."],
   size=13.5, ls=1.3, after=8)
label(s, 494, 316, 412, "Where it matters")
tb(s, 494, 334, 412, 22, "Aerial survey · maritime search and rescue · visual inspection", size=13.5)
rule(s, 494, 370, 412)
tb(s, 494, 384, 412, 44, "Keep the backbone. Read native pixels only where the answer is.", size=14.5, color=ACCENT, bold=True, ls=1.25)

# =================================================================== 3 · research gap
s = base("What existing methods leave open",
         NOTES[3])
gap = [("Token pruning and merging", "DynamicViT · ToMe · CAIT", "Remove or merge tokens inside the network.",
        "Tokens come from the resized image: the detail is already lost."),
       ("One-look selection", "FocusViT", "Score the patches once and keep the top K.",
        "A single choice, never revised by what was seen."),
       ("Coarse-to-fine glimpses", "Choi et al. 2022 · AdaptiveNN 2025", "Look coarsely, then fixate and accumulate.",
        "Shown with larger backbones; not tested on a light-weight ViT.")]
for i, (fam, who, does, lim) in enumerate(gap):
    x = X0 + i * 290
    card(s, x, 100, 272, 132)
    label(s, x + 12, 110, 250, fam)
    tb(s, x + 12, 128, 250, 18, who, size=12.5, bold=True)
    rule(s, x + 12, 150, 248, RULE2)
    tb(s, x + 12, 158, 250, 30, does, size=11.5, ls=1.2)
    tb(s, x + 12, 192, 250, 32, lim, size=11.5, color=ACCENT, ls=1.2)
label(s, X0, 258, 330, "Open question")
tb(s, X0, 278, 330, 120, "Can a 5.7 M-parameter ViT learn where to look from the class label alone, and does that pay off in "
                         "measured time when targets are small?", font="Georgia", size=17, bold=True, ls=1.25)
label(s, 430, 258, 476, "Our contributions")
for i, (h, d) in enumerate([("A fixation policy over cells and scales", "196 cells × 4 crop sizes, rewarded only by the class label."),
                            ("A resize glimpse", "The whole crop in 25 tokens, read by the same ViT."),
                            ("Parallel looks, one checkpoint", "All looks in one batched pass; the budget is set at test time.")]):
    y = 278 + i * 58
    tb(s, 430, y + 2, 28, 18, f"0{i + 1}", size=12.5, bold=True, color=ACCENT)
    tb(s, 462, y, 444, 20, h, size=14.5, bold=True)
    tb(s, 462, y + 22, 444, 18, d, size=12.5, color=MUTED)
    rule(s, 430, y + 48, 476, RULE2)

# =================================================================== 4 · architecture
s = base("SaccadeViT: one ViT, called twice",
         NOTES[4])
pic(s, "architecture.png", X0, 90, 852, "Block diagram: coarse look with ViT blocks 1 to 2, aim policy over 196 cells and four scales, "
                                         "native-resolution crop through ViT blocks 1 to 12, GRU accumulation with entropy stop")
caption(s, X0, 426, 852, "Fig. 3. Forward pass of SaccadeViT. The red box on the input is an illustrative fixation (160 px crop).", h=16)
rule(s, X0, 450, CW, RULE2)
for i, (k, v) in enumerate([("5.7 M", "backbone parameters, shared by both calls"), ("25 tokens", "per look at ρ = 0.15, against 196 for the full image"),
                            ("2 ViT calls", "in parallel mode, for any number of looks")]):
    x = X0 + i * 290
    tb(s, x, 462, 272, 36, [[(k + "  ", {"bold": True, "font": "Georgia", "size": 14.5}), (v, {"color": MUTED})]], size=11.5, ls=1.2)

# =================================================================== 5 · modules and training
s = base("Four modules, three training stages",
         NOTES[5])
mods = [("M1", "Coarse look", ["Resize to 224², ViT blocks 1–2", "Context map C, 14 × 14 cells", "First guess gives task signal q"], "What is roughly there"),
        ("M2", "Aim", ["Policy over 196 cells × 4 scales", "Query (g, e, q) against keys from C", "Visited cells are masked"], "Where to look"),
        ("M3", "Look", ["Crop native pixels, resize to 5 × 5", "Offset and position encodings", "All 12 blocks, CLS token z"], "What is there"),
        ("M4", "Accumulate", ["GRU merges z into state e", "Class prediction after each look", "Stop: entropy < τ, or K looks"], "When to stop")]
for i, (code, name, lines, tag) in enumerate(mods):
    x = X0 + i * 218
    card(s, x, 100, 198, 138, accent=i in (1, 3))
    tb(s, x + 12, 109, 174, 12, code, size=8.5, bold=True, color=ACCENT)
    tb(s, x + 12, 122, 174, 20, name, size=14.5, bold=True)
    rule(s, x + 12, 146, 174, RULE2)
    tb(s, x + 12, 153, 180, 52, lines, size=10.5, ls=1.3)
    label(s, x + 12, 217, 174, tag, color=ACCENT, size=8.5)
    if i < 3:
        arrow(s, x + 203, 165)
caption(s, X0, 244, CW, "One ViT-Tiny/16 serves M1 and M3. A red edge marks the modules that decide where and when.", h=16)
rule(s, X0, 276, CW)
label(s, X0, 290, 300, "Training")
stages = [("Stage 0 · baseline", [["Full-image ViT, fine-tuned on each dataset (B0)."]]),
          ("Stage A · read glimpses", [["Teacher fixations: ground-truth box 40 %, random 40 %, whole image 20 %. Random K and ρ; blocks 3–12 tuned."]]),
          ("Stage B · learn where to look", [["REINFORCE with reward r", SUB("t"), " = log p", SUB("t"), "(y) − log p", SUB("t−1"), "(y). No fixation labels."]])]
for i, (h, d) in enumerate(stages):
    x = X0 + i * 290
    tb(s, x, 310, 272, 20, h, size=13.5, bold=True)
    tb(s, x, 332, 266, 64, d, size=11.5, color=MUTED, ls=1.3)
rule(s, X0, 408, CW, RULE2)
label(s, X0, 422, 110, "Parallel mode", color=ACCENT)
tb(s, 170, 419, 736, 20, "All K fixations are taken from the coarse map and run through the ViT as one batch.", size=12.5)
label(s, X0, 448, 110, "Budget", color=ACCENT)
tb(s, 170, 445, 736, 20, "Tokens per look (ρ) and number of looks (K) are chosen at test time, without retraining.", size=12.5)

# =================================================================== 6 · key findings
s = base("Key findings",
         NOTES[6])
finds = [("+17.7 pt", "Where to look", "Learned fixations against saliency on CUB-200, two looks (95 % CI 16.6 to 18.8)."),
         ("+5.1 pt", "Small targets", "Over resizing to 224² on Canvas 512², with one 25-token look and 1.2× the throughput."),
         ("6.2×", "High resolution", "The throughput of a native-resolution ViT on Canvas 768², for 5.7 pt of accuracy."),
         ("1 model", "Flexible budget", "One checkpoint covers 59 % to 81 % on CUB-200 by changing ρ and K at test time.")]
for i, (n, h, d) in enumerate(finds):
    x = X0 + i * 218
    rule(s, x, 108, 198, INK, h=1)
    label(s, x, 120, 198, h, color=MUTED)
    tb(s, x, 140, 198, 50, n, font="Georgia", size=36, bold=True)
    tb(s, x, 196, 194, 84, d, size=12.5, ls=1.3)
card(s, X0, 316, CW, 84, accent=True)
label(s, X0 + 18, 330, 200, "Limit", color=ACCENT)
tb(s, X0 + 18, 349, 816, 44, "At 4K the 14 × 14 fixation grid is too coarse to find the target, and on DOTA resizing to 224² remains the best model.",
   size=14.5, ls=1.25)
caption(s, X0, 420, CW, "CUB-200 and Canvas: mean of three seeds. Confidence intervals from a paired bootstrap over test images. "
                        "Throughput at batch 64 with CUDA graphs.", h=30)

# =================================================================== 7 · benchmarks
s = base("Benchmarks: where is the evidence?",
         NOTES[7])
bench = [("tile_cub.png", "CUB-200-2011", "200 bird species · 448² · 5,794 test images. Boxes and part labels allow an oracle.",
          "Fine detail on a localised object", "Six bird photographs from CUB-200"),
         ("tile_canvas.png", "Canvas 512² and 768²", "One CIFAR-100 target of 32–56 px, eight scrambled distractors, low-frequency noise.",
          "A small target: resizing destroys it", "Synthetic canvas with one boxed target and its native and resized crops"),
         ("tile_cifar.png", "CIFAR-100 at 224²", "The 32 px image is upsampled; the object fills the frame.",
          "Control: nothing local to find", "Six upsampled CIFAR-100 images")]
for i, (f, name, d, tests, alt) in enumerate(bench):
    x = X0 + i * 296
    pic(s, f, x, 100, 260, alt)
    tb(s, x, 284, 260, 20, name, size=14.5, bold=True)
    tb(s, x, 308, 260, 50, d, size=11.5, color=MUTED, ls=1.3)
    rule(s, x, 364, 260, RULE2)
    label(s, x, 374, 260, "Tests", color=ACCENT, size=8.5)
    tb(s, x, 388, 260, 20, tests, size=12.5)
caption(s, X0, 430, CW, "Fig. 4. Test images. In the Canvas tile the red box marks the target; the two crops show it at native "
                        "resolution and after resizing to 224². Canvas scenes are generated on the fly, so every epoch is new data.", h=30)

# =================================================================== 8 · baselines, metrics, setup
s = base("Baselines, metrics and setup",
         NOTES[8])
label(s, X0, 100, 400, "Baselines and ablations")
rule(s, X0, 118, 450, INK)
kv_rows(s, X0, 118, 450, [("B0-224", "Full image resized to 224², 196 tokens"),
                          ("B0-native", "Full image at native resolution"),
                          ("B1 · B2", "Our glimpse, aimed at random or by saliency"),
                          ("B3", "One look, learned top-K patches (after FocusViT)"),
                          ("B4 · ToMe", "Token merging inside the ViT (after CAIT)"),
                          ("Oracle", "Our glimpse, aimed at ground-truth boxes"),
                          ("A1–A6", "Offset code · early stop · coarse only · task signal · glimpse type")],
        key_w=78, pitch=30)
tb(s, X0, 342, 450, 36, "One action space and one Stage-A checkpoint for all, so only the fixations differ.", size=12.5, color=ACCENT, bold=True, ls=1.25)
label(s, 540, 100, 366, "Metrics")
rule(s, 540, 118, 366, INK)
kv_rows(s, 540, 118, 366, [("Accuracy", "Top-1, mean of three seeds"),
                           ("AP", "Image-level average precision (4K tasks)"),
                           ("Hit rate", "The look covers at least half of the target"),
                           ("Time", "p50 latency at batch 1 · images/s at batch 64"),
                           ("Significance", "Paired bootstrap over test images, 95 % CI")], key_w=78, pitch=27)
label(s, 540, 276, 366, "Setup")
rule(s, 540, 294, 366, INK)
kv_rows(s, 540, 294, 366, [("Backbone", "ViT-Tiny/16, 5.7 M parameters, ImageNet weights"),
                           ("Budget", "25 to 196 tokens per look (ρ), up to 3 looks (K)"),
                           ("GPUs", "RTX 5090 D · 4090 · 3090 · 6000 Ada"),
                           ("Runtime", "bf16; eager and CUDA graphs for every model")], key_w=78, pitch=27)

# =================================================================== 9 · result 1
s = base("Learned fixations come close to the oracle",
         NOTES[9])
pic(s, "h1_where.png", X0, 98, 560, "Bar charts: CUB accuracy after 1, 2 and 3 looks for random, saliency, learned and oracle fixations; Canvas accuracy after 3 looks")
caption(s, X0, 412, 560, "Fig. 5. Same weights and glimpse, different fixations (25 tokens per look). Canvas random and saliency bars use Stage-A weights.")
stat(s, 646, 104, 260, "+17.7 pt", "learned against saliency on CUB-200, two looks (CI 16.6 to 18.8)", cap_h=34)
stat(s, 646, 196, 260, "−2.4 pt", "from the ground-truth oracle after three looks (66.4 against 68.8)", cap_h=34)
rule(s, 646, 290, 260)
tb(s, 646, 304, 260, 40, "Canvas 512²: 48.0 % learned, 15.2 % saliency, 6.4 % random.", size=12.5, ls=1.3)
tb(s, 646, 356, 260, 44, "The class label alone teaches the model where to look.", size=14.5, bold=True, color=ACCENT, ls=1.25)

# =================================================================== 10 · result 2
s = base("Small targets: more accurate, and faster",
         NOTES[10])
pic(s, "pareto_canvas.png", X0, 98, 630, "Accuracy against throughput on Canvas 512 and 768 for our operating points, B0-224, native B0 and B4")
caption(s, X0, 420, 630, "Fig. 6. Accuracy against batch-64 throughput on Canvas. Labels give looks × tokens per look. Mean of three seeds.")
stat(s, 706, 104, 200, "+5.1 pt", "over B0-224 at 1.2× its throughput (512², one look of 25 tokens)", cap_h=50)
stat(s, 706, 212, 200, "6.2×", "the throughput of native-resolution B0 at 768², for −5.7 pt", cap_h=50)
rule(s, 706, 318, 200)
tb(s, 706, 332, 200, 60, "Token merging (B4) reaches 33.7 %: no better than plain resizing.", size=12.5, ls=1.3)

# =================================================================== 11 · result 3
s = base("One checkpoint, budget chosen at test time",
         NOTES[11])
pic(s, "pareto_cub.png", X0, 92, 520, "Accuracy against throughput on CUB-200 for sequential and parallel operating points and the baselines")
pic(s, "strata.png", 606, 92, 300, "Accuracy difference to B0-224 for all birds and for the smallest, middle and largest third by object area")
caption(s, X0, 396, 852, "Fig. 7. Left: CUB-200 operating points from one checkpoint. Right: gain of 2 × 100 tokens (parallel) over B0-224 by bird size, with 95 % CI.", h=16)
rule(s, X0, 422, CW, RULE2)
for i, (k, v) in enumerate([("79.1 % vs 76.3 %", "two parallel looks of 100 tokens against B0-224"),
                            ("+7.9 pt · −2.3 pt", "smallest and largest third of the birds"),
                            ("76.3 % vs 86.2 %", "CIFAR-100 control: without local detail, no benefit")]):
    x = X0 + i * 290
    tb(s, x, 432, 272, 26, k, font="Georgia", size=18, bold=True)
    tb(s, x, 460, 272, 36, v, size=11.5, color=MUTED, ls=1.25)

# =================================================================== 12 · ablation
s = base("Ablation: which parts matter",
         NOTES[12])
pic(s, "ablation.png", X0, 100, 500, "Horizontal bars of CUB accuracy for the full model and ablations A1, A5, A2, parallel, resize glimpse, A6 and A4")
caption(s, X0, 406, 500, "Fig. 8. CUB-200 top-1 after three looks of 25 tokens. Mean of three seeds; whiskers show the standard deviation.")
abl = [("Essential", "The resize glimpse", "40.1 % against 25.0 % for a learned top-K glimpse."),
       ("Essential", "The fine looks", "The coarse pass alone reaches 8.2 %."),
       ("No effect", "Offset code and task signal q", "−0.9 pt and 0.0 pt. The task-conditioning claim is dropped."),
       ("Free", "Early stop and parallel looks", "Same accuracy; 5–25 % fewer looks; 1.30 ms instead of 2.22 ms.")]
for i, (tag, h, d) in enumerate(abl):
    y = 104 + i * 74
    label(s, 590, y, 316, tag, color=ACCENT if tag == "Essential" else MUTED, size=8.5)
    tb(s, 590, y + 15, 316, 20, h, size=14.5, bold=True)
    tb(s, 590, y + 37, 316, 30, d, size=11.5, color=MUTED, ls=1.25)
    if i < 3:
        rule(s, 590, y + 64, 316, RULE2)

# =================================================================== 13 · latency
s = base("Fewer FLOPs are not fewer milliseconds",
         NOTES[13])
pic(s, "latency.png", X0, 96, 852, "Four bar charts: GFLOPs, eager batch-1 latency, CUDA-graph batch-1 latency and batch-64 throughput for B0-224, B4 and ours")
caption(s, X0, 332, 852, "Fig. 9. Cost on CUB-200 at 448² input, 25 tokens per look, up to three looks. Hatched bars: parallel looks.", h=16)
rule(s, X0, 358, CW, RULE2)
for i, (n, d) in enumerate([("−45 %", "GFLOPs against B0-224."),
                            ("1.8× to 5.7×", "slower at batch 1. A tiny ViT is bound by per-call overhead, and we make several calls."),
                            ("2.2 → 1.3 ms", "with parallel looks: one batched pass instead of three.")]):
    stat(s, X0 + i * 290, 370, 266, n, d, size=24, cap_h=46)
tb(s, X0, 472, CW, 22, "Claim: throughput against native-resolution processing. Not claimed: a speed-up at batch 1.", size=13.5, bold=True, color=ACCENT)

# =================================================================== 14 · 4K benchmarks
s = base("Three benchmarks at 3840 × 2160",
         NOTES[14])
uhd = [("tile_canvas4k.png", "Canvas-4K", "512 test scenes with the same 32–56 px targets. Zero-shot from the 768² checkpoints.",
        "100-way classification · top-1", "4K synthetic canvas with a magnified inset of the target"),
       ("tile_sea.png", "SeaDronesSee OD-v2", "1,030 UHD validation frames from 30 videos, 893 with swimmers. Median swimmer: 70 px.",
        "Is a swimmer present? · AP", "Drone frame of open water with two swimmers magnified in an inset"),
       ("tile_dota.png", "DOTA-v1.5, 4K tier", "109 validation scenes, 19 of them with small vehicles. 64 training scenes.",
        "Is a small vehicle present? · AP", "Aerial image of an industrial site with small vehicles boxed in yellow")]
for i, (f, name, d, task, alt) in enumerate(uhd):
    x = X0 + i * 291
    pic(s, f, x, 100, 270, alt)
    tb(s, x, 264, 270, 20, name, size=14.5, bold=True)
    tb(s, x, 288, 270, 50, d, size=11.5, color=MUTED, ls=1.3)
    rule(s, x, 344, 270, RULE2)
    label(s, x, 354, 270, "Task", color=ACCENT, size=8.5)
    tb(s, x, 368, 270, 20, task, size=12.5)
caption(s, X0, 410, CW, "Fig. 10. One test image per benchmark with the target region magnified. Yellow boxes in the DOTA scene mark small vehicles.", h=16)
rule(s, X0, 440, CW, RULE2)
tb(s, X0, 452, CW, 40, "A single target covers less than 0.05 % of the frame. The real datasets were run with one seed, so their results are indicative.",
   size=12.5, ls=1.3)

# =================================================================== 15 · 4K finding
s = base("At 4K, finding the target is the bottleneck",
         NOTES[15])
pic(s, "grid_geometry.png", X0, 92, 380, "4K sea frame with the 14 by 14 grid; zooms show the nearest-cell crop missing the swimmer on the 14 grid and covering 63 percent on the 28 grid")
caption(s, X0, 412, 380, "Fig. 11. Nearest-cell crop (yellow, 128 px) and target (red) on a SeaDronesSee frame. Geometry only, no model output.")
pic(s, "uhd_hits.png", 486, 90, 420, "Bar chart of first-look hit rate on Canvas-4K and SeaDronesSee for learned and oracle fixations on 14 and 28 grids")
caption(s, 486, 394, 420, "Fig. 12. Share of first looks that cover at least half of the target.", h=16)
rule(s, 486, 416, 420, RULE2)
tb(s, 486, 426, 420, 40, [[("Canvas-4K top-1  ", {"bold": True}), "2.9 % → 10.9 % with the tiled grid; 60.9 % at the exact centre."],
                          [("SeaDronesSee AP  ", {"bold": True}), "99.69 → 99.82; B0-224 reaches 99.95."]], size=11.5, ls=1.35)
tb(s, 486, 472, 420, 20, "Recognition works. Localisation is the bottleneck.", size=13.5, bold=True, color=ACCENT)

# =================================================================== 16 · DOTA
s = base("DOTA: resizing still wins",
         NOTES[16])
pic(s, "dota.png", X0, 98, 500, "Scatter of image-level AP against batch-1 latency on DOTA for B0, ToMe, saliency and our configurations")
caption(s, X0, 416, 500, "Fig. 13. Small-vehicle presence on DOTA-v1.5 at 4K. One seed, 19 positive scenes of 109.")
stat(s, 590, 104, 316, "92.0 AP", "B0-224 at 4.4 ms: the best accuracy and the lowest latency.", size=26, cap_h=20)
stat(s, 590, 182, 316, "90.9 AP", "Ours, tiled grid, three looks, 16.1 ms. Gap −1.2 pt, CI [−10.4, +7.7].", size=26, cap_h=34)
stat(s, 590, 274, 316, "91.8 AP", "B0-224 after masking all 19,062 vehicle boxes.", size=26, cap_h=20)
rule(s, 590, 352, 316)
tb(s, 590, 366, 316, 66, "Scene context predicts the label. The task does not need the target pixels, so it cannot reward looking at them.",
   size=13.5, bold=True, color=ACCENT, ls=1.3)

# =================================================================== 17 · conclusion
s = base("Conclusion",
         NOTES[17])
concl = [("A light-weight ViT learns where to look from the class label alone.", "+17.7 pt over saliency; 2.4 pt below the oracle."),
         ("With small targets, a few native-resolution looks beat resizing.", "+5.1 pt at 1.2× throughput; 6.2× the throughput of the native-resolution ViT."),
         ("One checkpoint serves many budgets; parallel looks cost no accuracy.", "ρ and K are set at test time; 2.22 ms → 1.30 ms."),
         ("Not shown: batch-1 speed-up, task-signal benefit, a win on real 4K tasks.", "At 4K the 14 × 14 grid cannot find the target; DOTA is solved by context.")]
for i, (h, d) in enumerate(concl):
    y = 104 + i * 72
    tb(s, X0, y + 3, 40, 20, f"0{i + 1}", size=12.5, bold=True, color=ACCENT)
    tb(s, 100, y, 806, 26, h, size=19, color=ACCENT if i == 3 else INK)
    tb(s, 100, y + 30, 806, 20, d, size=12.5, color=MUTED)
    rule(s, X0, y + 60, CW, RULE2)
label(s, X0, 406, 100, "Next")
tb(s, 100, 402, 806, 44, "Finer or hierarchical fixation proposals for 4K · benchmarks in which the target pixels decide the label.", size=14.5, ls=1.3)
tb(s, X0, 468, CW, 24, "Thank you. Questions are welcome.", font="Georgia", size=17, bold=True)

# =================================================================== appendix
DASH = "–"


def pm(m, sd=None):
    return f"{m:.2f}" if sd is None else f"{m:.2f} ± {sd:.2f}"


s = base("Appendix A1 · CUB-200: all runs", "Backup. Every CUB-200 run: baselines, our two variants, the fixation controls on our weights, and the ablations.")
rows = [["Model", "Description", "Coarse / full", "1 look", "2 looks", "3 looks"],
        ["B0-448", "Full image, native resolution", pm(84.08, .22), DASH, DASH, DASH],
        ["B0-224", "Full image resized to 224²", pm(76.30, .24), DASH, DASH, DASH],
        ["B4", "Token merging", pm(70.96, .18), DASH, DASH, DASH],
        ["B3", "One look, learned top-K (about 30 % of patches)", pm(6.90, .63), pm(55.33, 1.08), DASH, DASH],
        ["B5 (ours)", "Learned fixations, sequential", pm(8.23, .15), pm(58.58, .86), pm(64.22, .37), pm(66.44, .29)],
        ["B5-par (ours)", "Learned fixations, parallel", pm(8.26, .16), pm(59.26, .96), pm(64.73, .13), pm(66.43, .21)],
        ["B1", "Random fixations, B5 weights", pm(8.23, .15), pm(22.91, .42), pm(32.88, .65), pm(39.52, .45)],
        ["B2", "Saliency fixations, B5 weights", pm(8.23, .15), pm(38.72, .21), pm(46.53, .64), pm(50.86, .15)],
        ["Oracle", "Ground-truth boxes and parts, B5 weights", pm(8.23, .15), pm(60.48, .70), pm(65.87, .23), pm(68.83, .27)],
        ["A1", "No offset position code", pm(8.16, .07), pm(57.73, .94), pm(63.47, .59), pm(65.52, .21)],
        ["A4", "Coarse pass only (K = 0)", pm(8.23, .15), DASH, DASH, DASH],
        ["A5", "No task signal q", pm(8.22, .15), pm(59.00, 1.45), pm(64.58, .55), pm(66.43, .28)],
        ["A6", "Learned top-K glimpse, Stage A, random looks", pm(6.90, .63), pm(13.74, 1.16), pm(19.89, 1.07), pm(25.01, 1.03)],
        ["B1 (Stage A)", "Resize glimpse, Stage A, random looks", pm(8.23, .15), pm(23.13, .06), pm(32.92, .15), pm(40.14, .10)]]
table(s, X0, 96, [108, 322, 108, 104, 104, 106], rows, aligns=["l", "l", "r", "r", "r", "r"], strong={4, 5}, group_starts={6, 9})
caption(s, X0, 406, CW, "Top-1 accuracy (%), mean ± standard deviation over three seeds, 25 tokens per look. A2 (entropy stop, τ = 0.2) uses the B5 "
                        "weights: 66.40 % with fewer looks.", h=30)

s = base("Appendix A2 · Canvas and CIFAR-100", "Backup. Accuracy on the two Canvas resolutions and on the CIFAR-100 control.")
rows = [["Benchmark", "Model", "Coarse / full", "1 look", "2 looks", "3 looks"],
        ["Canvas 512²", "B0-224", pm(34.56, .35), DASH, DASH, DASH],
        ["", "B0-native", pm(59.67, .58), DASH, DASH, DASH],
        ["", "B4, token merging", pm(33.66, .13), DASH, DASH, DASH],
        ["", "B1 random (Stage A)", pm(2.72, .05), pm(4.23, .10), pm(5.31, .17), pm(6.41, .22)],
        ["", "B2 saliency (Stage A)", pm(2.72, .05), pm(7.87, .09), pm(11.34, .17), pm(15.25, .13)],
        ["", "B5 (ours)", pm(2.65, .13), pm(39.62, .43), pm(45.58, .51), pm(47.99, .30)],
        ["", "B5-par (ours)", pm(2.72, .11), pm(39.27, .38), pm(45.58, .34), pm(47.98, .25)],
        ["Canvas 768²", "B0-224", pm(24.91, .06), DASH, DASH, DASH],
        ["", "B0-native", pm(57.44, .14), DASH, DASH, DASH],
        ["", "B5 (ours)", pm(2.34, .03), pm(31.61, .85), pm(37.35, .78), pm(39.96, .73)],
        ["CIFAR-100, 224²", "B0-224", pm(86.15), DASH, DASH, DASH],
        ["", "B5 (ours)", pm(36.68), pm(71.76), pm(74.82), pm(76.30)]]
table(s, X0, 96, [150, 280, 108, 104, 104, 106], rows, aligns=["l", "l", "r", "r", "r", "r"], strong={5, 6, 9, 11}, group_starts={7, 10}, row_h=22)
caption(s, X0, 394, CW, "Top-1 accuracy (%), 25 tokens per look. Canvas: mean ± standard deviation over three seeds. CIFAR-100: one seed.", h=16)

CUB = dict(seq={"1.0K3": (80.70, 5463), "1.0K2": (80.03, 7510), "0.5K3": (79.67, 7259), "0.5K2": (78.76, 10145), "1.0K1": (77.25, 13007),
                "0.5K1": (75.57, 16789), "0.25K3": (74.87, 9831), "0.25K2": (73.90, 13371), "0.25K1": (70.30, 20903),
                "0.15K3": (66.44, 13272), "0.15K2": (64.22, 17476), "0.15K1": (58.58, 25685)},
           par={"1.0K3": (80.82, 5490), "1.0K2": (80.22, 8233), "0.5K3": (79.96, 10155), "0.5K2": (79.09, 13682), "1.0K1": (77.68, 12951),
                "0.5K1": (76.12, 16666), "0.25K3": (74.82, 14042), "0.25K2": (74.05, 16038), "0.25K1": (70.57, 20728),
                "0.15K3": (66.43, 16717), "0.15K2": (64.76, 19315), "0.15K1": (59.30, 25422)})
C512 = dict(seq={"1.0K3": (59.59, 5585), "0.5K3": (58.93, 7229), "1.0K2": (56.51, 7493), "0.5K2": (55.98, 9726), "0.25K3": (55.23, 9416),
                 "0.25K2": (52.42, 12256), "1.0K1": (49.32, 12099), "0.5K1": (48.81, 14864), "0.15K3": (47.99, 12470),
                 "0.25K1": (45.72, 17642), "0.15K2": (45.58, 16562), "0.15K1": (39.62, 20748)},
            par={"1.0K3": (59.37, 5487), "0.5K3": (59.18, 9850), "1.0K2": (56.23, 8117), "0.5K2": (56.17, 12617), "0.25K3": (55.33, 12864),
                 "0.25K2": (52.50, 14312), "1.0K1": (48.70, 12053), "0.5K1": (48.31, 14791), "0.15K3": (47.98, 14950),
                 "0.15K2": (45.58, 16649), "0.25K1": (45.35, 17526), "0.15K1": (39.27, 20598)})
C768 = {"1.0K3": (52.50, 4153), "0.5K3": (51.77, 6103), "1.0K2": (48.83, 5467), "0.5K2": (48.10, 7581), "0.25K3": (47.70, 7497),
        "0.25K2": (44.28, 8964), "1.0K1": (41.07, 7976), "0.5K1": (40.42, 10019), "0.15K3": (39.96, 8668),
        "0.15K2": (37.35, 10026), "0.25K1": (37.34, 11164), "0.15K1": (31.61, 11671)}
TOK = {"0.15": 25, "0.25": 49, "0.5": 100, "1.0": 196}
cell = lambda v: f"{v[0]:.2f} · {v[1] / 1000:.1f}k"
s = base("Appendix A3 · Operating points", "Backup. Every measured operating point: accuracy and batch-64 throughput for each number of looks and tokens per look.")
rows = [["Looks × tokens", "CUB seq.", "CUB par.", "Canvas 512² seq.", "Canvas 512² par.", "Canvas 768² seq."]]
for rho in ("0.15", "0.25", "0.5", "1.0"):
    for k in (1, 2, 3):
        key = f"{rho}K{k}"
        rows.append([f"{k} × {TOK[rho]}", cell(CUB["seq"][key]), cell(CUB["par"][key]), cell(C512["seq"][key]), cell(C512["par"][key]), cell(C768[key])])
rows += [["B0-224", cell((76.30, 19394)), "", cell((34.56, 17166)), "", cell((24.91, 9863))],
         ["B0-native", cell((84.08, 5762)), "", cell((59.67, 3980)), "", cell((57.44, 979))],
         ["B4, token merging", cell((70.96, 23772)), "", cell((33.66, 19421)), "", DASH]]
table(s, X0, 92, [152, 140, 140, 140, 140, 140], rows, size=9.5, row_h=19, group_starts={3, 6, 9, 12})
caption(s, X0, 406, CW, "Each cell: top-1 accuracy (%) · throughput at batch 64 (thousand images/s, CUDA graphs). CUB-200 and Canvas 512² on an "
                        "RTX 5090 D, Canvas 768² on an RTX 4090. Mean of three seeds.", h=30)

s = base("Appendix A4 · First look at 4K", "Backup. First-look results on Canvas-4K and SeaDronesSee for each way of placing the fixation.")
rows = [["Benchmark", "Model", "First look placed by", "Accuracy %", "AP %", "Hit %"],
        ["Canvas-4K", "B0-224", "full image", "1.37", DASH, DASH],
        ["", "Ours, 14 × 14 grid", "learned policy", "2.93", DASH, "2.80"],
        ["", "", "target's cell (oracle)", "8.72", DASH, "9.38"],
        ["", "Ours, tiled 28 × 28 grid", "learned policy", "10.94", DASH, "12.76"],
        ["", "", "target's cell (oracle)", "29.17", DASH, "33.20"],
        ["", "Ours", "exact target centre (oracle)", "60.87", DASH, "100.00"],
        ["SeaDronesSee", "B0-224", "full image", "96.21", "99.95", DASH],
        ["", "B0-448", "full image", "91.26", "99.95", DASH],
        ["", "Ours, 14 × 14 grid", "learned policy", "93.69", "99.69", "6.05"],
        ["", "", "target's cell (oracle)", "96.08", DASH, "29.68"],
        ["", "Ours, tiled 28 × 28 grid", "learned policy", "96.70", "99.82", "20.83"],
        ["", "", "target's cell (oracle)", "98.21", DASH, "84.66"],
        ["", "Ours", "exact target centre (oracle)", "99.33", DASH, "90.59"]]
table(s, X0, 96, [130, 210, 230, 96, 90, 96], rows, aligns=["l", "l", "l", "r", "r", "r"], strong={3, 10}, group_starts={6}, row_h=21)
caption(s, X0, 400, CW, "Canvas-4K: 512 test scenes, mean of three seeds, 64 px look. SeaDronesSee: 1,030 validation frames, one seed, 128 px look; "
                        "oracle rows use the 893 positive frames and report recall as accuracy. A hit covers at least half of the target.", h=30)

s = base("Appendix A5 · DOTA and significance tests", "Backup. All DOTA configurations with their latency, and the paired bootstrap tests behind the main claims.")
label(s, X0, 96, 380, "DOTA-v1.5 at 4K · small-vehicle presence")
rows = [["Model", "AP %", "p50 ms"],
        ["B0-224", "92.03", "4.38"], ["B0-448", "86.37", "5.85"], ["ToMe-224", "89.76", "10.62"], ["ToMe-448", "87.63", "10.54"],
        ["Saliency, 2 looks", "89.91", "10.47"], ["Tiled saliency, 3 looks", "89.38", "15.73"],
        ["Ours, 1 look", "72.27", "5.96"], ["Ours, 3 looks", "88.53", "15.16"],
        ["Ours tiled, 1 look", "83.10", "6.58"], ["Ours tiled, 3 looks", "90.87", "16.09"]]
table(s, X0, 114, [200, 80, 80], rows, strong={0, 9}, group_starts={4, 6}, row_h=21)
caption(s, X0, 354, 360, "109 validation scenes, 19 positive, one seed. Batch-1 latency on an RTX 6000 Ada, FP32, shared GPU.")
label(s, 450, 96, 456, "Paired bootstrap on CUB-200 · three seeds pooled")
rows = [["Comparison (B against A)", "Accuracy %", "Δ pt [95 % CI]"],
        ["Saliency vs random, 2 looks", "32.88 → 46.53", "+13.65 [+12.51, +14.77]"],
        ["Learned vs saliency, 2 looks", "46.53 → 64.22", "+17.68 [+16.59, +18.83]"],
        ["Task signal q on vs off", "64.58 → 64.22", "−0.37 [−0.88, +0.15]"],
        ["Stop at τ = 0.2 vs 3 looks", "66.44 → 66.40", "−0.04 [−0.09, +0.01]"],
        ["B5-par 2 × 100 vs B0-224", "76.30 → 79.09", "+2.78 [+2.16, +3.42]"]]
table(s, 450, 114, [178, 110, 168], rows, strong={1, 4}, row_h=21)
caption(s, 450, 250, 456, "The last comparison by bird size: smallest third +7.94 pt, largest third −2.30 pt.")

s = base("References", "Backup. The papers the method and the baselines build on.")
refs = ["Dosovitskiy, A. et al. An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale. ICLR 2021.",
        "Choi, S. et al. Saccade-based Visual Sampling with Where and What Pathways. NeurIPS 2022.",
        "AdaptiveNN. Adaptive Coarse-to-Fine Inference with Self-Rewarding Training. Nature Machine Intelligence, 2025.",
        "Sochirca, D., Chew, J. Y. and Zhang, X. FocusViT: Dynamic Patch Focus for Transformer-based Gaze Estimation. Advanced Robotics 40(10), 2026.",
        "Wang, A. et al. CAIT: Triple-Win Compression Toward High Accuracy, Fast Inference, and Favorable Transferability for ViTs. IEEE TPAMI 48(2), 2026.",
        "Rao, Y. et al. DynamicViT: Efficient Vision Transformers with Dynamic Token Sparsification. NeurIPS 2021.",
        "Bolya, D. et al. Token Merging: Your ViT but Faster. ICLR 2023.",
        "Wah, C. et al. The Caltech-UCSD Birds-200-2011 Dataset. Caltech Technical Report CNS-TR-2011-001, 2011.",
        "Krizhevsky, A. Learning Multiple Layers of Features from Tiny Images. Technical Report, University of Toronto, 2009.",
        "Varga, L. A. et al. SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water. WACV 2022.",
        "Xia, G.-S. et al. DOTA: A Large-scale Dataset for Object Detection in Aerial Images. CVPR 2018."]
for i, r in enumerate(refs):
    y = 100 + i * 35
    tb(s, X0, y, 30, 16, f"{i + 1:02d}", size=10.5, bold=True, color=ACCENT)
    tb(s, 88, y, 818, 30, r, size=11.5, ls=1.2)

prs.save(OUT)
print("saved", OUT.name, len(prs.slides._sldIdLst), "slides")
