"""Architecture figure, drawn in the style of the CAIT overview figures (tinted dashed panels,
hatched weight blocks, token squares, a boxed legend). Units are slide points (852 x 330)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

from style import ASSETS, fig_pt, save

SERIF = "Times New Roman"
K = "#1A1A1A"
PANEL = {"M1": "#F7E6DA", "M2": "#E5EFDC", "M3": "#DEE8F4", "M4": "#EAE3F2"}
BLUE_F, BLUE_H, BLUE_E = "#E3EBF7", "#8FAADC", "#2F5597"
ORAN_F, ORAN_H, ORAN_E = "#FCEBDD", "#F0A875", "#B5540F"
TOK = ["#FF9E9E", "#FFC84A", "#F4EE5A", "#9BD468", "#4FC3EE"]
RED = "#C0281E"

W, H = 852, 330
fig = fig_pt(W, H)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def T(x, y, s, size=9, ha="center", va="center", **kw):
    kw.setdefault("color", K); kw.setdefault("family", SERIF)
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, **kw)


def panel(x, w, name, title, y=58, h=236):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=9", fc=PANEL[name], ec="#B5B5B5", lw=0.9,
                                ls=(0, (4, 2.5)), zorder=0))
    T(x + w / 2, y + h - 13, title, size=11.5, weight="bold")


def hbox(x, y, w, h, text, kind="blue", size=9, rot=0, r=3):
    f, hc, e = (BLUE_F, BLUE_H, BLUE_E) if kind == "blue" else (ORAN_F, ORAN_H, ORAN_E)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=f, ec=hc, lw=0, hatch="////", zorder=2))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="none", ec=e, lw=1.0, zorder=3))
    t = T(x + w / 2, y + h / 2, text, size=size, rotation=rot, zorder=4, linespacing=1.05)
    t.set_bbox(dict(fc=f, ec="none", pad=0.6, alpha=0.9))


def sbox(x, y, w, h, text, size=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=3", fc="white", ec=K, lw=0.8, zorder=2))
    T(x + w / 2, y + h / 2 - 0.5, text, size=size, zorder=3)


def arrow(pts, dashed=False, color=K, lw=1.0, head=True, z=5):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=(0, (3.5, 2.5)) if dashed else "-", solid_capstyle="butt", zorder=z)
    a, b = pts[-2], pts[-1]
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>" if head else "-", mutation_scale=7.5, color=color, lw=lw,
                                 ls=(0, (3.5, 2.5)) if dashed else "-", shrinkA=0, shrinkB=0, zorder=z))


def dot(x, y):
    ax.add_patch(Circle((x, y), 1.7, fc=K, ec=K, zorder=6))


def op(x, y, sym, r=7):
    ax.add_patch(Circle((x, y), r, fc="white", ec=K, lw=0.9, zorder=6))
    d = r * 0.62
    if sym == "x":
        ax.plot([x - d, x + d], [y - d, y + d], color=K, lw=0.9, zorder=7); ax.plot([x - d, x + d], [y + d, y - d], color=K, lw=0.9, zorder=7)
    else:
        ax.plot([x - d * 1.1, x + d * 1.1], [y, y], color=K, lw=0.9, zorder=7); ax.plot([x, x], [y - d * 1.1, y + d * 1.1], color=K, lw=0.9, zorder=7)


def picture(arr, x, y, w, h, interp="lanczos", ec=K, lw=0.8):
    ax.imshow(arr, extent=(x, x + w, y, y + h), interpolation=interp, zorder=2, aspect="auto")
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=ec, lw=lw, zorder=3))


def gridlines(x, y, s, n, color="white", lw=0.3, alpha=0.9):
    for k in range(1, n):
        ax.plot([x + k * s / n] * 2, [y, y + s], color=color, lw=lw, alpha=alpha, zorder=3)
        ax.plot([x, x + s], [y + k * s / n] * 2, color=color, lw=lw, alpha=alpha, zorder=3)


# ------------------------------------------------------------------ real pixels
img = np.asarray(Image.open(ASSETS / "web" / "cub_700.jpg").convert("RGB").resize((448, 448), Image.BILINEAR))
box = (96, 192, 256, 352)                                   # cell (row 8, col 5) of the 14x14 grid, 160 px side
coarse = np.asarray(Image.fromarray(img).resize((224, 224), Image.BILINEAR))
mosaic = np.asarray(Image.fromarray(img).resize((14, 14), Image.BOX))
crop = np.asarray(Image.fromarray(img[box[1]:box[3], box[0]:box[2]]).resize((80, 80), Image.BILINEAR))

# ------------------------------------------------------------------ input
T(52, 242, "Input", size=11.5, weight="bold")
picture(img, 6, 150, 80, 80)
s = 80 / 448
ax.add_patch(Rectangle((6 + box[0] * s, 150 + (448 - box[3]) * s), (box[2] - box[0]) * s, (box[3] - box[1]) * s, fill=False, ec=RED, lw=1.3, zorder=4))
T(46, 139, "native resolution", size=9)
T(46, 127, r"$448^2,\ 512^2,\ 768^2,\ 4\mathrm{K}$", size=9)

# ------------------------------------------------------------------ panels
panel(100, 200, "M1", "M1 · Coarse look")
panel(312, 150, "M2", "M2 · Aim")
panel(474, 242, "M3", "M3 · Look")
panel(728, 121, "M4", "M4 · Accumulate")

# ---- M1
picture(coarse, 108, 168, 44, 44, interp="nearest")
T(130, 159, r"resize to $224^2$", size=8.5)
arrow([(86, 190), (108, 190)])
hbox(164, 164, 56, 52, "ViT\nblocks 1–2", "blue")
arrow([(152, 190), (164, 190)])
picture(mosaic, 232, 168, 44, 44, interp="nearest"); gridlines(232, 168, 44, 14)
T(254, 221, r"context map $C$", size=9)
T(254, 159, r"$14\times14\times192$", size=8.5)
arrow([(220, 190), (232, 190)])
sbox(243, 114, 22, 19, r"$g$"); arrow([(254, 152), (254, 133)])
T(259, 142, "LN(mean)", size=8, ha="left")
sbox(190, 114, 28, 19, r"$p_0$"); arrow([(243, 123.5), (218, 123.5)]); T(230.5, 130, r"$W_c$", size=8)
sbox(190, 80, 28, 19, r"$q$"); arrow([(204, 114), (204, 99)]); T(186, 106.5, r"$W_q$, stop-grad", size=8, ha="right")
sbox(243, 80, 22, 19, r"$e_0$"); arrow([(254, 114), (254, 99)]); T(259, 106.5, "tanh", size=8, ha="left")
T(152, 123.5, "coarse guess", size=8, ha="right", style="italic")

# ---- M1 -> M2
arrow([(276, 190), (320, 190)])
T(306, 197, r"$C$", size=9)
arrow([(265, 89.5), (290, 89.5), (290, 111), (320, 111)])
T(283, 80, r"$g,\,q,\,e$", size=9)

# ---- M2
hbox(320, 175, 58, 30, "Key\nLinear($C$)", "orange", size=8.5)
hbox(320, 96, 58, 30, "Query\nMLP($g, e, q$)", "orange", size=8.5)
op(392, 190, "x")
arrow([(378, 190), (385, 190)])
arrow([(378, 111), (404, 111)])
arrow([(392, 111), (392, 183)]); dot(392, 111)
gx, gy, gs = 408, 168, 44
ax.add_patch(Rectangle((gx, gy), gs, gs, fc="white", ec=K, lw=0.8, zorder=2)); gridlines(gx, gy, gs, 14, color="#9A9A9A", lw=0.3)
c = gs / 14
ax.add_patch(Rectangle((gx + 5 * c, gy + gs - 9 * c), c, c, fc=RED, ec=RED, lw=0.4, zorder=4))
arrow([(399, 190), (408, 190)])
T(430, 221, "1 of 196 cells", size=9)
T(430, 156, "visited cells\nare masked", size=8, style="italic", linespacing=1.0)
hbox(404, 96, 50, 30, "Scale\nhead", "orange", size=8.5)
T(429, 87, "80 / 112 / 160 / 224 px", size=8)
arrow([(454, 111), (466, 111), (466, 190)], head=False); dot(466, 190)
arrow([(452, 190), (482, 190)])
T(468, 198, r"$a_t$", size=9.5)

# ---- M3
picture(crop, 482, 165, 50, 50, interp="nearest", ec=RED, lw=1.2); gridlines(482, 165, 50, 5, color="white", lw=0.5)
T(507, 156, r"$g\times g$ patches", size=8.5)
T(507, 145, r"$\rho{=}0.15$: $5\times5$", size=8.5)
arrow([(14, 230), (14, 312), (507, 312), (507, 216)], color=RED, lw=1.1)
T(276, 319, "roi_align on the native-resolution pixels", size=9, color=RED, style="italic")
hbox(544, 174, 54, 32, "Translator\n($dx, dy$)", "orange", size=8.5)
arrow([(532, 190), (544, 190)])
tx, ty, ts = 610, 157, 11
ax.add_patch(Rectangle((tx, ty + 5 * ts), ts, ts, fc="white", ec=K, lw=0.7, zorder=3))
for k, col in enumerate(TOK):
    ax.add_patch(Rectangle((tx, ty + (4 - k) * ts), ts, ts, fc=col, ec=K, lw=0.7, zorder=3))
T(tx + ts / 2, 231, "tokens", size=8.5)
arrow([(598, 190), (609, 190)])
op(636, 190, "+")
arrow([(622, 190), (629, 190)])
hbox(588, 92, 96, 46, "pos. emb. $14^2{\\to}g^2$\n+ MLP($dx, dy$)\n+ MLP($x, y$, side)", "orange", size=8.5)
arrow([(636, 138), (636, 183)])
hbox(654, 150, 48, 80, "ViT\nblocks 1–12", "blue", rot=90)
arrow([(643, 190), (654, 190)])
arrow([(702, 190), (738, 190)])
T(720, 198, r"$z_t$", size=9.5)

# ---- M4
hbox(738, 174, 40, 32, "GRU", "orange")
T(789, 222, r"$e_t=\mathrm{GRU}(e_{t-1},\,z_t)$", size=8.5, ha="center")
hbox(792, 174, 50, 32, "LN +\nLinear", "orange", size=8.5)
arrow([(778, 190), (792, 190)])
arrow([(817, 174), (817, 158)])
bx, by = 797, 122
ax.add_patch(Rectangle((bx, by), 40, 34, fc="white", ec=K, lw=0.8, zorder=2))
for k, v in enumerate([0.18, 0.30, 0.86, 0.22, 0.12]):
    ax.add_patch(Rectangle((bx + 4 + k * 6.8, by + 3), 5, v * 27, fc=RED if k == 2 else "#9AA7B8", ec="none", zorder=3))
T(790, 139, r"$p_t$", size=9.5, ha="right")
T(801, 105, "stop when", size=8.5)
T(801, 93, r"$H(p_t)/\log|Y| < \tau$", size=8.5)
T(801, 81, r"or $t = K$", size=8.5)

# ---- recurrent state back to the policy
arrow([(750, 174), (750, 44), (349, 44), (349, 96)], dashed=True)
T(549, 51, r"sequential mode: the updated state $e_t$ aims the next look $(t \leftarrow t+1)$", size=9, style="italic")

# ------------------------------------------------------------------ legend
lx, ly, lw_, lh = 150, 5, 552, 24
ax.add_patch(FancyBboxPatch((lx, ly), lw_, lh, boxstyle="round,pad=0,rounding_size=5", fc="white", ec=BLUE_E, lw=0.8, zorder=2))
x = lx + 12
ax.add_patch(Rectangle((x, ly + 7), 16, 10, fc=BLUE_F, ec=BLUE_H, lw=0, hatch="////", zorder=3)); ax.add_patch(Rectangle((x, ly + 7), 16, 10, fc="none", ec=BLUE_E, lw=0.8, zorder=4))
T(x + 21, ly + 12, "Pretrained ViT-Tiny/16, shared by both calls", size=9, ha="left"); x += 205
ax.add_patch(Rectangle((x, ly + 7), 16, 10, fc=ORAN_F, ec=ORAN_H, lw=0, hatch="////", zorder=3)); ax.add_patch(Rectangle((x, ly + 7), 16, 10, fc="none", ec=ORAN_E, lw=0.8, zorder=4))
T(x + 21, ly + 12, "New modules", size=9, ha="left"); x += 88
ax.add_patch(Rectangle((x, ly + 7), 10, 10, fc="white", ec=K, lw=0.7, zorder=3))
T(x + 15, ly + 12, "CLS token", size=9, ha="left"); x += 70
arrow([(x, ly + 12), (x + 20, ly + 12)]); T(x + 25, ly + 12, "Forward", size=9, ha="left"); x += 72
arrow([(x, ly + 12), (x + 22, ly + 12)], dashed=True); T(x + 27, ly + 12, "Recurrent state", size=9, ha="left")

save(fig, "architecture.png", dpi=320)
