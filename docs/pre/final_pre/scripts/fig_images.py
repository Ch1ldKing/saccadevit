"""Image-based figures: cover, dataset tiles, resize-vs-native, 4K grid geometry.

Every picture is a real sample: CUB / CIFAR test images, canvases rendered by the repository's
generator, SeaDronesSee and DOTA validation frames with their published boxes.
"""
import json

import numpy as np
from matplotlib.patches import ConnectionPatch, Rectangle
from PIL import Image

from style import ACCENT, ASSETS, INK, MUTED, fig_pt, save

Image.MAX_IMAGE_PIXELS = None
WEB = ASSETS / "web"
CAN = ASSETS / "canvas"
META = json.load(open(CAN / "meta.json"))


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def square(img, side):
    """Resize to side x side, as the classifier's loader does."""
    return np.asarray(Image.fromarray(img).resize((side, side), Image.BILINEAR))


def bare(ax, frame=True):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(frame); s.set_linewidth(0.6); s.set_edgecolor("#9AA3B0")


def zoom_inset(fig, ax, img, box, rect, pad=0.6, lw=1.0, color=ACCENT, corners=((0, 0), (1, 1)), mark=None):
    """Inset axes at figure-fraction `rect` showing img around `box` (x0, y0, x1, y1), linked to the main axes."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    side = max(w, h) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ar = (rect[2] * fig.get_figwidth()) / (rect[3] * fig.get_figheight())
    zw, zh = side * max(ar, 1), side / min(ar, 1) if ar < 1 else side
    zx0, zy0 = cx - zw / 2, cy - zh / 2
    zx0 = min(max(zx0, 0), img.shape[1] - zw); zy0 = min(max(zy0, 0), img.shape[0] - zh)
    ax.add_patch(Rectangle((zx0, zy0), zw, zh, fill=False, ec=color, lw=lw))
    iax = fig.add_axes(rect)
    iax.imshow(img[int(zy0):int(zy0 + zh), int(zx0):int(zx0 + zw)], interpolation="lanczos",
               extent=(zx0, zx0 + zw, zy0 + zh, zy0))
    iax.set_xlim(zx0, zx0 + zw); iax.set_ylim(zy0 + zh, zy0)
    iax.set_xticks([]); iax.set_yticks([])
    for s in iax.spines.values():
        s.set_edgecolor(color); s.set_linewidth(lw * 1.2)
    for (fx, fy) in corners:
        a = (zx0 + fx * zw, zy0 + fy * zh)
        fig.add_artist(ConnectionPatch(xyA=a, coordsA=ax.transData, xyB=(fx, 1 - fy), coordsB=iax.transAxes,
                                       color=color, lw=lw * 0.6, alpha=0.8))
    if mark is not None:
        for b in mark:
            iax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="white", lw=0.9, ls=(0, (3, 2))))
    return iax


# ---------------------------------------------------------------- cover
def cover():
    img = load(WEB / "sea_3653.jpg")
    W, H = 404, 227.25
    fig = fig_pt(W, H)
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img); bare(ax)
    box = (2873, 1279, 2873 + 82, 1279 + 46)
    zoom_inset(fig, ax, img, box, [0.035, 0.06, 0.30, 0.30 * W / H], pad=0.75, corners=((0, 0), (1, 1)))
    save(fig, "cover_sea.png")


# ---------------------------------------------------------------- slide 2: resize vs native
def resize_vs_native():
    key = "c768_51"
    img = load(CAN / f"{key}.png"); b = META[key]["box"]
    small = np.asarray(Image.fromarray(img).resize((224, 224), Image.BILINEAR, reducing_gap=3.0))
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    win = 96
    x0, y0 = int(cx - win / 2), int(cy - win / 2)
    native = img[y0:y0 + win, x0:x0 + win]
    s = 224 / 768
    seen = small[int(round(y0 * s)):int(round((y0 + win) * s)), int(round(x0 * s)):int(round((x0 + win) * s))]
    W, H = 372, 262
    fig = fig_pt(W, H)
    ax = fig.add_axes([0, 1 - 232 / H, 232 / W, 232 / H]); ax.imshow(img); bare(ax)
    ax.add_patch(Rectangle((x0, y0), win, win, fill=False, ec=ACCENT, lw=1.2))
    side, left = 88, 252 / W
    for k, (tile, title, px) in enumerate([(seen, "After resizing to 224²", f"{seen.shape[1]} × {seen.shape[0]} px shown"),
                                           (native, "Native pixels", f"{win} × {win} px shown")]):
        top = k * (side + 30)
        fig.text(left, 1 - top / H, title, fontsize=9.5, fontweight="bold", color=INK, va="top")
        fig.text(left, 1 - (top + 12.5) / H, px, fontsize=8.5, color=MUTED, va="top")
        a = fig.add_axes([left, 1 - (top + 26 + side) / H, side / W, side / H]); a.imshow(tile, interpolation="nearest"); bare(a)
        for sp in a.spines.values():
            sp.set_edgecolor(ACCENT if k == 1 else "#9AA3B0"); sp.set_linewidth(1.0)
    fig.text(0, (H - 232 - 10) / H, "Canvas 768²: one 49 px CIFAR-100 target among eight scrambled distractors",
             fontsize=8.5, color=MUTED, va="top")
    save(fig, "resize_vs_native.png")


# ---------------------------------------------------------------- slide 7: dataset tiles (260 x 172 pt)
def tile_cub():
    ids = [30, 700, 1500, 2402, 4201, 5101]
    W, H, s, g = 260, 172, 84, 4
    fig = fig_pt(W, H)
    for k, i in enumerate(ids):
        im = square(load(WEB / f"cub_{i}.jpg"), 448)
        r, c = divmod(k, 3)
        a = fig.add_axes([c * (s + g) / W, 1 - (r * (s + g) + s) / H, s / W, s / H]); a.imshow(im); bare(a)
    save(fig, "tile_cub.png")


def tile_canvas():
    key = "c512_3"
    img = load(CAN / f"{key}.png"); b = META[key]["box"]
    W, H = 260, 172
    fig = fig_pt(W, H)
    ax = fig.add_axes([0, 0, 172 / W, 1]); ax.imshow(img); bare(ax)
    p = 10
    ax.add_patch(Rectangle((b[0] - p, b[1] - p), b[2] - b[0] + 2 * p, b[3] - b[1] + 2 * p, fill=False, ec=ACCENT, lw=1.1))
    crop = img[b[1] - p:b[3] + p, b[0] - p:b[2] + p]
    a = fig.add_axes([176 / W, 1 - 84 / H, 84 / W, 84 / H]); a.imshow(crop, interpolation="nearest"); bare(a)
    for sp in a.spines.values():
        sp.set_edgecolor(ACCENT); sp.set_linewidth(1.0)
    small = np.asarray(Image.fromarray(img).resize((224, 224), Image.BILINEAR, reducing_gap=3.0))
    f = 224 / 512
    seen = small[int(round((b[1] - p) * f)):int(round((b[3] + p) * f)), int(round((b[0] - p) * f)):int(round((b[2] + p) * f))]
    a = fig.add_axes([176 / W, 0, 84 / W, 84 / H]); a.imshow(seen, interpolation="nearest"); bare(a)
    save(fig, "tile_canvas.png")


def tile_cifar():
    z = np.load(WEB / "cifar100_test.npz")["images"]
    W, H, s, g = 260, 172, 84, 4
    fig = fig_pt(W, H)
    for k, i in enumerate([0, 3, 7, 12, 19, 27]):
        r, c = divmod(k, 3)
        a = fig.add_axes([c * (s + g) / W, 1 - (r * (s + g) + s) / H, s / W, s / H])
        a.imshow(z[i], interpolation="bicubic"); bare(a)
    save(fig, "tile_cifar.png")


# ---------------------------------------------------------------- slide 14: 4K tiles (270 x 152 pt, 16:9)
def tile_4k():
    W, H = 270, 151.9
    # Canvas-4K
    key = "c4k_51"
    img = load(CAN / f"{key}.png"); b = META[key]["box"]
    fig = fig_pt(W, H); ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img); bare(ax)
    zoom_inset(fig, ax, img, b, [0.03, 0.06, 0.26, 0.26 * W / H], pad=0.5, corners=((0, 0), (1, 1)))
    save(fig, "tile_canvas4k.png")
    # SeaDronesSee
    img = load(WEB / "sea_11618.jpg")
    fig = fig_pt(W, H); ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img); bare(ax)
    zoom_inset(fig, ax, img, (1662, 1222, 1968, 1313), [0.03, 0.06, 0.34, 0.34 * W / H * 0.62], pad=0.22,
               corners=((0, 0), (1, 1)))
    save(fig, "tile_sea.png")
    # DOTA (native 4283 x 2543, letterboxed to 16:9 by the loader; shown here in its native aspect, centre-cropped)
    img = load(WEB / "dota_430.jpg"); d = json.load(open(WEB / "dota_430.json"))
    h = int(img.shape[1] * 9 / 16); top = (img.shape[0] - h) // 2
    crop = img[top:top + h]
    fig = fig_pt(W, H); ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(crop); bare(ax)
    boxes = [(x, y - top, x + w, y - top + hh) for x, y, w, hh in d["boxes"]]
    for x0, y0, x1, y1 in boxes:
        ax.add_patch(Rectangle((x0 - 14, y0 - 14), x1 - x0 + 28, y1 - y0 + 28, fill=False, ec="#FFD23F", lw=0.55))
    xs = np.array([[(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2] for bb in boxes])
    best = max(xs, key=lambda c: ((abs(xs[:, 0] - c[0]) < 170) & (abs(xs[:, 1] - c[1]) < 100)).sum())
    zb = (best[0] - 170, best[1] - 100, best[0] + 170, best[1] + 100)
    zoom_inset(fig, ax, crop, zb, [0.63, 0.06, 0.34, 0.34 * W / H * 0.59], pad=0.0, corners=((0, 0), (1, 1)),
               color="#FFD23F")
    save(fig, "tile_dota.png")
    print("dota boxes", len(boxes))


# ---------------------------------------------------------------- slide 15: grid geometry on a real UHD frame
def grid_geometry():
    img = load(WEB / "sea_11618.jpg")
    Hh, Ww = img.shape[:2]
    tgt = (1899, 1226, 1899 + 69, 1226 + 87)          # largest annotated swimmer (designated target)
    cx, cy = (tgt[0] + tgt[2]) / 2, (tgt[1] + tgt[3]) / 2
    side = 128

    def snapped(n):
        cw, ch = Ww / n, Hh / n
        gx, gy = (int(cx // cw) + 0.5) * cw, (int(cy // ch) + 0.5) * ch
        x0 = min(max(gx - side / 2, 0), Ww - side); y0 = min(max(gy - side / 2, 0), Hh - side)
        ix = max(0, min(x0 + side, tgt[2]) - max(x0, tgt[0])); iy = max(0, min(y0 + side, tgt[3]) - max(y0, tgt[1]))
        cov = ix * iy / ((tgt[2] - tgt[0]) * (tgt[3] - tgt[1]))
        return (x0, y0, x0 + side, y0 + side), cov

    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=1.6, foreground="#0B1A14")]
    W = 400
    fh, gap = W * 9 / 16, 5
    pw = (W - gap) / 2
    ph = pw * 0.5
    H = fh + gap + ph
    fig = fig_pt(W, H)
    ax = fig.add_axes([0, 1 - fh / H, 1, fh / H]); ax.imshow(img); bare(ax)
    for k in range(1, 14):
        ax.axvline(k * Ww / 14, color="white", lw=0.35, alpha=0.5); ax.axhline(k * Hh / 14, color="white", lw=0.35, alpha=0.5)
    zw, zh = 470, 235
    zx0, zy0 = 2010 - zw / 2, 1291 - zh / 2
    ax.add_patch(Rectangle((zx0, zy0), zw, zh, fill=False, ec="white", lw=1.0))
    ax.text(0.012, 0.965, "3840 × 2160 frame, 14×14 action grid", transform=ax.transAxes, color="white", fontsize=8.5,
            va="top", path_effects=halo)
    res = {}
    for k, n in enumerate((14, 28)):
        box, cov = snapped(n); res[n] = cov
        a = fig.add_axes([k * (pw + gap) / W, 0, pw / W, ph / H])
        a.imshow(img[int(zy0):int(zy0 + zh), int(zx0):int(zx0 + zw)], extent=(zx0, zx0 + zw, zy0 + zh, zy0), interpolation="lanczos")
        a.set_xlim(zx0, zx0 + zw); a.set_ylim(zy0 + zh, zy0); bare(a)
        for g in np.arange(0, Ww, Ww / n):
            a.axvline(g, color="white", lw=0.4, alpha=0.55)
        for g in np.arange(0, Hh, Hh / n):
            a.axhline(g, color="white", lw=0.4, alpha=0.55)
        a.add_patch(Rectangle((box[0], box[1]), side, side, fill=False, ec="#FFD23F", lw=1.4))
        a.add_patch(Rectangle((tgt[0], tgt[1]), tgt[2] - tgt[0], tgt[3] - tgt[1], fill=False, ec="#FF5A4F", lw=1.1))
        a.text(0.025, 0.94, f"{n}×{n} grid", transform=a.transAxes, color="white", fontsize=9, fontweight="bold", va="top",
               path_effects=halo)
        a.text(0.025, 0.06, f"nearest cell: {cov * 100:.0f}% of the target", transform=a.transAxes, color="white",
               fontsize=8.5, va="bottom", path_effects=halo)
    print("coverage", res)
    save(fig, "grid_geometry.png")



# ---------------------------------------------------------------- merged benchmark slide: 16:9 tiles (270 x 152 pt)
def center_crop(img, aspect):
    h, w = img.shape[:2]
    if w / h > aspect:
        nw = int(round(h * aspect)); x0 = (w - nw) // 2
        return img[:, x0:x0 + nw]
    nh = int(round(w / aspect)); y0 = (h - nh) // 2
    return img[y0:y0 + nh]


def grid_wide(images, name, W=270, H=151.9, g=4, interp="antialiased"):
    cw, ch = (W - 2 * g) / 3, (H - g) / 2
    fig = fig_pt(W, H)
    for k, im in enumerate(images):
        r, c = divmod(k, 3)
        a = fig.add_axes([c * (cw + g) / W, 1 - (r * (ch + g) + ch) / H, cw / W, ch / H])
        a.imshow(center_crop(im, cw / ch), interpolation=interp, aspect="auto"); bare(a)
    save(fig, name)


def tile_cub_wide():
    grid_wide([square(load(WEB / f"cub_{i}.jpg"), 448) for i in [30, 700, 1500, 2402, 4201, 5101]], "tile_cub_wide.png")


def tile_cifar_wide():
    z = np.load(WEB / "cifar100_test.npz")["images"]
    grid_wide([square(z[i], 224) for i in [0, 3, 7, 12, 19, 27]], "tile_cifar_wide.png", interp="bicubic")


def tile_canvas_wide():
    key = "c512_3"
    img = load(CAN / f"{key}.png"); b = META[key]["box"]
    W, H, g = 270, 151.9, 4
    side = (H - g) / 2
    fig = fig_pt(W, H)
    ax = fig.add_axes([0, 0, H / W, 1]); ax.imshow(img); bare(ax)
    p = 10
    ax.add_patch(Rectangle((b[0] - p, b[1] - p), b[2] - b[0] + 2 * p, b[3] - b[1] + 2 * p, fill=False, ec=ACCENT, lw=1.1))
    crop = img[b[1] - p:b[3] + p, b[0] - p:b[2] + p]
    small = np.asarray(Image.fromarray(img).resize((224, 224), Image.BILINEAR, reducing_gap=3.0))
    f = 224 / 512
    seen = small[int(round((b[1] - p) * f)):int(round((b[3] + p) * f)), int(round((b[0] - p) * f)):int(round((b[2] + p) * f))]
    x = H + g
    for k, (tile, text) in enumerate([(crop, "native\npixels"), (seen, "after\nresize\nto 224²")]):
        y = k * (side + g)
        a = fig.add_axes([x / W, 1 - (y + side) / H, side / W, side / H]); a.imshow(tile, interpolation="nearest"); bare(a)
        if k == 0:
            for sp in a.spines.values():
                sp.set_edgecolor(ACCENT); sp.set_linewidth(1.0)
        fig.text((x + side + 5) / W, 1 - (y + side / 2) / H, text, fontsize=7.5, color=MUTED, va="center", linespacing=1.15)
    save(fig, "tile_canvas_wide.png")

if __name__ == "__main__":
    cover(); resize_vs_native(); tile_cub(); tile_canvas(); tile_cifar(); tile_4k(); grid_geometry()
