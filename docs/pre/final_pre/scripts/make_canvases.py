"""Render benchmark test canvases with the repository's own generator (src/saccadevit/data/canvas.py)."""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))
from saccadevit.data.canvas import Canvas
from PIL import Image

z = np.load("assets/web/cifar100_test.npz")
names = None
def make(size, width=None, target_px=None):
    c = Canvas.__new__(Canvas)
    c.images, c.labels = z["images"], z["labels"]
    c.size, c.width, c.distractors = size, width or size, 8
    c.target_px = tuple(target_px) if target_px else (size // 16, size * 7 // 64)
    c.train, c._up = False, None
    return c

out = Path("assets/canvas"); out.mkdir(exist_ok=True)
subset = np.sort(np.random.default_rng(0).choice(10000, 512, replace=False))  # the paired UHD test identities
meta = {}
jobs = [("c512", make(512), [0, 1, 2, 3, 4, 5]),
        ("c768", make(768, target_px=(32, 56)), [int(i) for i in subset[:6]]),
        ("c4k", make(2160, 3840, (32, 56)), [int(i) for i in subset[:6]])]
for tag, ds, idxs in jobs:
    for i in idxs:
        s = ds[i]
        im = s["image"].permute(1, 2, 0).numpy()
        H, W = im.shape[:2]
        b = (s["box"].numpy() * np.array([W, H, W, H])).round().astype(int).tolist()
        Image.fromarray(im).save(out / f"{tag}_{i}.png")
        meta[f"{tag}_{i}"] = dict(box=b, label=s["label"], W=W, H=H)
        print(tag, i, (W, H), b, s["label"])
json.dump(meta, open(out / "meta.json", "w"), indent=1)
