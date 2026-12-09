"""Small-vehicle presence on original DOTA v1.5 images (4K-tier pilot or the full split), fitted into a UHD canvas."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .cifar import NO_PARTS


def letterbox(im, width, height):
    """Fit `im` into a grey width x height canvas (aspect kept, centred) -> (canvas, rw, rh, left, top)."""
    w, h = im.size
    scale = min(width / w, height / h)
    rw, rh = round(w * scale), round(h * scale)
    left, top = (width - rw) // 2, (height - rh) // 2
    canvas = Image.new("RGB", (width, height), (128, 128, 128))
    canvas.paste(im.convert("RGB").resize((rw, rh), Image.Resampling.BILINEAR), (left, top))
    return canvas, rw, rh, left, top


class DOTA(Dataset):
    """Pilot root: train/val manifests. Full root (prepare_dota4k.py --protocol full): train/val carved from the
    DOTA train split, test = DOTA validation, plus canvas/<split>/<id>.npy pre-rendered by `letterbox`.
    A split never mixes source folders."""

    def __init__(self, root, split, size, mean, std, val_frac=0.1, image_width=3840):
        self.root = Path(root)
        if not (self.root / f"{split}.json").is_file():
            raise ValueError(f"No {split} manifest in {self.root}")
        self.rows = json.loads((self.root / f"{split}.json").read_text())
        source = self.rows[0].get("source_split", split)  # image folder; ids are unique within it
        self.images = self.root / "images" / source
        self.canvas = self.root / "canvas" / f"{image_width}x{size}" / source
        self.width, self.height = image_width, size
        self.max_boxes = max(1, max(len(r["boxes"]) for r in self.rows))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        w, h = r["width"], r["height"]
        scale = min(self.width / w, self.height / h)
        rw, rh = round(w * scale), round(h * scale)
        left, top = (self.width - rw) // 2, (self.height - rh) // 2
        cached = self.canvas / f"{r['id']}.npy"
        if cached.is_file():
            canvas = np.load(cached)
        else:
            with Image.open(self.images / f"{r['id']}.jpg") as im:
                if im.size != (w, h):
                    raise ValueError(f"Unexpected dimensions for DOTA image {r['id']}")
                canvas = letterbox(im, self.width, self.height)[0]
        boxes = torch.zeros(self.max_boxes, 4)
        if r["boxes"]:
            vals = sorted(r["boxes"], key=lambda b: b[2] * b[3], reverse=True)
            b = torch.tensor(vals, dtype=torch.float32)
            xyxy = torch.cat([b[:, :2], b[:, :2] + b[:, 2:]], 1)
            ratios = xyxy.new_tensor([rw / w, rh / h, rw / w, rh / h])
            offsets = xyxy.new_tensor([left, top, left, top])
            extent = xyxy.new_tensor([self.width, self.height, self.width, self.height])
            boxes[:len(b)] = (xyxy * ratios + offsets) / extent
        return {"image": torch.from_numpy(np.array(canvas)).permute(2, 0, 1), "label": int(bool(r["boxes"])),
                "box": boxes[0], "all_boxes": boxes, "parts": NO_PARTS, "image_id": r["id"]}
