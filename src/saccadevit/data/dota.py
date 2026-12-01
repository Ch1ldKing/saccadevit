"""Small-vehicle presence on original 4K-tier DOTA v1.5 images, fitted into a UHD canvas."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .cifar import NO_PARTS


class DOTA(Dataset):
    def __init__(self, root, split, size, mean, std, val_frac=0.1, image_width=3840):
        if split not in ("train", "val"):
            raise ValueError("DOTA provides annotated train/val splits")
        self.root = Path(root)
        self.rows = json.loads((self.root / f"{split}.json").read_text())
        self.images = self.root / "images" / split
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
        with Image.open(self.images / f"{r['id']}.jpg") as im:
            if im.size != (w, h):
                raise ValueError(f"Unexpected dimensions for DOTA image {r['id']}")
            canvas = Image.new("RGB", (self.width, self.height), (128, 128, 128))
            canvas.paste(im.convert("RGB").resize((rw, rh), Image.Resampling.BILINEAR), (left, top))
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
