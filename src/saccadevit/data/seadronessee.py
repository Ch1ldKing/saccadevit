"""Native-resolution SeaDronesSee Object Detection v2, projected to swimmer presence."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .cifar import NO_PARTS


class SeaDronesSee(Dataset):
    def __init__(self, root, split: str, size: int, mean, std, val_frac: float = 0.1, image_width: int = 3840):
        if split not in {"train", "val"}:
            raise ValueError("SeaDronesSee OD v2 publishes labels for train and val only.")
        root = Path(root)
        data = json.loads((root / "annotations" / f"instances_{split}.json").read_text())
        swimmer, = [c["id"] for c in data["categories"] if c["name"] == "swimmer"]
        self.shape = (image_width, size)
        self.directory = root / "images" / split
        self.images = sorted((im for im in data["images"] if (im["width"], im["height"]) == self.shape),
                             key=lambda im: im["id"])
        if not self.images:
            raise ValueError(f"No {image_width}x{size} images in {split}")
        boxes = defaultdict(list)
        for ann in data["annotations"]:
            if ann["category_id"] == swimmer and not ann.get("iscrowd", False):
                x, y, w, h = ann["bbox"]
                x1, y1 = max(0., x), max(0., y)
                x2, y2 = min(image_width, x + w), min(size, y + h)
                if x2 > x1 and y2 > y1:
                    boxes[ann["image_id"]].append([x1 / image_width, y1 / size, x2 / image_width, y2 / size])
        self.boxes = [sorted(boxes[im["id"]], key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
                      for im in self.images]
        self.max_boxes = max(1, max(map(len, self.boxes)))
        self.labels = [int(bool(boxes)) for boxes in self.boxes]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        row = self.images[index]
        with Image.open(self.directory / row["file_name"]) as image:
            if image.size != self.shape:
                raise ValueError(f"Image {row['id']} has size {image.size}, expected {self.shape}")
            rgb = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
        boxes = torch.zeros(self.max_boxes, 4)
        if self.boxes[index]:
            boxes[:len(self.boxes[index])] = torch.tensor(self.boxes[index])
        return {"image": rgb, "label": self.labels[index], "box": boxes[0], "all_boxes": boxes,
                "parts": NO_PARTS, "image_id": row["id"]}
