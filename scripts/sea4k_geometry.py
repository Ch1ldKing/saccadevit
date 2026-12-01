"""Print paired, annotation-only first-look coverage on the native UHD validation split."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def report(path):
    coco = json.loads(path.read_text())
    wh = np.array([3840, 2160])
    rows = {r["id"]: r for r in coco["images"] if (r["width"], r["height"]) == tuple(wh)}
    swimmer, = [c["id"] for c in coco["categories"] if c["name"] == "swimmer"]
    boxes = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["image_id"] in rows and ann["category_id"] == swimmer and not ann.get("iscrowd", False):
            x, y, w, h = ann["bbox"]
            box = np.clip([x, y, x+w, y+h], 0, np.tile(wh, 2))
            if (box[2:] > box[:2]).all():
                boxes[ann["image_id"]].append(box)
    designated = np.array([max(objects, key=lambda b: np.prod(b[2:]-b[:2])) for objects in boxes.values()])
    sizes = designated[:, 2:] - designated[:, :2]
    centres = (designated[:, 2:] + designated[:, :2]) / 2
    groups = defaultdict(set)
    for image_id, row in rows.items():
        groups[row["source"]["video"]].add(image_id in boxes)
    composition = Counter(tuple(sorted(classes)) for classes in groups.values())
    print(f"{len(rows)} frames from {len(groups)} source videos; {len(boxes)} positive, {len(rows)-len(boxes)} negative.")
    print(f"Video labels: {composition[(True,)]} all-positive, {composition[(False,)]} all-negative, "
          f"{composition[(False, True)]} mixed.")
    snapped = [(np.clip(np.floor(centres / wh * g), 0, g-1) + .5) / g * wh for g in (14, 28)]
    print(f"Median longest side {np.median(sizes.max(axis=1)):.1f} px; median centre displacement "
          f"{np.median(np.linalg.norm(centres-snapped[0], axis=1)):.1f} px on the 14×14 grid.")
    print("\n| Crop side | Exact centre | 14×14 grid | 28×28 grid |\n|---:|---:|---:|---:|")
    for side in (64, 128, 256, 512):
        cells = [str(side)]
        for centre in [centres, *snapped]:
            crop = np.clip(centre, side/2, wh-side/2)
            overlap = np.minimum(crop+side/2, designated[:, 2:]) - np.maximum(crop-side/2, designated[:, :2])
            hits = np.maximum(overlap, 0).prod(1) >= .5 * sizes.prod(1)
            cells.append(f"{hits.sum()} ({100*hits.mean():.1f}%)")
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("annotations", type=Path)
    report(ap.parse_args().annotations)
