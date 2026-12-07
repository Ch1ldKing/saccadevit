"""Build the native UHD swimmer benchmark from the pinned OD-v2 redistribution.

Inputs:
  SeaDronesSee.tar.zst from hf.co/datasets/duyle2408/SeaDronesSee-zipped,
  revision b7a349d3de96d8858e4e4e4ae809fd6f12bb12f6.
  instances_val.json from github.com/Ben93kie/SeaDronesSee,
  commit 8062b5df484bfeab7ebb8c039ca535dee05b6d8e, OD/evaluation of OD V2/required files.
"""

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

from PIL import Image

ARCHIVE_SHA256 = "60847d36132049d11c41e297b2e86ec4fe2b36e3663c7b0ae1629b04ee5348fc"
SIZE = (3840, 2160)


def prepare(archive, official_val, dest):
    with archive.open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    if sha != ARCHIVE_SHA256:
        raise ValueError(f"Archive SHA-256 mismatch: {sha}")
    for split in ("train", "val"):
        (dest / "images" / split).mkdir(parents=True, exist_ok=True)
    (dest / "annotations").mkdir(exist_ok=True)
    images = {"train": {}, "val": {}}
    labels = {"train": {}, "val": {}}
    with subprocess.Popen(["zstd", "-dc", archive], stdout=subprocess.PIPE) as process:
        with tarfile.open(fileobj=process.stdout, mode="r|") as tar:
            for member in tar:
                parts = Path(member.name).parts
                if len(parts) != 6 or not member.isfile():
                    continue
                _, data, kind, split, _, name = parts
                if data != "data" or split not in images or kind not in {"labels", "images"}:
                    continue
                suffix = ".txt" if kind == "labels" else ".jpg"
                if Path(name).suffix != suffix:
                    continue
                image_id = int(Path(name).stem)
                if kind == "labels":
                    labels[split][image_id] = tar.extractfile(member).read().decode().splitlines()
                    continue
                payload = tar.extractfile(member).read()
                with Image.open(io.BytesIO(payload)) as image:
                    if image.size != SIZE:
                        continue
                path = dest / "images" / split / name
                path.write_bytes(payload)
                if image_id in images[split]:
                    raise ValueError(f"Duplicate image ID in {split}: {image_id}")
                images[split][image_id] = dict(id=image_id, width=SIZE[0], height=SIZE[1], file_name=name)
        if process.wait():
            raise ValueError("zstd decompression failed")

    if hashlib.sha256(official_val.read_bytes()).hexdigest() != "9e965c832263e6b9b9dd299637833e5b93924ecf9a1780b16fbd7c53e4a63f5e":
        raise ValueError("Official validation COCO annotation SHA-256 mismatch")
    reference = json.loads(official_val.read_text())
    val_images = {im["id"] for im in reference["images"] if (im["width"], im["height"]) == SIZE}
    if val_images != images["val"].keys():
        raise ValueError("Redistributed UHD validation set differs from the official annotation file")
    if images["train"].keys() & images["val"].keys():
        raise ValueError("Overlapping train and validation image IDs")
    # The mirror exports normalized xywh, with swimmer at index 0. Verify its class
    # mapping and coordinates on the public COCO validation labels before using train.
    for split in ("val", "train"):
        output = {"categories": [{"id": 1, "name": "swimmer"}], "images": [], "annotations": []}
        val_boxes = {}
        for im in images[split].values():
            image_id = im["id"]
            output["images"].append(im)
            boxes = []
            for line in labels[split][image_id]:
                c, cx, cy, w, h = map(float, line.split())
                if c != 0:
                    continue
                box = [(cx - w / 2) * SIZE[0], (cy - h / 2) * SIZE[1], w * SIZE[0], h * SIZE[1]]
                output["annotations"].append({"image_id": image_id, "bbox": box, "category_id": 1})
                boxes.append(box)
            val_boxes[image_id] = boxes
        if split == "val":
            reference_boxes = {i: [] for i in val_images}
            for ann in reference["annotations"]:
                if ann["image_id"] in val_images and ann["category_id"] == 1:
                    reference_boxes[ann["image_id"]].append(ann["bbox"])
            for i, expected in reference_boxes.items():
                # Resolve pairs geometrically since target ordering can differ.
                actual = list(val_boxes[i])
                for box in expected:
                    match = next((j for j, b in enumerate(actual) if max(abs(x-y) for x, y in zip(b, box)) < 1.), None)
                    if match is None:
                        raise ValueError(f"Validation box mismatch on {i}: {box}")
                    actual.pop(match)
                if actual:
                    raise ValueError(f"Additional validation swimmers on {i}")
            output = reference
        file = dest / "annotations" / f"instances_{split}.json"
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(output))
        tmp.replace(file)
        pos = sum(bool(v) for v in val_boxes.values())
        print(f"{split}: {len(val_boxes)} UHD frames, {pos} swimmer positive, {len(val_boxes)-pos} negative", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("official_val", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.official_val, args.dest)
