"""Materialize the DOTA-v1.5 4K cohort from a pinned original-resolution JPEG mirror."""

import argparse
import json
import random
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

from PIL import Image

REV = "a27c8382cd832fd6855d4a2e2f0a8ff35381c640"
SPLITS = {"train": 1411, "validation": 458}


def fetch_page(root, split, offset):
    dest = root / f"{split}-{offset}.json"
    if not dest.exists():
        query = urlencode(dict(dataset="finedet/dota", config="v1.5", split=split,
                               offset=offset, length=min(50, SPLITS[split] - offset)))
        payload = subprocess.check_output(["curl", "-fsSL", "--retry", "4", "--retry-all-errors", "--max-time", "120",
                                          f"https://datasets-server.huggingface.co/rows?{query}"])
        data = json.loads(payload)["rows"]
        with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as f:
            json.dump(data, f)
        Path(f.name).replace(dest)
    rows = json.loads(dest.read_text())
    if [r["row_idx"] for r in rows] != list(range(offset, min(offset + 50, SPLITS[split]))):
        raise ValueError(f"Incomplete {split} page at {offset}")
    if any(r["truncated_cells"] or REV not in r["row"]["image"]["src"] for r in rows):
        raise ValueError(f"Incomplete or unexpected revision in {dest}")
    return rows


def collect(root, split, workers):
    with ThreadPoolExecutor(workers) as pool:
        pages = pool.map(lambda off: fetch_page(root, split, off), range(0, SPLITS[split], 50))
        records = []
        for page in pages:
            for raw in page:
                row = raw["row"]
                w, h = row["width"], row["height"]
                if max(w, h) < 3840 or min(w, h) < 2160:
                    continue
                obj = row["objects"]
                boxes = [b for c, b, d in zip(obj["category"], obj["bbox"], obj["difficult"]) if c == 10 and not d]
                records.append({"id": raw["row_idx"], "width": w, "height": h, "boxes": boxes,
                                "difficult_only": 10 in obj["category"] and not boxes,
                                "url": row["image"]["src"]})
    return records


def fetch_rgb(row, dest):
    path = dest / f"{row['id']}.jpg"
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--retry-all-errors", "--max-time", "1200", "--continue-at", "-", row["url"], "-o", str(tmp)], check=True)
        with Image.open(tmp) as im:
            if im.size != (row["width"], row["height"]):
                raise ValueError(f"Source image {row['id']} has size {im.size}")
            im.load()
        tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--metadata-only", action="store_true")
    p.add_argument("--split", choices=SPLITS, nargs="+", default=list(SPLITS))
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    cache = args.cache or args.dest / "rows"
    cache.mkdir(parents=True, exist_ok=True)
    args.dest.mkdir(parents=True, exist_ok=True)
    for split in args.split:
        records = collect(cache, split, args.workers)
        name = "val" if split == "validation" else split
        def manifest(path, rows):
            path.write_text(json.dumps([{k: v for k, v in r.items() if k != "url"} for r in rows]))
        manifest(args.dest / f"native_{name}.json", records)
        eligible = [r for r in records if not r["difficult_only"]]
        if split == "train":
            # Fixed pilot training budget; keep validation at natural prevalence.
            rng = random.Random(0)
            pos = [r for r in eligible if r["boxes"]]
            neg = [r for r in eligible if not r["boxes"]]
            eligible = sorted(rng.sample(pos, min(32, len(pos))) + rng.sample(neg, min(32, len(neg))), key=lambda r: r["id"])
        print(f"{name}: 4K scenes={len(records)} RGB cohort={len(eligible)} positive={sum(bool(r['boxes']) for r in eligible)}", flush=True)
        if not args.metadata_only:
            images = args.dest / "images" / name
            images.mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(args.workers) as pool:
                list(pool.map(lambda row: fetch_rgb(row, images), eligible))
            manifest(args.dest / f"{name}.json", eligible)


if __name__ == "__main__":
    main()
