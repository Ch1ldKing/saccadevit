"""Materialize the DOTA-v1.5 4K cohort from a pinned original-resolution JPEG mirror."""

import argparse
import fcntl
import json
import random
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from PIL import Image

REV = "a27c8382cd832fd6855d4a2e2f0a8ff35381c640"
SPLITS = {"train": 1411, "validation": 458}


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f)
    Path(f.name).replace(path)


def valid_rows(rows, offset, length):
    return ([r["row_idx"] for r in rows] == list(range(offset, offset + length))
            and all(not r["truncated_cells"] and f"/{REV}/" in r["row"]["image"]["src"] for r in rows))


def get_rows(split, offset, length, refresh=False):
    params = dict(dataset="finedet/dota", config="v1.5", split=split, offset=offset, length=length)
    if refresh:
        params["v"] = time.time_ns()
    url = f"https://datasets-server.huggingface.co/rows?{urlencode(params)}"
    payload = subprocess.check_output(["curl", "-fsSL", "--retry", "4", "--retry-all-errors", "--max-time", "120", url])
    rows = json.loads(payload)["rows"]
    if not valid_rows(rows, offset, length):
        raise ValueError(f"Incomplete or unexpected source revision for {split} rows starting at {offset}")
    return rows


def fetch_page(root, split, offset):
    dest = root / f"{split}-{offset}.json"
    length = min(50, SPLITS[split] - offset)
    if dest.is_file():
        try:
            rows = json.loads(dest.read_text())
            if valid_rows(rows, offset, length):
                return rows
        except (ValueError, KeyError, TypeError):
            pass
    rows = get_rows(split, offset, length)
    atomic_json(dest, rows)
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


def valid_rgb(path, row):
    if not path.is_file():
        return False
    try:
        with Image.open(path) as im:
            if im.format != "JPEG" or im.size != (row["width"], row["height"]):
                return False
            im.load()
    except (OSError, ValueError):
        return False
    return True


def fetch_rgb(row, dest, split):
    path = dest / f"{row['id']}.jpg"
    if valid_rgb(path, row):
        return
    tmp = path.with_suffix(".part")
    if valid_rgb(tmp, row):
        tmp.replace(path)
        return
    url = row["url"]
    expires = int(parse_qs(urlsplit(url).query).get("Expires", [0])[0])
    for attempt in range(2):
        if attempt or expires <= time.time() + 120:
            fresh, = get_rows(split, row["id"], 1, refresh=True)
            url = fresh["row"]["image"]["src"]
        result = subprocess.run(["curl", "-fsSL", "--retry", "3", "--retry-all-errors", "--max-time", "1200",
                                 "--continue-at", "-", url, "-o", str(tmp)], capture_output=True)
        if result.returncode == 0 and valid_rgb(tmp, row):
            tmp.replace(path)
            return
        # Start clean if the stream decoded incorrectly or the server rejected the range.
        if result.returncode in (0, 33, 36) or b"416" in result.stderr:
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to retrieve a valid native JPEG for {split} row {row['id']}")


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
        # A resumed acquisition and a second CLI invocation can share a staging directory.
        with (args.dest / f".prepare_{split}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            prepare_split(args, cache, split)


def manifest(path, rows):
    atomic_json(path, [{k: v for k, v in r.items() if k != "url"} for r in rows])


def prepare_split(args, cache, split):
    records = collect(cache, split, args.workers)
    name = "val" if split == "validation" else split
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
            list(pool.map(lambda row: fetch_rgb(row, images, split), eligible))
        manifest(args.dest / f"{name}.json", eligible)


if __name__ == "__main__":
    main()
