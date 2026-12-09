"""Materialize DOTA-v1.5 small-vehicle cohorts from a pinned original-resolution JPEG mirror.

--protocol pilot (default): the 4K-tier cohort, 64 sampled training scenes, all 4K-tier validation scenes.
--protocol full: every image, read from the parquet shards of the same pinned revision on the Hub (the original
JPEG bytes; the datasets-server assets used by the pilot are re-encoded, mean |diff| ~1/255). Row ids equal the
datasets-server row_idx. train/val = a label-stratified 90/10 split of the DOTA train split (seed in split.json),
test = the DOTA validation split; each image is also rendered once into the UHD canvas
(canvas/<W>x<H>/<source split>/<id>.npy, uint8 HWC) so training does not decode native JPEGs. Needs pyarrow
(`uv run --with pyarrow`).
Images whose only small vehicles are 'difficult' are excluded in both protocols.
"""

import argparse
import fcntl
import json
import random
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # DOTA scenes reach 20k px per side

REV = "a27c8382cd832fd6855d4a2e2f0a8ff35381c640"
SPLITS = {"train": 1411, "validation": 458}


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f)
    Path(f.name).replace(path)


def valid_rows(rows, offset, length):
    return ([r["row_idx"] for r in rows] == list(range(offset, offset + length))
            and all(not r["truncated_cells"] and f"/{REV}/" in r["row"]["image"]["src"] for r in rows))


def http_get(url, dest=None, tries=5, timeout=120):
    """GET with retries (no curl on hw02); resumes a partial `dest` with a Range request."""
    for attempt in range(tries):
        try:
            start = dest.stat().st_size if dest is not None and dest.exists() else 0
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if dest is None:
                    return r.read()
                with dest.open("ab" if start and r.status == 206 else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                return None
        except urllib.error.HTTPError as e:
            if e.code == 416 and dest is not None:
                dest.unlink(missing_ok=True)
            if e.code in (403, 404) or attempt == tries - 1:
                raise
        except OSError:
            if attempt == tries - 1:
                raise
        time.sleep(2 ** attempt)


def get_rows(split, offset, length, refresh=False):
    params = dict(dataset="finedet/dota", config="v1.5", split=split, offset=offset, length=length)
    if refresh:
        params["v"] = time.time_ns()
    url = f"https://datasets-server.huggingface.co/rows?{urlencode(params)}"
    rows = json.loads(http_get(url))["rows"]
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


def collect(root, split, workers, min_side=(3840, 2160)):
    with ThreadPoolExecutor(workers) as pool:
        pages = pool.map(lambda off: fetch_page(root, split, off), range(0, SPLITS[split], 50))
        records = []
        for page in pages:
            for raw in page:
                row = raw["row"]
                w, h = row["width"], row["height"]
                four_k = max(w, h) >= 3840 and min(w, h) >= 2160
                if min_side and not four_k:
                    continue
                obj = row["objects"]
                boxes = [b for c, b, d in zip(obj["category"], obj["bbox"], obj["difficult"]) if c == 10 and not d]
                records.append({"id": raw["row_idx"], "width": w, "height": h, "boxes": boxes, "four_k": four_k,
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
    for attempt in range(3):
        if attempt or expires <= time.time() + 120:
            fresh, = get_rows(split, row["id"], 1, refresh=True)
            url = fresh["row"]["image"]["src"]
        try:
            http_get(url, tmp, timeout=1200)
        except (urllib.error.HTTPError, OSError):
            continue  # expired signed URL or a dropped stream: refresh and resume
        if valid_rgb(tmp, row):
            tmp.replace(path)
            return
        tmp.unlink(missing_ok=True)  # the stream decoded incorrectly: start clean
    raise RuntimeError(f"Failed to retrieve a valid native JPEG for {split} row {row['id']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--metadata-only", action="store_true")
    p.add_argument("--split", choices=SPLITS, nargs="+", default=list(SPLITS))
    p.add_argument("--cache", type=Path)
    p.add_argument("--protocol", choices=("pilot", "full"), default="pilot")
    p.add_argument("--canvas", default="3840x2160", help="full protocol: pre-rendered canvas W x H")
    # --metadata-only with --protocol full still writes the original JPEGs (they come with the parquet rows)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--split-seed", type=int, default=0)
    args = p.parse_args()
    cache = args.cache or args.dest / "rows"
    cache.mkdir(parents=True, exist_ok=True)
    args.dest.mkdir(parents=True, exist_ok=True)
    for split in args.split:
        # A resumed acquisition and a second CLI invocation can share a staging directory.
        with (args.dest / f".prepare_{split}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            (prepare_full if args.protocol == "full" else prepare_split)(args, cache, split)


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


def render(row, images, canvas_dir, width, height):
    from saccadevit.data.dota import letterbox

    dest = canvas_dir / f"{row['id']}.npy"
    if dest.is_file():
        return
    with Image.open(images / f"{row['id']}.jpg") as im:
        canvas = np.asarray(letterbox(im, width, height)[0])
    tmp = dest.with_suffix(".tmp.npy")
    np.save(tmp, canvas)
    tmp.replace(dest)


def hub_records(dest, split, images):
    """Rows of the pinned parquet shards in order; writes each original JPEG to images/<id>.jpg."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    shards = sorted(f for f in HfApi().list_repo_files("finedet/dota", repo_type="dataset", revision=REV)
                    if f.startswith(f"v1.5/{split}-") and f.endswith(".parquet"))
    records, idx = [], 0
    for shard in shards:
        path = hf_hub_download("finedet/dota", shard, repo_type="dataset", revision=REV, local_dir=dest / "hub")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
            for row in batch.to_pylist():
                w, h, obj = row["width"], row["height"], row["objects"]
                boxes = [list(b) for c, b, d in zip(obj["category"], obj["bbox"], obj["difficult"]) if c == 10 and not d]
                hard = [list(b) for c, b, d in zip(obj["category"], obj["bbox"], obj["difficult"]) if c == 10 and d]
                records.append({"id": idx, "width": w, "height": h, "boxes": boxes, "difficult_boxes": hard,
                                "four_k": max(w, h) >= 3840 and min(w, h) >= 2160,
                                "difficult_only": 10 in obj["category"] and not boxes})
                jpg = images / f"{idx}.jpg"
                if not valid_rgb(jpg, records[-1]):
                    jpg.write_bytes(row["image"]["bytes"])
                idx += 1
    if idx != SPLITS[split]:
        raise ValueError(f"{split}: expected {SPLITS[split]} rows, found {idx}")
    return records


def prepare_full(args, cache, split):
    source = "val" if split == "validation" else split
    images = args.dest / "images" / source
    images.mkdir(parents=True, exist_ok=True)
    records = hub_records(args.dest, split, images)
    manifest(args.dest / f"native_{source}.json", records)
    eligible = [dict(r, source_split=source) for r in records if not r["difficult_only"]]
    if split == "train":
        rng = random.Random(args.split_seed)
        held = set()
        for label in (True, False):
            ids = sorted(r["id"] for r in eligible if bool(r["boxes"]) == label)
            held |= set(rng.sample(ids, round(args.val_frac * len(ids))))
        cohorts = {"train": [r for r in eligible if r["id"] not in held], "val": [r for r in eligible if r["id"] in held]}
    else:
        cohorts = {"test": eligible}
    for name, rows in cohorts.items():
        print(f"{name} ({source}): scenes={len(rows)} positive={sum(bool(r['boxes']) for r in rows)} "
              f"4K-tier={sum(r['four_k'] for r in rows)}", flush=True)
    if not args.metadata_only:
        width, height = (int(v) for v in args.canvas.split("x"))
        canvas_dir = args.dest / "canvas" / args.canvas / source
        canvas_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(lambda row: render(row, images, canvas_dir, width, height), eligible))
    for name, rows in cohorts.items():
        manifest(args.dest / f"{name}.json", rows)
    split_info = args.dest / "split.json"
    info = json.loads(split_info.read_text()) if split_info.is_file() else {}
    info.update({"revision": REV, "val_frac": args.val_frac, "split_seed": args.split_seed, "canvas": args.canvas,
                 **{name: [r["id"] for r in rows] for name, rows in cohorts.items()}})
    atomic_json(split_info, info)


if __name__ == "__main__":
    main()
