"""Fetch a handful of CUB-200-2011 test images (with boxes) through the HF dataset viewer."""
import json, subprocess, sys
from urllib.parse import urlencode
ds = "bentrevett/caltech-ucsd-birds-200-2011"
got = []
for off in [int(a) for a in sys.argv[1:]]:
    url = "https://datasets-server.huggingface.co/rows?" + urlencode(dict(dataset=ds, config="default", split="test", offset=off, length=3))
    d = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--max-time", "90", url]))
    if not got: print([(f["name"], str(f["type"])[:60]) for f in d["features"]], d.get("num_rows_total"))
    for raw in d["rows"]:
        r = raw["row"]; i = raw["row_idx"]
        img = r["image"]
        fn = f"assets/web/cub_{i}.jpg"
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "90", "-o", fn, img["src"]], check=False)
        meta = {k: v for k, v in r.items() if k != "image"}; meta.update(w=img["width"], h=img["height"])
        json.dump(meta, open(f"assets/web/cub_{i}.json", "w")); got.append((i, meta))
        print(i, meta)
