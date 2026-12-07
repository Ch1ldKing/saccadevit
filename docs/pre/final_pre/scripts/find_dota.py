"""List DOTA-v1.5 validation scenes >= 3840x2160 with non-difficult small vehicles (category 10)."""
import json, subprocess, sys
from urllib.parse import urlencode
out = []
for off in range(0, 458, 50):
    n = min(50, 458 - off)
    url = "https://datasets-server.huggingface.co/rows?" + urlencode(dict(dataset="finedet/dota", config="v1.5", split="validation", offset=off, length=n))
    try:
        rows = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--max-time", "120", url]))["rows"]
    except Exception as e:
        print("page", off, "failed", e, file=sys.stderr); continue
    for raw in rows:
        r = raw["row"]; w, h = r["width"], r["height"]
        if max(w, h) < 3840 or min(w, h) < 2160: continue
        o = r["objects"]
        boxes = [b for c, b, d in zip(o["category"], o["bbox"], o["difficult"]) if c == 10 and not d]
        if boxes:
            out.append(dict(idx=raw["row_idx"], w=w, h=h, n=len(boxes), src=r["image"]["src"], boxes=boxes,
                            keys=[k for k in r.keys()]))
json.dump(out, open(sys.argv[1], "w"))
for s in sorted(out, key=lambda s: s["n"]):
    print(s["idx"], s["w"], s["h"], s["n"], s["boxes"][0])
