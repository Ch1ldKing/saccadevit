"""Snapshot the full-scale DOTA training curves from the public SwanLab project into data/dota_swanlab.json.

    python scripts/fetch_swanlab.py

Project: https://swanlab.cn/@Ch1ldKing/saccadevit (view 0s94qc). Only the per-epoch training metrics of the
`dotafull-*/seed*/train` runs are kept: {run: {metric: [value per epoch]}}."""
import json
import urllib.error
import urllib.request
from pathlib import Path

API = "https://swanlab.cn/api"
VIEW = f"{API}/views/Ch1ldKing/saccadevit/0s94qc/experiments"
PROJECT = "i4gtskpwcppv5tgjvk0ji"
KEYS = ["epoch/val_ap", "epoch/acc", "epoch/loss", "epoch/ent", "epoch/cover"]
OUT = Path(__file__).resolve().parents[1] / "data" / "dota_swanlab.json"


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json",
                                                                              "user-agent": "deck-figures"})
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read()
    return json.loads(body) if body.strip() else []      # a metric the run never logged comes back empty


runs = [e for e in post(VIEW, {}) if e["job"] == "train"]
data = {}
for e in runs:                                   # one request per metric: a metric a run never logged fails the whole batch
    run = e["name"].removeprefix("dotafull-").removesuffix("/train")
    for k in KEYS:
        try:
            got = post(f"{API}/house/metrics/scalar", dict(projectId=PROJECT, columns=[
                dict(experimentId=e["cuid"], key=k, rootProId=PROJECT, rootExpId=e["cuid"])]))
        except urllib.error.HTTPError:
            continue
        for c in got:
            data.setdefault(run, {})[k.split("/")[1]] = [m["data"] for m in sorted(c["metrics"], key=lambda m: m["index"])]
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(dict(sorted(data.items())), indent=1))
print(f"{len(data)} runs -> {OUT}")
