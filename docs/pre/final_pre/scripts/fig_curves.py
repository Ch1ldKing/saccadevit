"""Training curves from the runs' metrics.jsonl files (written by src/saccadevit/engine/train.py).

The logs live on the training servers under output/<experiment>/seed<k>/metrics.jsonl; copy that tree
(only the metrics.jsonl files are needed) into a local folder and pass it:

    python scripts/fig_curves.py <folder that contains the experiment directories>

Each record is {"epoch", "val_acc", "time", "loss", "acc", ...}; Stage A adds "ce_looks", Stage B adds
"pg", "ent" (policy entropy) and "ret" (return, log p_K(y) - log p_0(y)). Seeds are averaged."""
import json
import sys
from pathlib import Path

import numpy as np

from style import ACCENT, GREY, NAVY, fig_pt, save

RUNS = {"Stage 0 · B0-224": "b0_full", "Stage A": "stage_a", "Stage B · ours": "b5_ours"}
COLORS = {"Stage 0 · B0-224": NAVY, "Stage A": GREY, "Stage B · ours": ACCENT}


def load(root, exp, key):
    curves = []
    for f in sorted((root / exp).glob("seed*/metrics.jsonl")):
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        rows = {r["epoch"]: r for r in rows}                    # a resumed run appends; keep the last record per epoch
        curves.append([rows[e].get(key) for e in sorted(rows)])
    curves = [c for c in curves if c and None not in c]
    if not curves:
        return None
    n = min(map(len, curves))
    return np.array([c[:n] for c in curves], dtype=float)


def main(root, prefix=""):
    fig = fig_pt(852, 220)
    panels = [("Validation top-1 (%)", "val_acc", RUNS), ("Training loss", "loss", RUNS),
              ("Stage B return  log p_K(y) − log p_0(y)", "ret", {"Stage B · ours": "b5_ours"}),
              ("Stage B policy entropy", "ent", {"Stage B · ours": "b5_ours"})]
    for j, (title, key, runs) in enumerate(panels):
        ax = fig.add_axes([0.05 + j * 0.245, 0.2, 0.19, 0.64])
        for name, exp in runs.items():
            a = load(root, prefix + exp, key)
            if a is None:
                continue
            a = a * 100 if key == "val_acc" and a.max() <= 1 else a
            x = np.arange(1, a.shape[1] + 1)
            ax.plot(x, a.mean(0), color=COLORS[name], lw=1.4, label=name)
            if a.shape[0] > 1:
                ax.fill_between(x, a.min(0), a.max(0), color=COLORS[name], alpha=0.15, lw=0)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Epoch")
        ax.yaxis.grid(True); ax.set_axisbelow(True)
        if j == 0:
            ax.legend(loc="lower right", fontsize=7.5)
    save(fig, f"training_curves{'_' + prefix.strip('-') if prefix else ''}.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "")
