"""Native-image DOTA-v1.5 oracle coverage. Each non-difficult small vehicle gets its own fixation."""

import json
from pathlib import Path

import numpy as np
import torch

from ..models.glimpse import action_boxes
from .fixations import coverage


def run(cfg, split):
    rows = json.loads((Path(cfg.data.root) / f"native_{split}.json").read_text())
    targets = [r for r in rows if r["boxes"]]
    inst = sum(len(r["boxes"]) for r in targets)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = {"split": split, "native_scenes": len(rows), "positive_scenes": len(targets), "vehicles": inst,
           "difficult_only_scenes": sum(r["difficult_only"] for r in rows), "rows": []}
    table = [f"# DOTA v1.5 · native 4K · {split}", "",
             f"{len(rows)} scenes, {len(targets)} with {inst} non-difficult small vehicles. Each instance supplies its own oracle centre.",
             "", "| Crop (px) | Grid | Vehicle hits / vehicles | Hit (%) | Mean scene hit (%) |",
             "|---:|---:|---:|---:|---:|"]
    paired = []
    bootstrap = np.random.default_rng(0).integers(len(targets), size=(10000, len(targets)))
    for side in cfg.model.scales:
        per_grid = {}
        for grid in [None, 14, 28]:
            hits, means = 0, []
            for r in targets:
                wh = torch.tensor([r["width"], r["height"]])
                xywh = torch.tensor(r["boxes"])
                top_left = xywh[:, :2] / wh
                bottom_right = (xywh[:, :2] + xywh[:, 2:]) / wh
                target = torch.cat([top_left, bottom_right], 1)
                center = (top_left + bottom_right) / 2
                g = grid or 14
                cell_xy = (center * g).long().clamp(0, g - 1)
                cell = cell_xy[:, 1] * g + cell_xy[:, 0]
                crop = action_boxes(cell, (side / wh)[None, :], g, None if grid else center)
                hit = coverage(crop, target[:, None]).squeeze(1) >= 0.5
                hits += int(hit.sum())
                means.append(float(hit.float().mean()))
            per_grid[grid] = np.array(means)
            scene_mean = float(np.mean(means))
            res["rows"].append(dict(side_px=side, grid=grid, hits=hits, instance_hit=hits / inst, scene_hit=scene_mean))
            table.append(f"| {side} | {grid or 'continuous'} | {hits}/{inst} | {100*hits/inst:.2f} | {100*scene_mean:.2f} |")
        difference = per_grid[28] - per_grid[14]
        lower, upper = np.percentile(difference[bootstrap].mean(1), [2.5, 97.5])
        paired.append(dict(side_px=side, difference=float(difference.mean()), low=float(lower), high=float(upper)))
    res["scene_paired_28_minus_14"] = paired
    table += ["", "| Crop (px) | 28-grid − 14-grid mean scene hit (pp) | Paired 95% interval (pp) |",
              "|---:|---:|---:|"]
    for row in paired:
        table.append(f"| {row['side_px']} | {100*row['difference']:.2f} | [{100*row['low']:.2f}, {100*row['high']:.2f}] |")
    table += ["", "Intervals resample the positive scenes in pairs (10,000 bootstrap draws, seed 0).",
              "", "A hit covers ≥50% of the visible axis-aligned bounding box. Scene means weight each positive image equally."]
    (out / f"dota_geometry_{split}.json").write_text(json.dumps(res, indent=2))
    (out / f"dota_geometry_{split}.md").write_text("\n".join(table) + "\n")
    print("\n".join(table))
