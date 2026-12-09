"""Recover crop coordinates for selected full-DOTA predictions using the frozen checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from saccadevit.config import load_config
from saccadevit.data.dota import DOTA
from saccadevit.engine.fixations import coverage
from saccadevit.models import build_model

CASES = [(100, 0), (152, 0), (430, 1), (232, 0)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("output/hw02_full"))
    parser.add_argument("--images", type=Path, required=True, help="Directory containing images/val")
    parser.add_argument("--dest", type=Path, default=Path("docs/results_review/dota_examples.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    dataset = DOTA(args.archive / "input/datasets/dota_full", "test", 2160, None, None, image_width=3840)
    dataset.images = args.images / "val"
    out = args.archive / "output"
    by_id = {r["id"]: i for i, r in enumerate(dataset.rows)}
    results = []
    for ident, seed in CASES:
        row = dataset.rows[by_id[ident]]
        sample = dataset[by_id[ident]]
        image = sample["image"].unsqueeze(0)
        jpg = dataset.images / f"{ident}.jpg"
        with Image.open(jpg) as im:
            assert im.size == (row["width"], row["height"])
        result = {k: row[k] for k in ("id", "width", "height", "four_k")}
        result.update(seed=seed, label=sample["label"], jpeg_sha256=hashlib.sha256(jpg.read_bytes()).hexdigest(),
                      truth=sample["all_boxes"][sample["all_boxes"][:, 2] > 0].tolist(), models={})
        for gamma in (0, 2):
            name = "policy_budget_tiled_cov2" if gamma else "policy_budget_tiled"
            cfg = load_config(f"configs/exp/dotafull/{name}.yaml", [f"seed={seed}"])
            ckpt = out / Path(cfg.eval.ckpt).relative_to("output")
            run = out / f"dotafull-{name}/seed{seed}"
            metadata = json.loads((run / "policy_budget.json").read_text())
            assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == metadata["checkpoint_sha256"]
            model = build_model(cfg.model).eval()
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["model"])
            with np.load(run / "policy_budget.npz") as archived, torch.inference_mode():
                idx = np.flatnonzero(archived["image_id"] == ident).item()
                for policy in (("learned", "saliency") if gamma else ("learned",)):
                    rollout = model(image, k=3, greedy=True, keep_ratio=0.5, scale_index=1,
                                    policy=policy, return_boxes=True)
                    boxes = rollout.boxes[:, 0]
                    fractions = coverage(boxes, sample["all_boxes"].repeat(3, 1, 1)).amax(1)
                    score = rollout.logits[1:, 0].softmax(-1)[:, 1]
                    orig = archived[policy][:, idx]
                    np.testing.assert_array_equal((fractions.cummax(0).values >= 0.5).numpy(), orig[:, 1].astype(bool))
                    np.testing.assert_allclose(score.numpy(), orig[:, 0], atol=0.002, rtol=0)
                    result["models"][f"{policy}_{gamma}"] = dict(boxes=boxes.tolist(), scores=orig[:, 0].tolist(),
                                                                 coverage=fractions.tolist())
        for res in (224, 448):
            with np.load(out / f"dotafull-tome_{res}_long/seed{seed}/paired_test.npz") as a:
                idx = np.flatnonzero(a["id"] == ident).item()
                result["models"][f"b0_{res}"] = float(a["dense_score"][idx])
                result["models"][f"tome_{res}"] = float(a["tome_score"][idx])
        results.append(result)
        print(ident, seed, "validated crop hits and scores", flush=True)
    args.dest.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
