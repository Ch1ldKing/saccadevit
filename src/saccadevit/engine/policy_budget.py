"""Compare learned, saliency and random positions using identical frozen weights and crop budgets."""

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from ..data import build_loader
from ..models import build_model
from .common import device, disable_tf32
from .fixations import average_precision, coverage
from .tracking import Tracker


@torch.inference_mode()
def run(cfg):
    dev = device() if cfg.eval.device == "auto" else torch.device(cfg.eval.device)
    disable_tf32(dev)
    checkpoint = Path(cfg.eval.ckpt)
    model = build_model(cfg.model)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    model.to(dev).eval()
    loader = build_loader(cfg, cfg.eval.split, *model.backbone.norm_stats, batch_size=cfg.eval.batch_size)
    # Preserve independent random trajectories across repeat draws and batch boundaries.
    random_draws = list(cfg.eval.random_seeds)
    arms = [("learned", None), ("saliency", None)] + [("random", seed) for seed in random_draws]
    records = {arm: [] for arm in arms}
    ids, labels = [], []
    for batch in loader:
        image = batch["image"].to(dev)
        ids.extend(batch["image_id"].tolist())
        labels.extend(batch["label"].tolist())
        for policy, seed in arms:
            if seed is not None:
                # DOTA uses fixed sorted image IDs. Batch size 1 keeps draws invariant to evaluation order.
                if len(image) != 1:
                    raise ValueError("Use batch_size=1 for image-keyed random positions")
                torch.manual_seed((int(batch["image_id"][0]) << 20) + seed)
            rollout = model(image, policy=policy, greedy=True, k=cfg.model.k_max,
                            keep_ratio=cfg.eval.keep_ratio, scale_index=cfg.eval.scale_index,
                            return_boxes=True)
            scores = rollout.logits[1:].float().softmax(-1)[..., 1].cpu()
            frac = torch.stack([coverage(box.cpu(), batch["all_boxes"]).amax(1) for box in rollout.boxes])
            hits = frac.cummax(dim=0).values >= 0.5
            records[(policy, seed)].append(torch.stack((scores, hits.float()), dim=-1))
    labels = np.asarray(labels)
    out = Path(cfg.out_dir)
    out.mkdir(exist_ok=True, parents=True)
    OmegaConf.save(cfg, out / "config.yaml")
    saved = {"image_id": np.asarray(ids), "label": labels}
    report = []
    for (policy, seed), batches in records.items():
        rows = torch.cat(batches, dim=1).numpy()
        name = policy if seed is None else f"{policy}_{seed}"
        saved[name] = rows
        for k, values in enumerate(rows, start=1):
            score, hit = values.T
            report.append(dict(policy=policy, draw_seed=seed, k=k,
                               ap=average_precision(labels, score),
                               accuracy=float(((score > 0.5) == labels).mean()),
                               any_hit=float(hit[labels == 1].mean())))
    np.savez_compressed(out / "policy_budget.npz", **saved)
    info = dict(device=str(dev), hardware=torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.machine(),
                precision="fp32", tf32=False, torch=str(torch.__version__), checkpoint=cfg.eval.ckpt,
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                width=cfg.data.image_width, height=cfg.data.img_size, grid=model.grid,
                crop_px=cfg.model.scales[cfg.eval.scale_index], keep_ratio=cfg.eval.keep_ratio,
                split=cfg.eval.split, n=len(ids), positives=int(labels.sum()), results=report)
    (out / "policy_budget.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    tracker = Tracker(cfg, "policy-budget")
    for r in report:
        name = r["policy"] if r["draw_seed"] is None else f"random_{r['draw_seed']}"
        tracker.log({f"{name}/ap": r["ap"], f"{name}/accuracy": r["accuracy"], f"{name}/any_hit": r["any_hit"]}, step=r["k"])
        if r["k"] == cfg.model.k_max and r["policy"] != "random":
            tracker.result({f"{cfg.eval.split}_{name}_K{r['k']}_ap": r["ap"], f"{cfg.eval.split}_{name}_K{r['k']}_any_hit": r["any_hit"]})
    tracker.finish()
    print(out / "policy_budget.json")
