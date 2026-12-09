"""Eager model timing of DOTA baselines and fixation policies on the same four device-resident scenes."""

import copy
import hashlib
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import timm
import torch
from omegaconf import OmegaConf

from ..config import load_config
from ..data import build_dataset
from ..models import build_model
from .common import disable_tf32
from .tome_eval import patch_vit


def load_checkpoint(cfg, dev):
    path = Path(cfg.eval.ckpt)
    model = build_model(cfg.model)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"], strict=True)
    return model.to(dev).eval(), hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def run(cfg):
    dev = torch.device(cfg.eval.device)
    if dev.type == "cpu":
        torch.set_num_threads(cfg.eval.cpu_threads)
    disable_tf32(dev)
    n = 4
    if cfg.eval.warmup < 1 or cfg.eval.iters < n or cfg.eval.iters % n:
        raise ValueError("Use positive warmup and a measured iteration count divisible by four")
    b5, b5_sha = load_checkpoint(cfg, dev)
    ds = build_dataset(cfg, cfg.eval.split, *b5.backbone.norm_stats)
    if len(ds) < n:
        raise ValueError("Four validation scenes are required")
    rows = [ds[int(i)] for i in np.linspace(0, len(ds)-1, n, dtype=int)]
    images = [row["image"].unsqueeze(0).to(dev) for row in rows]
    if any(x.dtype != torch.uint8 or x.shape != (1, 3, 2160, 3840) for x in images):
        raise ValueError("DOTA 4K runtime requires batch-one 3840×2160 uint8 canvases")

    batch_size = cfg.eval.latency_batch
    if batch_size not in (1, 4):
        raise ValueError("Use a batch of one or all four scenes")
    if batch_size == 4:
        images = [torch.cat(images, dim=0)]

    arms, checkpoints = {}, {"B5": b5_sha}
    merge_counts = {}
    family = Path("configs/exp") / cfg.eval.get("runtime_dir", "dota4k")
    for res, name in zip((224, 448), cfg.eval.get("runtime_baselines", ["tome_224", "tome_448"])):
        baseline = load_config(family / f"{name}.yaml", [f"seed={cfg.seed}"])
        full, sha = load_checkpoint(baseline, dev)
        merged = copy.deepcopy(full)
        patch_vit(merged.backbone.vit, baseline.eval.tome_revision)
        merged.backbone.vit.r = baseline.eval.tome_r
        arms[f"B0-{res}"] = full
        arms[f"ToMe-{res}"] = merged
        checkpoints[f"B0-{res}"] = sha
        merge_counts[f"ToMe-{res}"] = baseline.eval.tome_r
    for policy, k in [("learned", 1), ("learned", 3), ("saliency", 2)]:
        arms[f"{policy}-K{k}"] = partial(b5, k=k, policy=policy, greedy=True,
                                         keep_ratio=cfg.eval.keep_ratio, scale_index=cfg.eval.scale_index)
    tiled_cfg = load_config(family / "policy_budget_tiled.yaml", [f"seed={cfg.seed}"])
    tiled, tiled_sha = load_checkpoint(tiled_cfg, dev)
    if tiled_sha != b5_sha:
        raise ValueError("The two proposal grids must share the same B5 checkpoint")
    for policy, k in [("learned", 1), ("learned", 3), ("saliency", 3)]:
        arms[f"tiled-{policy}-K{k}"] = partial(tiled, k=k, policy=policy, greedy=True,
                                              keep_ratio=cfg.eval.keep_ratio, scale_index=cfg.eval.scale_index)
    for name in cfg.eval.get("extra_tiled", []):  # other tiled checkpoints, e.g. a different Stage-B reward
        extra_cfg = load_config(family / f"{name}.yaml", [f"seed={cfg.seed}"])
        extra, checkpoints[name] = load_checkpoint(extra_cfg, dev)
        for k in (1, 3):
            arms[f"{name}-learned-K{k}"] = partial(extra, k=k, policy="learned", greedy=True,
                                                  keep_ratio=cfg.eval.keep_ratio, scale_index=cfg.eval.scale_index)
    # Rotate which arm runs first to distribute thermal and dispatch order effects.
    # Each arm receives the same input sequence. Warmup includes all CUDA lazy initialisations.
    names = list(arms)
    samples = {name: [] for name in names}
    for step in range(-cfg.eval.warmup, cfg.eval.iters):
        offset = step % len(names)
        image = images[step % len(images)]
        for name in names[offset:] + names[:offset]:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            start = time.perf_counter_ns()
            arms[name](image)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            if step >= 0:
                samples[name].append((time.perf_counter_ns() - start) / 1e6)
    metrics = {key: dict(p50_ms=float(np.percentile(values, 50)), p95_ms=float(np.percentile(values, 95)),
                         images_per_second=batch_size * 1e3 / float(np.median(values)),
                         samples_ms=values) for key, values in samples.items()}
    summary = {"split": cfg.eval.split, "device": str(dev), "hardware": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
               "dtype": "fp32", "batch": batch_size, "tf32": False, "graph": False, "cuda": torch.version.cuda,
               "torch": str(torch.__version__), "timm": timm.__version__, "image_ids": [r["image_id"] for r in rows],
               "size_hw": list(images[0].shape[-2:]), "warmup": cfg.eval.warmup, "iters": cfg.eval.iters,
               "checkpoint_sha256": checkpoints, "tome_r": merge_counts, "tome_revision": baseline.eval.tome_revision,
               "crop_px": cfg.model.scales[cfg.eval.scale_index], "keep_ratio": cfg.eval.keep_ratio,
               "scale_index": cfg.eval.scale_index, "local_tokens_per_look": round((b5.backbone.num_patches*cfg.eval.keep_ratio)**0.5)**2,
               "scope": "Device-resident uint8 input through complete eager model forward; host wall time synchronized around each call.",
               "metrics": metrics}
    out = Path(cfg.out_dir)
    out.mkdir(exist_ok=True, parents=True)
    OmegaConf.save(cfg, out / "config.yaml")
    path = out / f"runtime_{dev.type}.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(path)
    return summary
