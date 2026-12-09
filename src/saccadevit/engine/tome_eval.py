"""Off-the-shelf ToMe applied to a frozen DOTA classifier, paired with its dense forward."""

import copy
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import timm
import torch
from omegaconf import OmegaConf

from ..data import build_loader
from ..models import build_model
from .common import disable_tf32
from .fixations import average_precision
from .tracking import Tracker


def measure(vit, x):
    """Capture actual attention/MLP inputs, excluding the protected CLS token."""
    attention, mlp = [], []
    hooks = []
    for block in vit.blocks:
        hooks.append(block.attn.register_forward_pre_hook(lambda _, args: attention.append(args[0].shape[1]-1)))
        hooks.append(block.mlp.register_forward_pre_hook(lambda _, args: mlp.append(args[0].shape[1]-1)))
    try:
        logits = vit(x)
    finally:
        for hook in hooks:
            hook.remove()
    return logits, {"attention": attention, "mlp": mlp}


def patch_vit(vit, revision):
    import tome  # optional dependency installed by make setup_tome

    # Same upstream source may be installed from Git or its commit-specific source archive.
    # Verify the routines actually executed by the patch in either installation.
    expected_revision = "af95e4b1befa172dadccd8c81e223b10090f9579"
    sources = {"merge.py": "eb74b0de74329e991b49d7e2cd0c494b924eb245b8d51f9948dacc8ed8c14e2e",
               "patch/timm.py": "a26a57a6c4326793e3ad1fc3ffe9a7ea5297f8b8d1a641ac13a719d922202837",
               "utils.py": "9f32a1fa06743c822f60f7d130807202b56475c2121f08850aed5a9dc9b9dfce"}
    package = Path(tome.__file__).parent
    if revision != expected_revision or any(hashlib.sha256((package / f).read_bytes()).hexdigest() != h
                                                 for f, h in sources.items()):
        raise ValueError("Install the pinned upstream revision with make setup_tome")
    tome.patch.timm(vit, trace_source=False, prop_attn=True)


@torch.inference_mode()
def run(cfg):
    revision = cfg.eval.tome_revision
    dev = torch.device(cfg.eval.device)
    disable_tf32(dev)
    if dev.type == "cpu":
        torch.set_num_threads(cfg.eval.cpu_threads)
    model = build_model(cfg.model).to(dev).eval()
    path = Path(cfg.eval.ckpt)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"], strict=True)
    bb = model.backbone
    merged = copy.deepcopy(bb.vit)
    patch_vit(merged, revision)
    loader = build_loader(cfg, cfg.eval.split, *bb.norm_stats, batch_size=cfg.eval.batch_size)
    ids, labels, dense_logits, tome_logits = [], [], [], []
    observed = {}
    parity = 0.
    for batch in loader:
        # Both calls receive the very same tensor, using FullViT's loaded preprocessing.
        raw = batch["image"].to(dev)
        x = bb.preview(raw if model.compact_input else bb.prep(raw), model.res)
        reference = bb.vit(x)
        # r=0 exercises the upstream patch, including its explicit attention implementation.
        merged.r = 0
        parity = max(parity, (reference-merged(x)).abs().max().item())
        merged.r = cfg.eval.tome_r
        if not observed:
            _, observed["dense"] = measure(bb.vit, x)
            reduced, observed["tome"] = measure(merged, x)
        else:
            reduced = merged(x)
        ids.append(batch["image_id"].numpy())
        labels.append(batch["label"].numpy())
        dense_logits.append(reference.cpu())
        tome_logits.append(reduced.cpu())
    if parity > 2e-4:
        raise RuntimeError(f"The unmerged upstream patch changed the classifier: max logit deviation {parity}")
    y = np.concatenate(labels)
    data = {"id": np.concatenate(ids), "label": y}
    metrics = {}
    for name, values in (("dense", dense_logits), ("tome", tome_logits)):
        logits = torch.cat(values)
        score = logits.softmax(1)[:, 1].numpy()
        pred = logits.argmax(1).numpy()
        data.update({f"{name}_score": score, f"{name}_pred": pred})
        metrics[name] = {"ap": average_precision(y, score), "accuracy": float((pred == y).mean()),
                         "attention_tokens": observed[name]["attention"], "mlp_tokens": observed[name]["mlp"]}
    summary = {"dataset": cfg.data.dataset, "split": cfg.eval.split, "n": len(y), "positive": int(y.sum()),
               "resolution": model.res, "r": cfg.eval.tome_r, "seed": cfg.seed, "device": str(dev), "dtype": "float32", "tf32": False,
               "hardware": torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.machine(),
               "timm": timm.__version__, "torch": str(torch.__version__), "tome_commit": revision, "checkpoint": str(path),
               "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "r0_max_logit_delta": parity,
               "metrics": metrics}
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"paired_{cfg.eval.split}.npz", **data)
    (out / f"paired_{cfg.eval.split}.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    OmegaConf.save(cfg, out / "config.yaml")
    tracker = Tracker(cfg, "tome")
    tracker.result({f"{cfg.eval.split}_{name}_{k}": metrics[name][k] for name in metrics for k in ("ap", "accuracy")})
    tracker.finish()
    print(json.dumps(summary, indent=2))
