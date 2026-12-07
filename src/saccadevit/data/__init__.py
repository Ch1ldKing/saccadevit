import numpy as np
from torch.utils.data import DataLoader, Subset

from .canvas import Canvas
from .cifar import CIFAR
from .cub import CUB
from .dota import DOTA
from .seadronessee import SeaDronesSee

DATASETS = {"cub": CUB, "cifar100": CIFAR, "canvas": Canvas, "seadronessee": SeaDronesSee, "dota4k": DOTA}


def build_dataset(cfg, split: str, mean, std):
    d = cfg.data
    extra = {"target_px": d.target_px} if d.get("target_px") else {}
    if d.get("image_width") is not None:
        extra["image_width"] = d.image_width
    ds = DATASETS[d.dataset](d.root, split, d.img_size, mean, std, val_frac=d.val_frac, **extra)
    limit = d.get("train_limit", d.get("sample_limit")) if split == "train" else d.get("sample_limit")
    if limit is not None:
        if limit <= 0:
            raise ValueError("sample_limit must be positive")
        if limit < len(ds):
            rows = np.sort(np.random.default_rng(0).choice(len(ds), limit, replace=False))
            return Subset(ds, rows.tolist())
    return ds


def build_loader(cfg, split: str, mean, std, batch_size: int | None = None):
    ds = build_dataset(cfg, split, mean, std)
    train = split == "train"
    return DataLoader(
        ds,
        batch_size=batch_size or cfg.data.batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        persistent_workers=cfg.data.num_workers > 0,
    )
