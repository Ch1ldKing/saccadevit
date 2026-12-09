"""One loss per training stage. Each returns (loss, logs)."""

import random

import torch
import torch.nn.functional as F

from ..models.glimpse import action_boxes


def _ce(logits, y, cfg):
    return F.cross_entropy(logits, y, label_smoothing=cfg.train.label_smoothing)


def loss_full(model, batch, cfg):
    """Stage 0 (B0) and B4: plain classification on the whole image."""
    logits = model(batch["image"])
    return _ce(logits, batch["label"], cfg), {"acc": (logits.argmax(-1) == batch["label"]).float().mean()}


def loss_stage_a(model, batch, cfg):
    """M3 + M4 with teacher fixations (gt / random / full view), random K and keep ratio
    so one checkpoint serves every budget (DESIGN.md fixes #4, #6)."""
    k = random.randint(1, cfg.model.k_max)
    rho = random.uniform(*cfg.train.keep_ratio_range)
    y = batch["label"]
    r = model(batch["image"], k=k, keep_ratio=rho, policy="mix", box=batch["box"], parts=batch["parts"])
    looks = torch.stack([_ce(l, y, cfg) for l in r.logits[1:]]).mean()
    loss = looks + cfg.train.coarse_weight * _ce(r.logits[0], y, cfg) + cfg.train.select_weight * r.aux
    return loss, {"ce_looks": looks, "select_kl": r.aux, "acc": (r.logits[-1].argmax(-1) == y).float().mean()}


def coverage_gain(model, r, targets, scale_index, image_hw):
    """Per-look gain in the best fraction of any target box inside the crops so far (T, B).
    The soft form of the evaluation's cumulative any-hit; zero on frames without targets.
    scale_index=None scores the crops actually taken, an index scores that crop size at the chosen cell."""
    boxes = r.boxes
    if scale_index is not None:
        h, w = image_hw
        px = float(model.scales_px[scale_index])
        side = r.boxes.new_tensor([px / w, px / h]).expand(r.cells.shape[1], 2)
        boxes = torch.stack([action_boxes(c, side, model.grid) for c in r.cells])
    size = (torch.minimum(boxes[:, :, None, 2:], targets[None, :, :, 2:])
            - torch.maximum(boxes[:, :, None, :2], targets[None, :, :, :2])).clamp_min(0).prod(-1)
    area = (targets[..., 2:] - targets[..., :2]).clamp_min(0).prod(-1)
    best = (size / area.clamp_min(1e-12)).amax(-1).cummax(0).values  # (T, B)
    return best - torch.cat([best.new_zeros(1, best.shape[1]), best[:-1]])


def loss_stage_b(model, batch, cfg):
    """REINFORCE with a self-reward: r_t = log p_t(y) - log p_{t-1}(y) - lambda * tokens_t / N
    (+ beta * coverage gain when train.coverage_weight > 0; uses the box labels).
    A per-step batch-mean baseline; CE keeps M3/M4 calibrated if they train."""
    t = cfg.train
    rho = random.uniform(*t.keep_ratio_range)
    y = batch["label"]
    beta = t.get("coverage_weight", 0.0)
    r = model(batch["image"], keep_ratio=rho, policy="learned", greedy=False, return_boxes=beta > 0)
    logp_y = r.logits.log_softmax(-1).gather(-1, y[None, :, None].expand(len(r.logits), -1, 1)).squeeze(-1)
    n = model.backbone.num_patches
    cost = torch.tensor(r.tokens, device=y.device, dtype=torch.float)[:, None] / n
    reward = (logp_y[1:] - logp_y[:-1]).detach() - t.cost_weight * cost  # (T, B)
    logs = {}
    if beta > 0:
        gain = coverage_gain(model, r, batch.get("all_boxes", batch["box"][:, None]).float(), t.get("coverage_scale"), batch["image"].shape[-2:])
        reward = reward + beta * gain
        logs["cover"] = gain.sum(0)[y == 1].mean() if (y == 1).any() else gain.new_zeros(())
    ret = reward.flip(0).cumsum(0).flip(0)
    adv = (ret - ret.mean(1, keepdim=True)) / (ret.std(1, keepdim=True) + 1e-6)
    pg = -(adv * r.logp).mean()
    ent = r.entropy.mean()
    ce = torch.stack([_ce(l, y, cfg) for l in r.logits[1:]]).mean()
    loss = pg - t.entropy_weight * ent + t.ce_weight * ce + t.select_weight * r.aux
    return loss, {"pg": pg, "ent": ent, "ret": ret[0].mean(), "acc": (r.logits[-1].argmax(-1) == y).float().mean(), **logs}


LOSSES = {"full": loss_full, "a": loss_stage_a, "b": loss_stage_b}
