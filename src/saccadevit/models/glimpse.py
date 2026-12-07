"""M3 - look (after FocusViT): crop -> translate patches -> offset/location-aware PE -> top-K.

Differences from FocusViT, all deliberate (DESIGN.md fixes #6, #7):
  * the translator is a light strided conv over the crop (one pass, stride 16), not
    ResNet-18 layers per patch window;
  * every patch also carries its absolute location in the full image (`loc_pe`);
  * keep ratio is a call argument, so one model serves many budgets.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from .backbone import VIT_RES, Backbone


def mlp(i: int, h: int, o: int, zero_last: bool = True) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))
    if zero_last:
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    return net


def cell_centers(grid: int, device) -> torch.Tensor:  # (N, 2) xy in [0, 1]
    c = (torch.arange(grid, device=device) + 0.5) / grid
    y, x = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([x.flatten(), y.flatten()], 1)


def action_boxes(cell, side, grid: int, centre=None) -> torch.Tensor:
    """Clamp a crop inside the frame. side is a normalised side (B,) or width/height (B,2)."""
    if centre is None:
        centre = torch.stack([(cell % grid + 0.5) / grid, (cell // grid + 0.5) / grid], 1)
    half = (side / 2).clamp(max=0.5)
    if half.ndim == 1:
        half = half[:, None]
    centre = centre.clamp(half, 1 - half)
    return torch.cat([centre - half, centre + half], 1)


class PerturbedTopK(torch.autograd.Function):
    """Differentiable top-K via perturbed maximisers (Berthet et al. 2020; Cordonnier et al. 2021)."""

    @staticmethod
    def forward(ctx, scores, k: int, samples: int, sigma: float):
        B, N = scores.shape
        noise = torch.randn(B, samples, N, device=scores.device, dtype=scores.dtype)
        idx = (scores[:, None] + sigma * noise).topk(k, dim=-1).indices.sort(dim=-1).values
        onehot = F.one_hot(idx, N).to(scores.dtype)  # (B, S, k, N)
        ctx.save_for_backward(onehot, noise)
        ctx.sigma = sigma
        return onehot.mean(1)  # (B, k, N)

    @staticmethod
    def backward(ctx, grad):
        onehot, noise = ctx.saved_tensors  # d indicators / d scores = E[onehot * noise] / sigma
        a = torch.einsum("bkn,bskn->bs", grad, onehot)
        return torch.einsum("bs,bsm->bm", a, noise) / (onehot.shape[1] * ctx.sigma), None, None, None


class TopK(nn.Module):
    def __init__(self, sigma: float, samples: int):
        super().__init__()
        self.sigma, self.samples = sigma, samples

    def forward(self, x, scores, k: int):
        """-> (kept tokens (B, k, D), keep weight per input token (B, N))."""
        if self.training:
            s = (scores - scores.mean(1, keepdim=True)) / (scores.std(1, keepdim=True) + 1e-6)
            ind = PerturbedTopK.apply(s.float(), k, self.samples, self.sigma).to(x.dtype)
            return ind @ x, ind.sum(1)
        idx = scores.topk(k, dim=1).indices.sort(dim=1).values
        keep = torch.zeros_like(scores).scatter_(1, idx, 1.0)
        return x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1])), keep


@torch.no_grad()
def cls_attention(bb: Backbone, x: torch.Tensor) -> torch.Tensor:
    """Teacher for the scorer: last-block CLS attention (head mean) of the full token set -> (B, N)."""
    h = bb.encode(x, 0, bb.depth - 1)
    blk = bb.vit.blocks[-1]
    a = blk.attn
    B, n, D = h.shape
    qkv = a.qkv(blk.norm1(h)).reshape(B, n, 3, a.num_heads, D // a.num_heads).permute(2, 0, 3, 1, 4)
    q, k = a.q_norm(qkv[0]), a.k_norm(qkv[1])
    att = ((q[:, :, :1] * a.scale) @ k.transpose(-2, -1)).float().softmax(-1).mean(1)[:, 0, 1:]
    return att / att.sum(-1, keepdim=True)


class Translator(nn.Module):
    """Per-patch (dx, dy) in patch units; receptive field ~ a 32x32 window around each patch."""

    def __init__(self, max_shift: float = 0.5, width: int = 32):
        super().__init__()
        w = width
        self.max_shift = max_shift
        self.net = nn.Sequential(
            nn.Conv2d(3, w, 4, 4), nn.GELU(),
            nn.Conv2d(w, w, 3, 2, 1), nn.GELU(),
            nn.Conv2d(w, w, 3, 2, 1), nn.GELU(),
            nn.Conv2d(w, 2, 3, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, crop):  # (B, 2, g, g)
        return torch.tanh(self.net(crop)) * self.max_shift


def shift_patches(crop: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Resample each patch of `crop` displaced by its own offset (patch units)."""
    B, _, S, _ = crop.shape
    g = offset.shape[-1]
    eye = torch.eye(2, 3, device=crop.device, dtype=crop.dtype).expand(B, -1, -1)
    base = F.affine_grid(eye, (B, 3, S, S), align_corners=False)
    shift = F.interpolate(offset, size=S, mode="nearest").permute(0, 2, 3, 1) * (2 / g)
    return F.grid_sample(crop, base + shift, mode="bilinear", padding_mode="border", align_corners=False)


def compact_roi_align(img, box, idx, size):
    """Aligned ROIAlign, sampling_ratio=2, on uint8 inputs. Convert only sampled pixels."""
    h, w = img.shape[-2:]
    centres = (torch.arange(2 * size, device=img.device) + 0.5) / (2 * size)
    x1, y1, x2, y2 = box.float().unbind(1)
    x = ((x1[:, None] + (x2 - x1)[:, None] * centres) * w - 0.5).clamp(0, w - 1)
    y = ((y1[:, None] + (y2 - y1)[:, None] * centres) * h - 0.5).clamp(0, h - 1)
    x0, y0 = x.long(), y.long()
    x1, y1 = (x0 + 1).clamp_max(w - 1), (y0 + 1).clamp_max(h - 1)
    wx, wy = (x - x0)[:, None, :, None], (y - y0)[:, :, None, None]
    hwc = img.permute(0, 2, 3, 1)

    def read(iy, ix):
        return hwc[idx[:, None, None], iy[:, :, None], ix[:, None, :]].float()

    upper = torch.lerp(read(y0, x0), read(y0, x1), wx)
    lower = torch.lerp(read(y1, x0), read(y1, x1), wx)
    samples = torch.lerp(upper, lower, wy).permute(0, 3, 1, 2)
    return F.avg_pool2d(samples, 2)


class Glimpse(nn.Module):
    def __init__(self, dim: int, grid: int, translate: bool, offset_pe: bool, sigma: float, samples: int,
                 distill: bool = False, fuse_rest: bool = False, select: str = "topk"):
        super().__init__()
        self.grid, self.distill, self.fuse_rest, self.select = grid, distill, fuse_rest, select
        self.translator = Translator() if translate else None
        self.offset_pe = mlp(2, 64, dim) if translate and offset_pe else None
        self.loc_pe = mlp(3, 64, dim)
        self.scorer = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
        self.topk = TopK(sigma, samples)
        self._cache = {}

    def _grid_terms(self, bb: Backbone, g: int, device):
        """Position embedding resampled to g x g and the g x g cell centres. Cached at inference (fewer kernels)."""
        key = (g, device, bb.pos_patch.dtype)
        if not self.training and key in self._cache:
            return self._cache[key]
        pos = bb.pos_patch
        if g != self.grid:
            D = pos.shape[-1]
            pos = F.interpolate(pos.reshape(1, self.grid, self.grid, D).permute(0, 3, 1, 2), size=g, mode="bicubic",
                                align_corners=False).permute(0, 2, 3, 1).reshape(1, g * g, D)
        out = (pos, cell_centers(g, device))
        if not self.training:
            self._cache[key] = (pos.detach(), out[1])
        else:
            self._cache.clear()  # weights move during training
        return out

    def forward(self, img, box, keep_ratio: float, bb: Backbone, sec, img_idx=None):
        """img: (B, 3, H, W); box: (M, 4) normalised xyxy of image img_idx (default: box i on image i)
        -> (z (M, D), tokens fed to the ViT, scorer aux loss)."""
        N = self.grid**2
        # resize: render the crop at g x g patches so *all* its tokens fit the budget (foveal-style zoom)
        g = max(1, round((keep_ratio * N) ** 0.5)) if self.select == "resize" else self.grid
        with sec("crop"):
            h, w = img.shape[-2:]
            idx = torch.arange(len(box), device=box.device) if img_idx is None else img_idx
            size = g * (VIT_RES // self.grid)
            if img.dtype == torch.uint8:
                crop = (compact_roi_align(img, box, idx, size) - bb.mean) / bb.std
            else:
                x1, y1, x2, y2 = box.unbind(1)
                rois = torch.stack([idx, x1 * w, y1 * h, x2 * w, y2 * h], 1)
                crop = roi_align(img, rois.to(img.dtype), size, aligned=True, sampling_ratio=2)
            if self.translator is not None:
                off = self.translator(crop)
                crop = shift_patches(crop, off)
        with sec("embed"):
            pos, centers = self._grid_terms(bb, g, box.device)
            x = bb.patchify(crop) + pos
            if self.offset_pe is not None:
                x = x + self.offset_pe(off.flatten(2).transpose(1, 2))
            extent = (box[:, 2:] - box[:, :2])[:, None, :]
            xy = box[:, None, :2] + centers[None] * extent
            side = extent[..., :1]  # width in image units, as in existing checkpoints
            x = x + self.loc_pe(torch.cat([xy, side.expand(-1, xy.shape[1], 1)], -1).to(x.dtype))
            k = max(1, round(keep_ratio * x.shape[1]))
            aux = x.new_zeros((), dtype=torch.float) if self.training else 0.0  # float at inference: no kernel
        if self.select != "resize":  # resize keeps every token: the scorer is skipped
            scores = self.scorer(x).squeeze(-1)
            if self.training and self.distill:  # supervise the scorer with the backbone's own CLS attention
                aux = F.kl_div(scores.float().log_softmax(-1), cls_attention(bb, x), reduction="batchmean")
            if self.select == "grid":  # fixed, evenly spread subset: coverage instead of importance
                scores = -(torch.arange(N, device=x.device) - torch.linspace(0, N - 1, k, device=x.device).round()[:, None]).abs().min(0).values.expand(len(x), -1).float()
            if self.select != "resize" and k < x.shape[1]:
                kept, keep = self.topk(x, scores, k)
                if self.fuse_rest:  # EViT: fold the dropped tokens into one score-weighted token
                    w = (1 - keep).clamp(min=0) * scores.float().softmax(-1)
                    rest = (w[..., None] * x.float()).sum(1, keepdim=True) / (w.sum(1)[:, None, None] + 1e-6)
                    kept, k = torch.cat([kept, rest.to(kept.dtype)], 1), k + 1
                x = kept
        with sec("vit"):
            z = bb.vit.norm(bb.encode(x))[:, 0]
        return z, x.shape[1], aux
