"""Training FLOPs per image per optimiser step (forward + backward) for the DOTA 4K stages, on one 3840x2160 input.
Stage A/B average over their random k, rho and policy draws. Counts matmul/conv FLOPs (torch FlopCounterMode)."""
import random, torch
from torch.utils.flop_counter import FlopCounterMode
from saccadevit.config import load_config
from saccadevit.models import build_model
from saccadevit.engine.losses import LOSSES
from saccadevit.data.cifar import NO_PARTS
torch.manual_seed(0); random.seed(0)
img = torch.randint(0, 255, (1, 3, 2160, 3840), dtype=torch.uint8)
batch = dict(image=img, label=torch.tensor([1]), box=torch.tensor([[0.4, 0.4, 0.42, 0.42]]),
             all_boxes=torch.tensor([[[0.4, 0.4, 0.42, 0.42]]]), parts=NO_PARTS[None])
def step(name, n):
    cfg = load_config(f"configs/exp/dota4k/{name}.yaml", ["seed=0", "model.pretrained=false"])
    m = build_model(cfg.model).train(); tot = 0
    for _ in range(n):
        with FlopCounterMode(display=False) as fc:
            loss, _ = LOSSES[cfg.train.stage](m, batch, cfg); loss.backward()
        tot += fc.get_total_flops(); m.zero_grad()
    return tot / n / 1e9
for name, n in (("b0_full", 1), ("b0_448", 1), ("stage_a", 40), ("b5_long", 20), ("b5_long_cov2", 5)):
    print(f"{name:14s} {step(name, n):7.2f} GFLOPs per image per training step (fwd+bwd)")
