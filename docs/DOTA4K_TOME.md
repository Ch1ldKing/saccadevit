# DOTA small-vehicle presence with ToMe

The official ToMe inference patch reduced the total number of patch tokens entering attention across the 12 ViT blocks by **36.5%**. On the 109-scene validation cohort, AP changed by **−2.27 percentage points at 224** and **+1.26 points at 448**. Every scene retained its dense model’s predicted class at both input sizes. The score changes altered the positive-class ranking.

| ViT input | Method | Merges per layer | AP (%) | Accuracy (%) | Correct / 109 | Attention patch tokens summed over layers | MLP patch tokens summed over layers | Final patch tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 224×224 | Dense B0 | 0 | 92.03 | 89.91 | 98 | 2,352 | 2,352 | 196 |
| 224×224 | ToMe on B0 | 13 | 89.76 | 89.91 | 98 | 1,494 | 1,338 | 40 |
| 448×448 | Dense B0 | 0 | 86.37 | 86.24 | 94 | 9,408 | 9,408 | 784 |
| 448×448 | ToMe on B0 | 52 | 87.63 | 86.24 | 94 | 5,976 | 5,352 | 160 |

## Protocol

- The complete labeled DOTA-v1.5 4K-tier validation cohort contains 19 small-vehicle positives and 90 negatives. The usual loader aspect-fits each scene into a 3840×2160 canvas. The B0 preview resizes this canvas to the square ViT input shown in the table.
- Each resolution uses its own frozen DOTA seed-0 B0 checkpoint. Both arms read the same weights and the exact same normalized input tensor in the same evaluation loop. The positive softmax score determines image-level AP with equal scores grouped. Correctness uses the two-class argmax.
- We used the unmodified official timm patch with proportional attention enabled, the class token protected, and one constant merge count per block. Each block runs attention, merges similar tokens using size-weighted averaging, and then runs its MLP. The 224 setting uses the published budget of 13; at 448 we chose 52 to keep the same merge fraction relative to the initial patch count. Neither setting was chosen by validation AP. [Official implementation and examples](https://github.com/facebookresearch/ToMe/tree/af95e4b1befa172dadccd8c81e223b10090f9579)
- Runtime was CPU FP32, batch 1, PyTorch 2.15.0 and timm 1.0.31. Upstream originally packaged timm 0.4.12. For compatibility we verified three upstream algorithm files by SHA-256, loaded both checkpoints strictly and ran the patched model with zero merges on every image. The largest absolute difference from the dense logits was 0.0000024 at 224 and 0.0000029 at 448. [Upstream package configuration](https://github.com/facebookresearch/ToMe/blob/af95e4b1befa172dadccd8c81e223b10090f9579/setup.py) · [CC BY-NC 4.0 license](https://github.com/facebookresearch/ToMe/blob/af95e4b1befa172dadccd8c81e223b10090f9579/LICENSE)
- Forward hooks counted the actual patch tokens entering each attention and MLP block, excluding CLS. With constant merge counts the per-block counts form an arithmetic progression. At 224, attention ranges from 196 down to 53 in steps of 13, and MLP inputs range from 183 down to 40. At 448 the corresponding ranges are 784 down to 212 and 732 down to 160 in steps of 52. Token counts measure encoder workload; this experiment recorded no latency. Only one training seed and 19 positive scenes contribute to each AP estimate.

## Reproduction

After installing the base environment and staging the DOTA validation set and seed-0 checkpoints:

```sh
make setup_tome
make tome_dota4k SEED=0
```

Use `ARGS="eval.device=cuda"` to run the same FP32 comparison on a CUDA device. Each run writes per-image IDs, labels, scores and predictions to `output/dota4k-tome_{224,448}/seed0/paired_val.npz`. The adjacent JSON records package versions, source revision, device, checkpoint digest, parity error, AP, accuracy and measured token counts for each layer. The paired dense rows above were measured specifically in this FP32 experiment; the earlier GPU measurements used a different numerical precision.
