# SeaDronesSee paired comparisons by video

Seed 0, 1030 native 3840×2160 validation frames from 30 videos, 893 positive and 137 negative. Positive prevalence is 86.70%, the AP of a constant score. The two B5 variants use the same checkpoint, one 128 px look and 100 local tokens.

| Model | Swimmer AP (%) | Designated target hit (%) |
|---|---:|---:|
| B0-224 | 99.95 | — |
| B0-448 | 99.95 | — |
| B5 | 99.69 | 6.05 |
| B5 tiled | 99.82 | 20.83 |

Differences are percentage points. A positive value favours the first model.

| Metric | First model | Second model | Difference | Paired 95% interval |
|---|---|---|---:|---:|
| AP | B5 | B0-224 | -0.2580 | [-1.1277, -0.0003] |
| AP | B5 | B0-448 | -0.2629 | [-1.1993, +0.0008] |
| AP | B5 tiled | B0-224 | -0.1350 | [-0.6485, +0.0000] |
| AP | B5 tiled | B0-448 | -0.1399 | [-0.7839, +0.0876] |
| AP | B5 tiled | B5 | +0.1230 | [-0.0232, +0.6045] |
| AP | B0-448 | B0-224 | +0.0049 | [-0.1429, +0.1553] |
| Designated hit | B5 tiled | B5 | +14.78 | [+8.35, +22.06] |

The percentile intervals use 9,987 of 10,000 paired draws (NumPy bootstrap seed 0). Each draw samples 30 whole source videos with replacement and recomputes pooled frame AP, grouping tied scores at the same threshold. Draws with a single observed class are excluded from all paired contrasts. Hit rate uses positive frames and counts a hit when the crop covers at least 50% of the largest swimmer annotation. Each whole-image baseline supplies an image score and has no fixation prediction.

The hit contrast uses the model’s saved float32 coverage values and the inclusive 0.5 threshold. Three oracle grid placements lie on the exact half-coverage boundary and round below it in model evaluation. Those cases do not change the learned-policy contrast. The affected frame IDs and crop arithmetic are recorded in [the geometry census](SEA4K_GEOMETRY.md).

Twenty-four source videos contain only positive UHD frames, four contain only negative frames, and two contain both labels. The pooled AP depends on those clip proportions. The intervals quantify variation across source videos for these trained weights. Training seeds are fixed.

Reproduce from the repository root after the four full-validation evaluations.

```sh
uv run python scripts/sea4k_paired.py --seed 0 --bootstrap-seed 0 --resamples 10000
```
