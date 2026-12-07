# First-look transfer from Canvas 768 to UHD across three seeds

Three frozen Canvas-768 B5 checkpoints (training seeds 0, 1 and 2) each classify the same 512 held-out CIFAR-100 test indices rendered with eight distractors. Each seed uses one 64 px crop and 100 patch tokens (ρ = 0.5). The target side is drawn from 32–55 px. UHD is 3840×2160. The tiled arm adds four tile encodings to the global coarse view and scores a 28×28 grid with the existing policy weights.

## Observed accuracy and target coverage

Cells show percentages, mean ± sample SD across checkpoints. A hit covers at least 50% of the designated target area. The exact and grid-rounded oracles use test positions only as recognition diagnostics.

| Input and proposal grid | First look | Top-1 accuracy (%) | Hit (%) |
|---|---|---:|---:|
| 768² · 14×14 | Learned | 39.84 ± 1.53 | 59.77 ± 0.78 |
| 768² · 14×14 | Fixed center cell | 3.19 ± 0.69 | 0.98 ± 0.00 |
| 768² · 14×14 | GT center → grid | 58.07 ± 1.48 | 95.12 ± 0.00 |
| 768² · 14×14 | Exact GT center | 60.74 ± 0.59 | 100.00 ± 0.00 |
| UHD · 14×14 | Learned | 2.93 ± 0.34 | 2.80 ± 0.30 |
| UHD · 14×14 | Fixed center cell | 1.17 ± 0.52 | 0.00 ± 0.00 |
| UHD · 14×14 | GT center → grid | 8.72 ± 0.30 | 9.38 ± 0.00 |
| UHD · 14×14 | Exact GT center | 60.87 ± 0.60 | 100.00 ± 0.00 |
| UHD · 28×28 | Learned | 10.94 ± 0.20 | 12.76 ± 0.49 |
| UHD · 28×28 | Fixed center cell | 1.24 ± 0.63 | 0.00 ± 0.00 |
| UHD · 28×28 | GT center → grid | 29.17 ± 1.39 | 33.20 ± 0.00 |
| UHD · 28×28 | Exact GT center | 60.87 ± 0.60 | 100.00 ± 0.00 |

## Paired effects

Differences are percentage points with percentile 95% intervals. Each bootstrap draw resamples image indices, preserving all three checkpoints and both predictions for each chosen image. Intervals describe image sampling for these checkpoints. The same CIFAR target identities are used across resolutions, rendered at resolution-specific positions.

| Comparison (first minus second) | Δ accuracy [95% CI] | Δ hit [95% CI] |
|---|---:|---:|
| 768² · 14×14 · learned − fixed center cell | +36.65 [+33.01, +40.36] | +58.79 [+54.82, +62.70] |
| UHD · 14×14 · learned − fixed center cell | +1.76 [+0.91, +2.73] | +2.80 [+1.56, +4.17] |
| UHD · 28×28 · learned − fixed center cell | +9.70 [+7.49, +11.98] | +12.76 [+10.22, +15.43] |
| UHD · tiled learned − original learned | +8.01 [+5.60, +10.48] | +9.96 [+6.97, +13.02] |
| UHD · exact GT − rounded GT (14×14) | +52.15 [+48.24, +56.05] | +90.62 [+88.09, +93.16] |
| UHD · rounded GT (28×28) − rounded GT (14×14) | +20.44 [+16.34, +24.61] | +23.83 [+18.55, +29.10] |
| Learned, 14×14 · UHD − 768² | -36.91 [-40.63, -33.20] | -56.97 [-60.94, -52.93] |

## Reproduction and raw data

Run the following from the repository root with the original three Canvas-768 checkpoints and the configured CIFAR-100 test split.

```sh
for seed in 0 1 2; do
  for exp in reference768 fixations tiled; do
    uv run sv fixations "configs/exp/canvas4k/${exp}.yaml" "seed=${seed}" --split test
  done
done
```

Each run writes its resolved YAML, JSON metrics, Markdown table and paired per-image NPZ to `output/canvas4k-<exp>/seed<seed>/fixations_test_s1_rho0.5.*`. The comparison uses the existing 10,000-draw `paired_bootstrap` in `src/saccadevit/engine/stats.py` with its default bootstrap seed 0.
