# DOTA v1.5 · native 4K · val

123 scenes, 19 with 2471 non-difficult small vehicles. Each instance supplies its own oracle centre.

| Crop (px) | Grid | Vehicle hits / vehicles | Hit (%) | Mean scene hit (%) |
|---:|---:|---:|---:|---:|
| 64 | continuous | 2471/2471 | 100.00 | 100.00 |
| 64 | 14 | 79/2471 | 3.20 | 4.46 |
| 64 | 28 | 297/2471 | 12.02 | 14.02 |
| 128 | continuous | 2471/2471 | 100.00 | 100.00 |
| 128 | 14 | 337/2471 | 13.64 | 14.72 |
| 128 | 28 | 1107/2471 | 44.80 | 59.94 |
| 256 | continuous | 2471/2471 | 100.00 | 100.00 |
| 256 | 14 | 1126/2471 | 45.57 | 52.75 |
| 256 | 28 | 2262/2471 | 91.54 | 97.55 |
| 512 | continuous | 2471/2471 | 100.00 | 100.00 |
| 512 | 14 | 2274/2471 | 92.03 | 96.85 |
| 512 | 28 | 2471/2471 | 100.00 | 100.00 |

| Crop (px) | 28-grid − 14-grid mean scene hit (pp) | Paired 95% interval (pp) |
|---:|---:|---:|
| 64 | 9.55 | [2.37, 17.31] |
| 128 | 45.22 | [34.84, 56.80] |
| 256 | 44.80 | [32.93, 56.89] |
| 512 | 3.15 | [0.04, 8.37] |

Intervals resample the positive scenes in pairs (10,000 bootstrap draws, seed 0).

A hit covers ≥50% of the visible axis-aligned bounding box. Scene means weight each positive image equally.

The source is the labeled DOTA-v1.5 validation split, distributed in [the pinned FineDOTA mirror](https://huggingface.co/datasets/finedet/dota/tree/a27c8382cd832fd6855d4a2e2f0a8ff35381c640). Category 10 is small-vehicle. The cohort includes all 123 of 458 native scenes with long side ≥3840 and short side ≥2160. The census uses the clipped axis-aligned hull of each oriented box. It retains the original width and height. Fourteen scenes contain only difficult small vehicles.

Each non-difficult vehicle receives one independent oracle crop. In the grid conditions the true centre is quantized to a cell centre before the crop is clamped to the original frame. Instance-weighted rates give dense scenes more influence. The last column weights the 19 positive scenes equally. No predictor or RGB input is involved in this census.

Reproduce the census from the repository root with `uv run python scripts/prepare_dota4k.py input/datasets/dota4k --split validation --metadata-only` and `make geometry_dota4k`.

## RGB cohort

| Split | Native qualifying scenes | With eligible small vehicles | Difficult-only | RGB pilot N | RGB positive |
|---|---:|---:|---:|---:|---:|
| Official train | 340 | 72 | 26 | 64 | 32 |
| Official validation | 123 | 19 | 14 | 109 | 19 |

The training cohort samples 32 positive and 32 negative training scenes with seed 0. Validation includes all eligible scenes, so a tied constant score has 17.43% AP. The asset preparation decoded every image and checked its native dimensions. A SHA-256 comparison across the local and GPU-server copies matched for all 173 JPEGs and four cohort manifests. The RGB classification loader fits full scenes into a common 3840×2160 canvas using aspect-preserving resizing and padding. The oracle census above works directly in the original coordinate system.
