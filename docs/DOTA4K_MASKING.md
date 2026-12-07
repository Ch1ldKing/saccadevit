# Does B0-224 need the vehicle pixels on DOTA-4K?

Masking every annotated small vehicle on the 19 positive validation images reduced average precision (AP) from **92.03% to 91.81%**. Across three background placements of the same masks, mean AP was **92.13%**. Background masking minus vehicle masking yielded **+0.32 percentage points** (paired 95% interval **−0.58 to +2.04**). The checkpoint retained all 19 positive decisions at the original 0.5 threshold. These observations are consistent with reliance on scene context. The experiment does not identify a particular context cue and has limited precision with 19 positives.

| Input condition | Small-vehicle AP (%) | Mean positive score (%) | Positives recalled |
|---|---:|---:|---:|
| Original | 92.03 | 91.92 | 19/19 |
| Vehicle boxes masked | 91.81 | 91.95 | 19/19 |
| Background masked, placement 1 | 91.84 | 92.03 | 19/19 |
| Background masked, placement 2 | 92.28 | 92.06 | 19/19 |
| Background masked, placement 3 | 92.28 | 91.99 | 19/19 |

## Scope and mask checks

- The 109 letterboxed validation images consist of 19 positives and 90 negatives. Evaluation used the trained DOTA B0-224 seed-0 checkpoint with FP32 inference on a local CPU. Image IDs, labels and all 109 original decisions match the archived GPU run. The maximum absolute difference in positive-class probability was 0.00405.
- Real masks cover all **2,471 non-difficult and 16,591 difficult** small-vehicle bounding boxes in the positive images. Each native axis-aligned box was mapped to the letterboxed 3840×2160 image, rounded outward and filled with RGB (128, 128, 128) before the model's 224×224 resize.
- Each background control rigidly translates overlapping box groups within the same image. Placements remain inside the scene and clear of all vehicle masks. The code verifies disjointness and exact equality of masked pixel counts. Each condition masked **1,083,075 unique pixels** across all 19 positives. The per-positive-frame masked fraction ranged from **0.002% to 4.73%**, with a median of **0.34%**. All negative inputs were identical across conditions.
- The mean positive score under background masking exceeded that under vehicle masking by **0.074 percentage points** (95% interval **−0.090 to +0.315**). Both score and AP intervals use 10,000 paired bootstrap draws, resampling scenes within each class. The three background metrics are averaged within each draw.

## Reproduction

Run `uv run python scripts/dota4k_masking.py` from the repository root with the prepared DOTA cohort and the local checkpoint. To reuse the pinned raw annotation pages, pass `--cache PATH` pointing to the preparation cache. The script saves per-image scores, box counts, matched pixel counts, checkpoint digest and bootstrap contrasts in `output/dota4k-b0_full/seed0/vehicle_masking_val.json`, and a companion Markdown table in the same directory.
