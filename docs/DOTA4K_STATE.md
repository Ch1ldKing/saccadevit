# DOTA 4K: current state (2026-12-09)

This page records where the DOTA 4K small-vehicle study stands after the newpc training state was lost. From now on the baseline is whatever can be rebuilt on `hw02` from this repository. Earlier numbers are kept only as reference. Hand-written results for each run are in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md); the method itself is defined in [MODEL.md](MODEL.md).

## What survives, what is lost

| Artifact | Status | Where |
|---|---|---|
| Code, configs, docs | kept | this repository |
| First-round training state on newpc: Stage-A checkpoint, exact train-split copy, training logs | **lost** | — |
| First-round checkpoints `dota4k-b0_full`, `dota4k-b0_448`, `dota4k-b5_ours` (seed 0) | kept, evaluation only; cannot be retrained to the same weights | hw02 `~/saccadevit-validation/20261203/output/`; copy with SHA-256 in `output/hw02_first_round/` |
| First-round predictions and timings (2026-12-03, hw02) | kept | same two places |
| DOTA validation images and `val.json` (109 scenes) | kept | hw02 `20261203/input/datasets/dota4k/` |
| Train split (64 scenes) | rebuilt on 2026-12-09 with `scripts/prepare_dota4k.py` | hw02 `20261209-coverage/input/`, local `input/datasets/dota4k/` |

The rebuilt train split comes from the pinned mirror revision and the script's fixed seed (`random.Random(0)`, 32 positives + 32 negatives). It should equal the lost copy, but there is nothing left to check it against.

## 1. Base method

One ViT-Ti/16 (12 blocks, width 192, ImageNet-21k→1k weights) serves every call. Full definitions are in MODEL.md §1–3; below are the DOTA settings.

**Inference** on a 3840×2160 uint8 canvas (source image fitted with grey padding):

1. **Coarse pass (M1).** The whole frame resized to 224², blocks 1–2 → a 14×14 context map C, coarse guess p₀, task vector q. The tiled variant (`model.coarse_tiles: 2`) builds C from four 224² views of a 448² preview, giving a 28×28 candidate grid. The weights are the same.
2. **Aim (M2).** The policy π scores grid cells (visited cells masked) and a crop scale from {64, 128, 256, 512} px. Evaluation fixes the scale at 128 px (`eval.scale_index: 1`).
3. **Look (M3).** The crop is resampled to 10×10 patches (`keep_ratio 0.5` → 100 tokens), shifted by the patch translator and passed through all 12 blocks.
4. **Accumulate (M4).** A GRU updates the evidence after each look; a linear head gives pₜ. K = 3 looks, no early stop (τ = 0).

**Training chain**, all at batch 8 for 5 epochs over the 64 train scenes (8 steps per epoch, **40 optimiser steps per stage**), AdamW, lr 3e-4, cosine with 1 warm-up epoch, bf16:

| Stage | Config | Init | Objective | What moves |
|---|---|---|---|---|
| 0: B0 | `dota4k/b0_full` (`b0_448` at 448²) | ImageNet weights | CE on the whole frame resized to 224² | everything |
| A | `dota4k/stage_a` | B0 | CE after each look; fixations from a teacher mix (GT box 0.4, random 0.4, whole frame 0.2); k ~ U{1..3}, ρ ~ U[0.1, 1]; + 0.5 · coarse CE | M1 head, M3, M4, blocks 3–12 at 0.1×; policy frozen |
| B: B5 | `dota4k/b5_ours` | Stage A | REINFORCE, reward r_t = log pₜ(y) − log pₜ₋₁(y); batch-mean baseline; entropy 0.01; + CE | policy at 1×; M1/M3/M4 at 0.1×; blocks 3–12 at 0.01× |
| B + coverage | `dota4k/b5_coverage` | Stage A | as B, plus γ · (gain in the best fraction of any vehicle box inside the 128 px crops so far), γ = 1 | as B |

The coverage term uses box labels; the default Stage-B reward uses only the image label.

## 2. Baseline comparisons

All rows use the test protocol in section 3 on the hw02 RTX 6000 Ada in FP32. *Hits* = positives where at least one of the K crops covers ≥ 50% of some vehicle box, out of 19.

### Tier 1: first-round checkpoints (trained on newpc, training not reproducible)

Evaluated on hw02 on 2026-12-03 ([DOTA4K_HW02.md](DOTA4K_HW02.md)). That timing ran while another CUDA process was using the GPU, so the latencies are high. The same arms re-timed on an idle GPU on 2026-12-09 are in brackets.

| Method | AP % | Hits K=1/2/3 | p50 ms, batch 1 | img/s, batch 4 |
|---|---|---|---|---|
| B0-224 | **92.03** | — | 4.38 [3.03] | 544.7 [837] |
| ToMe-224 (r = 13) | 89.76 | — | 10.62 [10.30] | 363.7 [379] |
| B0-448 | 86.37 | — | 5.85 [3.02] | 390.2 [604] |
| ToMe-448 (r = 52) | 87.63 | — | 10.54 [10.24] | 346.6 [384] |
| B5 learned, 14×14, K=3 | 88.53 | –/–/7 | 15.16 [15.08] | 256.8 [262] |
| B5 saliency, 14×14, K=2 | 89.91 | –/8/– | 10.47 [10.23] | 357.4 [388] |
| B5 random, 14×14, K=3 (mean of 5) | 70.53 | –/–/2.6 | — | — |
| B5 learned, tiled 28×28, K=3 | 90.87 | 2/4/5 | 16.09 [15.89] | 249.2 [252] |
| B5 saliency, tiled 28×28, K=3 | 89.38 | 3/8/10 | 15.73 [15.52] | 249.8 [257] |

### Tier 2: rebuilt on hw02 (2026-12-09, seed 0)

Stage A was retrained on hw02 from the Tier-1 B0-224 checkpoint, so this chain still starts from one non-reproducible checkpoint. Both Stage-B arms share that Stage A.

| Method (tiled 28×28) | AP % K=1/2/3 | Hits K=1/2/3 | p50 ms (b1) |
|---|---|---|---|
| B5 learned (`b5_ours_rerun`) | 66.26 / 74.95 / 80.71 | 1 / 1 / 2 | 15.88 |
| B5 + coverage, γ = 1 (`b5_coverage`) | 69.39 / 77.19 / 80.62 | 3 / 5 / 5 | 15.87 |
| Saliency positions, `b5_ours_rerun` weights | 73.33 / 80.38 / 81.42 | 3 / 8 / 10 | 15.52 |
| Random positions, `b5_ours_rerun` weights (mean of 5) | – / – / 67.55 | – / – / 4.0 | — |

Coverage vs its control at K=3: AP −0.10 pp (paired 95% interval −10.08 to +8.53); hits 5 vs 2 (4 discordant for coverage, 1 against; exact McNemar p = 0.375).

## 3. Test dataset and evaluation settings

- **Source.** DOTA-v1.5 from the FineDOTA mirror at revision `a27c8382…`. Task: image-level presence of category 10 (small-vehicle), counting non-difficult boxes only.
- **Cohort.** Native scenes with long side ≥ 3840 and short side ≥ 2160. Scenes whose only small vehicles are marked difficult are excluded.
- **Validation (test) set:** 109 scenes from the official validation split (123 qualifying, 14 difficult-only removed). **19 positive, 90 negative.** The same 109 IDs are used in every row; there is no separate held-out test split.
- **Train set:** 64 scenes from the official train split (340 qualifying), 32 positive and 32 negative. Hyperparameters are not selected on validation (`train.fixed_epochs: true`, last checkpoint used).
- **Input.** Source fitted into a 3840×2160 canvas with grey padding; boxes mapped to the canvas.
- **Metrics.** AP = positive-class average precision of p(vehicle) after the last look. Hits as defined in section 2, cumulative over looks. Paired 95% intervals come from 10,000 bootstrap resamples within positives and within negatives.
- **Saccade protocol.** Greedy policy, K = 1..3, 128 px crops, 100 tokens per look, no early stop. Random arms use 5 image-keyed seeds at batch 1.
- **Timing.** Eager FP32, TF32 off, four device-resident UHD canvases, 12 warm-up and 48 measured iterations per arm, arms interleaved in rotating order. Batch 1 reports p50; batch 4 reports images/s from the median batch time. Image decoding and host transfer are outside the timer.

## 4. What the reproducible evidence supports

1. **On DOTA 4K presence, no saccade variant beats B0-224 on accuracy or speed.** B0-224 has the highest AP (92.03%) and the lowest batch-1 latency (3.03 ms idle). Three tiled looks cost about 15.9 ms, roughly 5× B0-224. This holds for every checkpoint evaluated.
2. **AP here does not measure localisation.** Masking every annotated vehicle on the positives leaves B0-224 at 19/19 recall and 91.81% AP ([DOTA4K_MASKING.md](DOTA4K_MASKING.md)). Scene context is enough to answer the image-level question.
3. **Hit rate and AP move independently.** The same positions give very different AP on different weights: saliency gets 10/19 hits on both B5 checkpoints, but 89.38% AP on the first-round weights and 81.42% on the rebuilt ones. Saliency positions depend only on the image, so the equal hit count is by construction.
4. **Latency depends on the number of looks and the grid, not on the reward.** All B5 checkpoints time identically (15.87–15.89 ms at K=3 tiled).

The following are **not** yet supported: that the coverage reward improves hits (one seed, p = 0.375); that any learned policy beats saliency or random positions on hits; and any AP difference between B5 variants (intervals span about ±10 pp).

## 5. Open problems

1. **The rebuilt chain is weaker than the first round.** Tiled K=3 AP is 80.7% (rebuilt) vs 90.9% (first round), and saliency positions on the two weight sets drop from 89.4% to 81.4%. The gap sits in the recogniser (Stage A/B weights), not in the positions. Possible causes are the Stage-A teacher's random draws, a train-split difference that can't be checked, and single-seed variance after 40 steps. The chain also still starts from the Tier-1 B0 checkpoint.
2. **Every stage trains for only 40 steps.** In Stage B the policy stays near uniform: entropy goes from 6.64 to 6.48 nats, against 6.66 for uniform over 196 cells × 4 scales. Neither reward has room to act. B0 and Stage A get the same 40 steps.
3. **19 positives are too few.** One scene changes the hit rate by 5.3 points and AP intervals are about ±10 pp. Seeds reduce training noise but not this evaluation noise; only more positive scenes reduce that.
4. **The image-level label can be solved without the vehicles** (point 2 of section 4). A policy rewarded only by log p(y) has no reason to look at vehicles. That is why the coverage term exists, but it uses box labels.
5. **Hit definition.** Coverage ≥ 50% of any non-difficult box treats a scene with 500 vehicles the same as one with a single vehicle. It also says nothing about which vehicle is covered.

## 6. Next experiments (launched 2026-12-09)

The goal is a fully hw02-reproducible chain, on three seeds, that tests whether longer Stage B and the coverage weight change hits.

- **Seeds 0, 1, 2**, each retraining the whole chain on hw02: B0-224 and B0-448 (evaluated with ToMe), then Stage A. This removes the Tier-1 dependency.
- **Short Stage B (40 steps):** γ = 0 and γ = 1, to see whether today's 2 → 5 hits survive across seeds.
- **Long Stage B:** γ ∈ {0, 0.5, 1, 2}, the length set by a seed-0 pilot that checks whether policy entropy actually drops.
- **Same evaluation protocol** (section 3) for every checkpoint, including saliency and random positions on each one. Results are aggregated over seeds with `scripts/dota_sweep_report.py`.
