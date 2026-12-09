# DOTA 4K: current state (2026-12-09)

This page records where the DOTA 4K small-vehicle study stands after the newpc training state was lost. The reference baseline is now the **Tier 3** chain: rebuilt entirely on `hw02` from this repository, over three seeds. Earlier numbers are kept only as reference. Hand-written results for each run are in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md); the method itself is defined in [MODEL.md](MODEL.md).

> **Scale caveat (2026-12-09).** Sections 1–6 below describe the pilot protocol: 64 training scenes, no validation split, 109 test scenes with 19 positives. B0 memorises that training set within about 80 steps, so pilot results are preliminary and support no claim. The full-scale rerun in section 0 supersedes them wherever the two disagree.

## 0. Full-scale results (2026-12-09, hw02, seeds 0–2)

Protocol: RUNBOOK "Full-scale DOTA"; generated tables: [DOTA_FULL.md](DOTA_FULL.md). Every eligible DOTA v1.5 image is in the manifests. The train manifest has 1,093 scenes, of which the loader uses a fixed 1,024-scene subset (`data.train_limit: 1024` from `sea4k/b0_full.yaml`, seed 0, identical for every run and seed). Val has 122 (held out from the DOTA train split, used only to keep `best.pt` by AP). Test has 394 DOTA validation scenes (211 positive). The test set's 4K-tier stratum (109 scenes, 19 positive) is exactly the pilot test set. Training budget: chain = 10 + 10 + 10 epochs; full-image baselines 30 epochs.

| Method (test, K = 3 for B5) | Test AP % | 4K-tier AP % | Hits on positives |
|---|---|---|---|
| B0-224, 30 epochs | 90.20 ± 2.05 | 89.18 ± 3.44 | — |
| ToMe-224, 30 epochs | 90.06 ± 2.06 | 87.49 ± 3.53 | — |
| B0-448, 30 epochs | 91.96 ± 1.09 | 87.01 ± 1.59 | — |
| ToMe-448, 30 epochs | 91.91 ± 1.06 | 86.43 ± 0.69 | — |
| B5 γ = 0, learned | 90.75 ± 1.10 | 92.58 ± 0.84 | 32.4% |
| B5 γ = 2, learned | **94.00 ± 1.83** | 92.89 ± 0.80 | **50.9%** |
| Saliency positions on the γ = 2 weights | 91.05 ± 2.54 | 92.46 ± 2.33 | 20.4% |
| Random positions on the γ = 2 weights | 89.78 ± 1.53 | 90.15 ± 1.05 | 9.2% |

Paired contrasts (B5 γ = 2, K = 3, minus baseline; mean over seeds, 95% scene bootstrap):

- vs B0-224 (30 epochs): +3.80 [+1.15, +6.36] pp (per seed +1.4 / +7.1 / +2.9).
- vs B0-448: +2.04 [+0.12, +4.11] pp (per seed −1.0 / +2.9 / +4.2).
- vs ToMe-448: +2.09 [+0.15, +4.16] pp.
- vs saliency positions on the same weights: +2.95 [+0.98, +4.93] pp.
- vs γ = 0: +3.25 [+1.52, +5.02] pp. Pooled hits: 166 gained, 49 lost.

What changes relative to the pilot:

1. **With the coverage reward, the learned policy finds vehicles.** Half of the positive scenes are hit within three looks, against 20% for saliency and 9% for random positions. In the pilot, saliency led (30 vs 20 of 57). With γ = 0, learned positions still beat saliency on hits (32% vs 20%), but by much less.
2. **The AP gain now comes with localisation.** In the pilot, learned positions beat random ones by 8.7 pp AP with no extra hits. Here γ = 2 adds both hits (+19 pp of positives over γ = 0) and AP (+3.3 pp).
3. **At the default lr, B5 γ = 2 had the highest test AP of any method.** Its intervals against B0-224, B0-448, ToMe and saliency all excluded zero, but against B0-448 the margin was small (lower bound +0.12, one seed of three negative). **This does not survive baseline tuning** (below).
4. **Without the coverage term (γ = 0), B5 does not beat the full-image baselines** (−1.2 pp vs B0-448, +0.6 pp vs B0-224, intervals cross zero).
5. **B0-448 now beats B0-224 (91.96 vs 90.20)**, as resolution should. In the pilot the reverse held, an artifact of the 64-scene training set.

### Follow-up: tuned baselines, masking, timing (2026-12-09)

**Baseline learning rate** (`make tune_dota_full`). Both 30-epoch baselines were retrained at lr 1e-4 and 3e-5. The lr with the highest mean validation AP is kept (1e-4 for both).

| Baseline (30 epochs) | lr 3e-4 | lr 1e-4 (chosen by val) | lr 3e-5 |
|---|---|---|---|
| B0-224 test AP % | 90.20 ± 2.05 | 87.02 ± 3.91 | 92.10 ± 3.74 |
| B0-448 test AP % | 91.96 ± 1.09 | 92.92 ± 2.43 | **94.90 ± 1.68** |

- **Against the validation-chosen B0-448**, B5 γ = 2 leads by +1.08 [−1.28, +3.59] pp; two of three seeds are slightly negative. Against ToMe-448 it leads by +0.81 [−1.31, +3.12]. **Neither is significant.**
- **B0-448 at lr 3e-5 scores 94.90% on test**, above B5 γ = 2 (94.00%). Validation did not pick it.
- **Validation is near its ceiling** (96–98% AP on 122 scenes), so lr selection is noisy. For B0-224, validation picked 1e-4, the worst lr on test.
- **The B0-224 lead is robust.** Against the validation-chosen B0-224, B5 γ = 2 leads by +6.98 [+3.22, +10.39] pp.
- **B5's own learning rates were not tuned**, so the comparison favours the baselines.

**Vehicle masking on the test split** (`make mask_dota_full`): grey boxes over every small vehicle (difficult included) vs three matched sham masks of equal area.

| Model | Original AP % | Sham mask | Vehicle mask | Positives still recalled |
|---|---|---|---|---|
| B0-224 | 90.20 | 90.53 | 89.96 | 208 / 211 |
| B0-448 | 91.96 | 92.15 | 90.52 | 190 / 211 |
| B5 γ = 0 | 90.75 | 90.84 | 89.31 | 202 / 211 |
| B5 γ = 2 | 94.00 | 94.35 | 91.94 | 200 / 211 |

- **Masking the vehicles costs B5 γ = 2 the most:** 1.2–3.5 pp more than the sham in every seed, with every interval excluding zero. B0-224 loses only 0.2–1.1 pp more than the sham.
- **The image-level task is still solved mostly from context at full scale.** Every model keeps at least 90% of positives above threshold with all vehicles masked.

**Timing** (`make runtime_dota_full`, same session, arms interleaved). On a lightly loaded GPU (another user's process resident, 0% utilisation), batch-1 medians were:

| Model | Batch-1 median |
|---|---|
| B0-224 | 4.38 ms |
| B0-448 | 7.54 ms |
| Three tiled looks (γ = 0 or 2) | 15.8–15.9 ms |

- **B5 is 2.1× slower than B0-448 and 3.6× slower than B0-224.** At batch 4 it is 191 vs 243 images/s against B0-448.
- **The earlier idle pilot session** measured 3.0 ms for B0-448, which made B5 5× slower than B0-448 there.
- **A contended session** (another user's jobs at 30% GPU) is kept in `runtime_cuda_contended.json`.

**Updated reading of the full-scale study:**

1. With the coverage reward, the policy localises vehicles: 51% of positives hit, against 20% for saliency.
2. B5 γ = 2 clearly beats B0-224 and ToMe-224.
3. B5 γ = 2 does not beat a tuned B0-448, and is about 2–5× slower at batch 1.
4. Image-level presence AP remains dominated by context, so it cannot show what foveation adds.

The benchmark problem from section 5 (open problem 8) therefore holds at full scale.

Caveats:

- **Baseline selection.** Resolved above: the B0-448 gap disappears with tuning.
- **γ = 2 was chosen on the pilot sweep, not on this test set.** Only γ = 0 and 2 were run at full scale.
- **The coverage reward uses box labels in training.** The method is no longer label-only (see open problem 3).

## What survives, what is lost

| Artifact | Status | Where |
|---|---|---|
| Code, configs, docs | kept | this repository |
| First-round training state on newpc: Stage-A checkpoint, exact train-split copy, training logs | **lost** | — |
| First-round checkpoints `dota4k-b0_full`, `dota4k-b0_448`, `dota4k-b5_ours` (seed 0) | kept, evaluation only; cannot be retrained to the same weights | hw02 `~/saccadevit-validation/20261203/output/`; copy with SHA-256 in `output/hw02_first_round/` |
| First-round predictions and timings (2026-12-03, hw02) | kept | same two places |
| DOTA validation images and `val.json` (109 scenes) | kept | hw02 `20261203/input/datasets/dota4k/` |
| Train split (64 scenes) | rebuilt on 2026-12-09 with `scripts/prepare_dota4k.py` | hw02 `clean/input/`, local `input/datasets/dota4k/` |
| Tier 3 clean chain: all checkpoints, predictions, logs (seeds 0–2) | kept | hw02 `~/saccadevit-validation/clean/` (code revision in `REVISION`); copy with SHA-256 in `output/hw02_clean/` |

The rebuilt train split comes from the pinned mirror revision and the script's fixed seed (`random.Random(0)`, 32 positives + 32 negatives). It should equal the lost copy, but there is nothing left to check it against.

## 1. Base method

One ViT-Ti/16 (12 blocks, width 192, ImageNet-21k→1k weights) serves every call. Full definitions are in MODEL.md §1–3; below are the DOTA settings.

**Inference** on a 3840×2160 uint8 canvas (source image fitted with grey padding):

1. **Coarse pass (M1).** The whole frame resized to 224², blocks 1–2 → a 14×14 context map C, coarse guess p₀, task vector q. The tiled variant (`model.coarse_tiles: 2`) builds C from four 224² views of a 448² preview, giving a 28×28 candidate grid. The weights are the same.
2. **Aim (M2).** The policy π scores grid cells (visited cells masked) and a crop scale from {64, 128, 256, 512} px. Evaluation fixes the scale at 128 px (`eval.scale_index: 1`).
3. **Look (M3).** The crop is resampled to 10×10 patches (`keep_ratio 0.5` → 100 tokens), shifted by the patch translator and passed through all 12 blocks.
4. **Accumulate (M4).** A GRU updates the evidence after each look; a linear head gives pₜ. K = 3 looks, no early stop (τ = 0).

**Training chain.** Batch 8 over the 64 train scenes (8 steps per epoch); AdamW, lr 3e-4, cosine with 1 warm-up epoch, bf16. The default is 5 epochs = **40 optimiser steps per stage**. The `_long` configs use 60 epochs for B0 (480 steps) and 50 epochs for Stage B (400 steps).

| Stage | Config | Init | Objective | What moves |
|---|---|---|---|---|
| 0: B0 | `dota4k/b0_full` (`b0_448` at 448²) | ImageNet weights | CE on the whole frame resized to 224² | everything |
| A | `dota4k/stage_a` | B0 | CE after each look; fixations from a teacher mix (GT box 0.4, random 0.4, whole frame 0.2); k ~ U{1..3}, ρ ~ U[0.1, 1]; + 0.5 · coarse CE | M1 head, M3, M4, blocks 3–12 at 0.1×; policy frozen |
| B: B5 | `dota4k/b5_ours` | Stage A | REINFORCE, reward r_t = log pₜ(y) − log pₜ₋₁(y); batch-mean baseline; entropy 0.01; + CE | policy at 1×; M1/M3/M4 at 0.1×; blocks 3–12 at 0.01× |
| B + coverage | `dota4k/b5_coverage`, `b5_long_cov{05,1,2}` | Stage A | as B, plus γ · (gain in the best fraction of any vehicle box inside the 128 px crops so far) | as B |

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

### Tier 2: Stage A rebuilt on hw02 from the Tier-1 B0 (2026-12-09, seed 0; superseded by Tier 3)

| Method (tiled 28×28) | AP % K=1/2/3 | Hits K=1/2/3 |
|---|---|---|
| B5 learned (`b5_ours_rerun`) | 66.26 / 74.95 / 80.71 | 1 / 1 / 2 |
| B5 + coverage, γ = 1 (`b5_coverage`) | 69.39 / 77.19 / 80.62 | 3 / 5 / 5 |
| Saliency positions, same weights | 73.33 / 80.38 / 81.42 | 3 / 8 / 10 |

### Tier 3: clean baseline, rebuilt entirely on hw02 (2026-12-09, seeds 0, 1, 2)

Every checkpoint is trained on hw02 from ImageNet weights: B0 → Stage A → Stage B, per seed. Values are mean ± SD over the three seeds; hits are pooled over seeds (out of 57 = 3 × 19). The full generated report is [DOTA4K_SWEEP.md](DOTA4K_SWEEP.md). Latency is weight-independent, so it is taken from the idle-GPU timing in Tier 1 (brackets).

| Method | Training steps | AP % (K=3 for B5) | Hits K=3, pooled | p50 ms (b1) |
|---|---|---|---|---|
| B0-224 | 40 | 80.20 ± 11.85 | — | 3.03 |
| **B0-224** | 480 | **89.33 ± 2.51** | — | 3.03 |
| ToMe-224 (r = 13) | 480 | 91.32 ± 4.08 | — | 10.30 |
| B0-448 | 480 | 85.93 ± 3.33 | — | 3.02 |
| ToMe-448 (r = 52) | 480 | 85.76 ± 3.75 | — | 10.24 |
| B5 learned, γ = 0 | 40 + 40 + 40 | 78.04 ± 10.57 | 11/57 | 15.88 |
| B5 learned, γ = 1 | 40 + 40 + 40 | 75.07 ± 13.39 | 14/57 | 15.87 |
| **B5 learned, γ = 0** | 40 + 40 + 400 | **92.77 ± 3.30** | 11/57 | 15.88 |
| B5 learned, γ = 0.5 | 40 + 40 + 400 | 92.71 ± 3.00 | 16/57 | 15.87 |
| B5 learned, γ = 1 | 40 + 40 + 400 | 93.59 ± 4.49 | 17/57 | 15.87 |
| **B5 learned, γ = 2** | 40 + 40 + 400 | **93.04 ± 0.88** | **20/57** | 15.87 |
| Saliency positions, on the 400-step weights | — | 90.02 – 91.96 | 30/57 | 15.52 |
| Random positions, on the 400-step weights (5 draws) | — | 83.92 – 84.47 | 12/57 (mean) | — |

- **Coverage weight vs γ = 0 at 400 steps:** ΔAP −0.06 / +0.82 / +0.27 pp for γ = 0.5 / 1 / 2, each with a 95% scene-bootstrap interval of about ±5 pp. Hits gained / lost: 8/3, 11/5, 11/2 (pooled sign test p = 0.23, 0.21, 0.022).
- **400-step B5 vs 480-step B0-224:** +3.4 to +4.3 pp mean over seeds. All 12 per-seed differences are positive (+1.1 to +6.7), but every scene-bootstrap interval includes zero (e.g. γ = 2: +3.71 [−2.34, +10.43]).
- **Policy entropy after Stage B:** 6.50 nats at 40 steps; 4.74 / 4.49 / 4.09 / 3.89 at 400 steps for γ = 0 / 0.5 / 1 / 2 (uniform is 6.66).

### Contrasts against each baseline, K = 3 learned AP minus baseline AP (pp)

95% class-stratified scene bootstrap. Tier 1: first-round tiled B5, one seed. Tier 3: mean over seeds 0–2 for the four 400-step Stage-B variants. The range covers γ = 0 … 2; per-seed values are in [DOTA4K_SWEEP.md](DOTA4K_SWEEP.md).

| Baseline | Tier 1 | Tier 3 (400-step B5) | Per-seed Tier 3 differences > 0 |
|---|---|---|---|
| B0-224 (Tier 3: 480 steps) | −1.16 [−10.35, +7.68] | +3.4 to +4.3, all intervals cross 0 | 12/12 |
| ToMe-224 | +1.11 [−9.17, +11.77] | +1.4 to +2.3, all cross 0 | 9/12 |
| B0-448 | +4.50 [−5.52, +15.71] | +6.8 to +7.7, all cross 0 (closest −0.14) | 11/12 |
| ToMe-448 | +3.24 [−6.47, +13.93] | +7.0 to +7.8; γ = 2 is +7.28 [+0.11, +15.61], the rest cross 0 | 11/12 |
| Saliency positions, same weights | +1.49 [−9.01, +12.20] | +1.1 to +2.8, all cross 0 | 8/12 |
| B0-224, 800 steps (equal training FLOPs) | — | +19.2 to +20.1, all exclude 0 | 11/12 |

**Tier 3 latency for the 448 baselines** (idle GPU, eager FP32): B0-448 3.02 ms at batch 1 and 604 img/s at batch 4; ToMe-448 10.24 ms and 384 img/s. Tiled B5 at K = 3 takes 15.87 ms and 251 img/s.

**Training compute** (`scripts/dota_training_flops.py`, forward + backward per image per step): B0-224 7.6 GFLOPs, Stage A 10.5, Stage B 13.4, B0-448 45.3. The 400-step B5 chain totals about 6.1 TFLOPs per image: 1.66× the 480-step B0-224 (3.7), and 0.28× the 480-step B0-448 (21.8). Wall-clock is the same for all of them (about 17 s per epoch), because decoding 4K JPEGs dominates.

**Why the compute-matched contrast is not evidence for B5.** B0 memorises the 64 training scenes within about 80 steps (train accuracy 1.0, loss at the label-smoothing floor). Its validation AP therefore does not grow with compute: B0-224 gives 80.2 ± 11.9% at 40 steps, 89.3 ± 2.5% at 480, and 73.5 ± 19.3% at 800 (91.54 / 53.57 / 75.51). The +19 pp comes from B0 collapsing on seeds 1 and 2; on seed 0 the difference is −1.5 to +3.5. With no validation split to pick a B0 checkpoint, no compute-matched B0 is well defined.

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

Supported by the Tier 3 chain (three seeds, fully rebuildable):

1. **No speed advantage on DOTA 4K presence.** Three tiled looks cost about 15.9 ms at batch 1, roughly 5× B0-224 (3.0 ms). Latency depends on looks and grid, not on weights or reward.
2. **Training length dominates AP, through the recogniser rather than the policy.** Going from 40 to 400 Stage-B steps raises learned K=3 AP from 78.0 ± 10.6% to 92.8 ± 3.3%. Saliency and random positions on the same weights rise just as much (76 → 90%, 72 → 84%).
3. **40-step training is too noisy to compare anything.** B0-224 alone spans 67.4–90.8% AP across seeds; at 480 steps it spans 87.1–92.0%. This explains the Tier-2 "drop", and the first round's 92.03% was a favourable seed.
4. **The label-only reward does not learn to find vehicles.** With γ = 0, learned positions hit 11/57, the same as random positions (about 12/57), even after 400 steps of real policy learning (entropy 6.50 → 4.74).
5. **AP here does not measure localisation.** Masking every annotated vehicle leaves first-round B0-224 at 19/19 recall and 91.81% AP ([DOTA4K_MASKING.md](DOTA4K_MASKING.md)).

Consistent, but not yet established:

6. **The coverage reward raises hits with γ:** 11 → 16 → 17 → 20 of 57 for γ = 0 → 2, at no AP cost (ΔAP within ±1 pp). Only γ = 2 vs γ = 0 reaches p < 0.05 (11 gained, 2 lost; p = 0.022), and that test is optimistic because the same 19 scenes recur in every seed. Even at γ = 2, learned positions stay below image-only saliency (30/57).
7. **400-step B5 has a higher point estimate than every full-image and token-merging baseline, in both tiers, except B0-224 in Tier 1.** The most consistent gap is against B0-448 and ToMe-448: +3 to +5 pp in Tier 1, +7 to +8 pp in Tier 3, positive in 11 of 12 seeds, and using about 28% of B0-448's training FLOPs. Only one of 20 Tier-3 intervals (γ = 2 vs ToMe-448) excludes zero, about what chance predicts. B0-448 scoring below B0-224 in both tiers suggests a weak 448 baseline (four times the tokens, 64 training scenes) rather than a strong B5. B5 is also five times slower than either 448 model at batch 1.
8. **The AP gain from the learned policy does not come from finding vehicles.** On the 400-step weights, learned positions beat random positions by 8.7 pp AP (92.8 vs 84.1%) with no more vehicle hits (11 vs about 12 of 57). Together with the masking control, this means B5 learns the same context shortcut as B0.

## 5. Open problems

1. **Learned positions trail saliency on hits** (20 vs 30 of 57), even with a reward that uses box labels.
2. **19 positives limit every conclusion.** Scene-bootstrap intervals are about ±5 pp for AP and seeds cannot shrink them. The unused part of the train split adds only 250 eligible scenes with **40 positives** (340 qualifying − 64 used − 26 difficult-only). With 59 positives the intervals would shrink by about √(59/19) ≈ 1.8×, to roughly ±3 pp.
3. **The task can be solved without the vehicles** (claim 5), so a label-only reward has no reason to look at them (claim 4). The coverage term fixes this by using box labels, which means the method is no longer label-free.
4. **No equal-compute comparison.** Steps are matched, FLOPs are not: a Stage-B step runs the coarse pass plus up to three glimpses and back-propagates CE through every look.
5. **The policy is still diffuse.** Entropy of 3.9–4.7 nats is about 50–110 effective actions out of 784. Learning rate, entropy weight and training past 400 steps are untested.
6. **Hit definition.** Coverage ≥ 50% of any non-difficult box counts a scene with 500 vehicles the same as one with a single vehicle.
7. **Small training set** (64 scenes) for every stage. B0 memorises it within about 80 steps, so full-image baselines are overfit-limited and seed-unstable, and there is no validation split to select a checkpoint.
8. **The benchmark rewards scene context.** Image-level presence AP is met by context: masked-vehicle B0 keeps 91.8% AP, and the learned policy's AP gain comes without extra vehicle hits. On this metric a foveated model cannot show the value of high-resolution detail.

## 6. Experiments run on 2026-12-09

- **Seeds 0, 1, 2**, each retraining the whole chain on hw02: B0-224 and B0-448 at 40 and 480 steps (each also evaluated with ToMe), Stage A, and six Stage-B variants: 40 steps at γ = 0 and 1; 400 steps at γ = 0, 0.5, 1 and 2.
- **Stage-B length** was set by a seed-0 pilot: entropy fell from 6.65 to about 4.3–4.9 nats and levelled off by epoch 25 of 50.
- **One command reproduces it all:** `make sweep_dota_coverage SEEDS="0 1 2"`; then `scripts/dota_sweep_report.py` regenerates [DOTA4K_SWEEP.md](DOTA4K_SWEEP.md). On hw02, which has no make, `.bootstrap/steps.sh` in the run directory runs the same commands with `data.num_workers=0`.
