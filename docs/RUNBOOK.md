# Runbook

Everything goes through `make`. Run from the repo root on the GPU host (one L40 48 GB).

## Setup (once per machine)

```bash
make setup          # uv sync; CUB + CIFAR-100 -> input/datasets; ViT weights -> input/weights; third_party/ snapshots
make input_verify   # file counts + SHA-256 (recorded in input/MANIFEST.json at fetch time)
make validate_configurations
make test
```

- `input/` and `output/` are git-ignored except `.gitkeep`. `third_party/` is committed. `make third_party_fetch` re-snapshots it at the commits in `configs/assets.yaml`.
- Weights load from `input/weights/...` (`model.weights`), so training never touches the HF hub.
- Do not fetch CUB inside the Obsidian vault copy of this repo (11.8k JPEGs would be indexed). Use the GPU host.

## Experiments

```bash
make help                                  # every target
make -n preliminary                        # preview the commands
make canvas                                # pipeline check: the learned aim must beat random here
make preliminary                           # seed 0: B0, Stage A, B1-B3 + oracle, B5, sweep, latency
make cub SEED=1                            # full CUB matrix for one seed
make cub_3_seeds                           # seeds 0-2, latency, H1/H2 comparisons
make train_b5_ours SEED=0 ARGS="train.epochs=5 train.cost_weight=0.1"   # any config override
```

Dependencies: `train_b0_full` → `train_stage_a` → (`evaluate_b1/b2/b3/oracle`, `train_b5_ours`, `train_a5_no_task`) → `evaluate_*`, `sweep_a3_keep_sweep`. B4 and A1 also start from `train_b0_full`.

## Outputs (`output/<exp>/seed<k>/`)

| File | From |
|---|---|
| `config.yaml`, `metrics.jsonl`, `best.pt`, `last.pt` | train |
| `eval_test.npz`, `summary_test.json` (acc@k, the τ table) | evaluate |
| `sweep.csv` (`rule == tau*` rows are the headline points) | sweep |
| `latency_{cuda,cpu}.json` (p50, p95, per-module ms, GFLOPs, peak memory) | latency |

After the sweep, pass its τ* to `latency_gpu_b5_ours_stop TAU=…` and `compare_h2_stop TAU=…`.

## newpc (booked RTX 5090 D workstation)

A reboot wipes home, so every booking starts from scratch. The link to it runs at about 100 KB/s, so copy only results and essential checkpoints.

1. `curl -LsSf https://astral.sh/uv/install.sh | sh`, then `rsync` the repo to `~/saccadevit` (no `input/`, `output/`), then `uv sync` (~5 min, 5 GB).
2. `uv run sv assets fetch --only weights` (fast), then CUB through `--only cub` (~2 min). Start CIFAR-100 early: torchvision downloads it at ~70 KB/s (~40 min), and the canvas needs it.
3. Stream the checkpoints you need from hitcvsz4 through the Mac: `ssh hitcvsz4 'tar cf - output/...' | ssh newpc 'cd ~/saccadevit && tar xf -'` (~4 min per 24 MB).
4. Run one queue in tmux. Every step checks a hard stop (`date +%H%M` in CST) at least 20 min before the booking ends.
5. Before leaving: `rsync` results back (`*.json *.csv *.yaml done *.log`, never `latency_cpu*` from newpc, because its VM CPUs are not representative), plus any new `best.pt` you will need again.

## Native UHD experiments

Run `make canvas4k_matrix SEED=0` and `make canvas4k_latency SEED=0` after the Canvas 768 checkpoints are available. The synthetic comparison uses the same 512 CIFAR test indices, deterministic scenes, one look and 100 crop tokens. The scaled condition holds the target-to-short-side ratio fixed; switching from square to wide changes the horizontal ratio. The runs are resolution transfer from 768 training. Each diagnostic writes per-image NPZ, summary JSON, resolved YAML and a readable table under its own output directory.

Run `make fetch_sea4k`, `make train_sea4k`, `make evaluate_sea4k` and `make latency_sea4k` for SeaDronesSee. Training uses 1,024 uniformly sampled official UHD training frames (fixed subset seed 0) and five predetermined epochs per stage. All stages use final checkpoints. Training and checkpoint selection do not consult the published validation set. Evaluation uses the labeled official validation split, restricted to native 3840×2160. AP uses image-level swimmer presence; the first-look coverage denominator is positive frames only.

GPU timings report resident-input model p50/p95 separately from serial image creation or decode, stacking, host-to-device copy and model execution. The serial pipeline excludes training-loader overlap. Throughput is batch size divided by model p50. Synthetic pipeline timing includes procedural rendering. Graph and eager measurements should only be compared at matched precision and batch size.

For DOTA v1.5, run `uv run sv assets fetch --only dota4k`, `make geometry_dota4k`, `make train_dota4k` and `make fixations_dota4k`. Acquisition verifies source dimensions and pins the FineDOTA revision. The native geometry census uses all qualifying official validation images. The RGB pilot uses 32 positive and 32 negative training images selected with seed 0 and evaluates all 109 eligible validation images. Difficult-only images are excluded from the binary classification cohort. RGB preprocessing fits the entire original image into 3840×2160 with aspect-preserving resizing and gray padding. Geometry measurements on native coordinates are in [DOTA4K_GEOMETRY.md](DOTA4K_GEOMETRY.md).

`make sea4k_budget` evaluates free scale with one, two and three looks. It reuses sequential weights for parallel inference and trains the local-scale ablation from the same Stage A checkpoint. `make latency_sea4k_multilook` benchmarks that scheduling choice. `make canvas4k_memory` measures eager inference for both input representations.

`uv run sv assets fetch --only dota4k` prepares the DOTA-v1.5 pilot. Run `make geometry_dota4k train_dota4k fixations_dota4k`. The geometry census uses native coordinates. The trained RGB classifiers use an aspect-preserving fit into a common UHD canvas. The fixed training cohort has 32 positive and 32 negative scenes. The validation cohort retains the eligible scene prevalence (difficult-only scenes excluded). Use `make report_uhd` to refresh the aggregate tables after syncing outputs.

The profiler reuses four batches for these UHD runs. Serial decode timings therefore reflect the local cache, parser, CPU, host-to-device copies and GPU of this run. The eager compact-input comparison isolates allocation peaks by recording peak CUDA allocation over warmup and forward passes. CUDA graph rows with only post-capture memory counters omit the peak. Fixation rows and training runs retain per-example predictions or checkpoints in the ignored output tree.

`make sea4k_tiled_compact` measures the combined 28×28 proposal map and compact input path on the same Sea checkpoint. The output contains the full first-look comparison and CUDA-graph timings at batch 1 and 4. Use `docs/SEA4K_PAIRED.md` for video-clustered uncertainty on the standard versus tiled proposal comparison.

## DOTA policy budget and token merging

`make compare_dota_policy_budget SEED=0` evaluates one frozen B5 checkpoint on the same 109 scenes at 960×540 and 3840×2160. Both resolutions use the 14×14 grid. A third UHD run enables the 28×28 tiled grid. Each run has learned, spectral-residual and five seeded random trajectories. Each trajectory yields predictions after one, two and three looks. Crop sides are 32 and 128 pixels respectively. Each look contributes 100 local patch tokens. The full-frame coarse pass is additional. Per-image scores and cumulative any-hit flags are in the `policy_budget.npz` next to each resolved configuration; the JSON records precision, device and checkpoint hash.

`make setup_tome` installs the pinned official ToMe patch. `make tome_dota4k` evaluates it alongside each frozen B0 classifier on the UHD inputs, and against B0-224 on the 960×540 control. `make compare_dota_paired` recomputes paired intervals from saved scores. `make compare_dota_tiled` compares the two proposal grids. `make runtime_dota4k` measures complete eager forwards on four resident UHD scenes at batch sizes 1 and 4, with 12 warmup and 48 measured iterations per method. `make mask_dota4k ARGS="--device cuda"` evaluates the frozen B0 before and after masking annotated vehicles. `make compare_resolution_paired` checks the previous DOTA and Canvas predictions across resolutions.

On the GPU server, stage the validation JPEGs, `val.json`, the three seed-0 `last.pt` files (`dota4k-b5_ours`, `dota4k-b0_full`, `dota4k-b0_448`) and the pinned ToMe package. Masking also uses the ten DOTA validation annotation pages under `input/datasets/dota4k/rows/`. The `prepare_dota4k.py` cache can supply them for an offline run. From the repository root run the detached suite with:

```sh
tmux new-session -d -s sv-dota-validation 'make validate_dota_gpu'
```

Every invocation creates its own timestamped directory in `output/logs/dota_validation/` with a suite log, a separate log for each comparison, and a final `exit_code` (0 on success). Reconnect with `tmux attach -t sv-dota-validation` or inspect the files after tmux exits. The outputs use the experiment names in `configs/exp/dota4k/`.

The `hw02-shellhub` run used `/home/hw02/saccadevit-validation/20261203`. This host provides user-local tmux and has no system `make`. Its private tmux socket is `.bootstrap/tmux.sock` in that directory. The launcher runs `bash scripts/run_dota_validation.sh` with `UV` pointing to `.bootstrap/uv`; a local project cache and temporary directory keep dependencies under the same run directory. Both paths execute the same suite.

`make ablate_dota_coverage SEED=0` trains `dota4k-stage_a`, then from that checkpoint both `dota4k-b5_ours_rerun` (reward only, the control) and `dota4k-b5_coverage` (coverage term in the reward, see MODEL.md §3). It then evaluates both on the tiled 28×28 protocol of `policy_budget_tiled`, times every first-round arm plus both new policies in the same session (`runtime_coverage`, `runtime_coverage_b4`), and writes `output/dota4k-policy_budget_tiled_coverage/seed0/compare.json`. Training needs the DOTA train split and the `dota4k-b0_full` checkpoint. The comparison also reads the first-round `dota4k-policy_budget_tiled` output and refuses to compare runs from different hardware.

`make sweep_dota_coverage SEEDS="0 1 2"` rebuilds the clean DOTA chain for each seed: B0-224/448 at 40 and 480 steps with ToMe evaluations, Stage A, and Stage B at 40 steps (γ = 0, 1) and 400 steps (γ = 0, 0.5, 1, 2), each evaluated on the tiled K=3 protocol. It then runs `scripts/dota_sweep_report.py`, which writes `docs/DOTA4K_SWEEP.md`. On hw02 the jobs run in parallel tmux sessions through `.bootstrap/steps.sh NAME SEED train:CFG tome:CFG pb:CFG …` in `~/saccadevit-validation/clean`. That host forbids multiprocessing semaphores, so every step runs with `data.num_workers=0`. One seed's 400-step Stage B takes about 17 minutes; twelve in parallel finish in about 20 minutes.

### Full-scale DOTA (`configs/exp/dotafull/`)

The pilot above trains on 64 scenes and tests on 109 (19 positives); its numbers are preliminary. The full protocol uses every DOTA v1.5 image whose small vehicles are not all marked difficult:

- `make setup_dota_full` downloads both annotated splits as the parquet shards of the pinned mirror revision (original JPEG bytes; the pilot's datasets-server copies are re-encoded, mean |diff| about 1/255, same row ids and annotations), carves a label-stratified 90/10 train/val split from the DOTA train split (`split_seed` 0, recorded with every id in `input/datasets/dota_full/split.json`), uses the DOTA validation split as the test set, and renders each image once into the 3840×2160 canvas (`canvas/3840x2160/<source split>/<id>.npy`, uint8, same `letterbox` as the loader). Cohort: train manifest 1,093 (637 positive), val 122 (71), test 394 (211). The training loader uses a fixed 1,024-scene subset of the train manifest (`data.train_limit: 1024`, inherited from `sea4k/b0_full.yaml`; drawn once with seed 0, the same for every run and seed); set `data.train_limit=null` to train on all 1,093. A `four_k` flag in every manifest row marks the 4K-tier pilot cohort for stratified reporting.
- `make tune_dota_full` retrains the 30-epoch baselines at lr 1e-4 and 3e-5 (picked by validation AP), `make mask_dota_full` runs the vehicle/sham masking control on the test split for B0 and B5, and `make runtime_dota_full` times every arm in one session (run it with the GPU otherwise idle). hw02 is logged in to SwanLab, so `log.mode=online` works there now.
- `make full_dota SEEDS="0 1 2"` trains, per seed, B0-224 (10 epochs) → Stage A (10) → Stage B (10, γ = 0 and γ = 2), plus 30-epoch B0-224 and B0-448 (equal budget in steps), all keeping `best.pt` by validation AP (`train.select_metric: ap`). It then evaluates dense/ToMe on the B0 checkpoints and the tiled position study (learned, saliency, five random draws) on the test split (`eval.split: test`), then `make report_dota_full` writes `docs/DOTA_FULL.md` (`ARGS='--root output/hw02_full/output'` for the hw02 copy). On hw02 the same steps run in parallel tmux sessions through `.bootstrap/steps.sh NAME SEED train:CFG tome:CFG pb:CFG …` in `~/saccadevit-validation/full`. Nine streams (three seeds × chain, B0-224, B0-448) finish in about 35 minutes.
- Seeds: `seed` sets Python, NumPy and torch (CPU and CUDA) generators, so the data order and initialisation of a run are fixed by it. Each run writes `run_info.json` (seed, data split seed, code revision, library versions). Random positions in the policy study are keyed by image id and draw seed. cuDNN kernels are not forced deterministic, so reruns can differ in the last digits.
- Tracking: every `dotafull` config sets `log.swanlab: true` (project `saccadevit`; one run per experiment, seed and command, grouped by experiment). Curves are logged against the optimizer step (`step/*` every 20 steps, `epoch/*` per epoch) or the number of looks (policy study). One-shot results (best validation AP, test AP, ToMe) go to the run config as `result/*`, shown as columns of the run table, because SwanLab draws single-point series as empty panels. hw02 holds no SwanLab login, so runs there use `log.mode=offline`; copy `output/swanlog/` back and run `make sync_swanlab` on a logged-in machine.
