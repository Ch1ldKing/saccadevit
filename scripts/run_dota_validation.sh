#!/usr/bin/env bash
# Run inside a detached tmux session after staging the validation images and checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
run_dir="output/logs/dota_validation/$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$run_dir"
exec > >(tee -a "$run_dir/suite.log") 2>&1
finish() {
    local code=$?
    printf '%s\n' "$code" > "$run_dir/exit_code"
    date -u +'%FT%TZ' > "$run_dir/finished_at"
}
trap finish EXIT
printf 'Run directory %s\n' "$run_dir"
hostname
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu,driver_version --format=csv
run_step() {
    local label=$1
    shift
    printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$label"
    "$@" 2>&1 | tee "$run_dir/$label.log"
}
for exp in policy_budget_960 policy_budget policy_budget_tiled; do
    run_step "$exp" "${UV:-uv}" run --no-sync sv policy-budget "configs/exp/dota4k/$exp.yaml" eval.device=cuda data.num_workers=0
done
for exp in tome_224_960 tome_224 tome_448; do
    run_step "$exp" "${UV:-uv}" run --no-sync sv tome "configs/exp/dota4k/$exp.yaml" eval.device=cuda
done
run_step paired "${UV:-uv}" run --no-sync python scripts/dota_policy_paired.py
run_step tiled_paired "${UV:-uv}" run --no-sync python scripts/dota_tiled_paired.py
run_step runtime "${UV:-uv}" run --no-sync sv dota-runtime configs/exp/dota4k/runtime.yaml
run_step runtime_b4 "${UV:-uv}" run --no-sync sv dota-runtime configs/exp/dota4k/runtime_b4.yaml
run_step masking "${UV:-uv}" run --no-sync python scripts/dota4k_masking.py --device cuda
