#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
source "$(dirname "$0")/single_gpu.bash"
export HF_HOME="${HF_HOME:-$base/cache/huggingface}" PYTHONDONTWRITEBYTECODE=1
export ALFWORLD_DATA="${ALFWORLD_DATA:-$base/datasets/alfworld}"

experiment="alfworld_1_7b"
checkpoint="${CHECKPOINT:-$(latest_checkpoint alfworld "$experiment")}"
name="$(basename "$(dirname "$checkpoint")")-$(basename "$checkpoint")"
run="${EVAL_RUN:-$name}"

exec python -m examples.agentopsd_trainer.evaluate_single_gpu \
    --env alfworld \
    --checkpoint "$checkpoint" \
    --batch-size "${EVAL_BATCH_SIZE:-48}" \
    --seed "${EVAL_SEED:-42}" \
    --output-dir "${EVAL_ROOT:-$PWD/outputs/evaluation}/$experiment/$run" \
    --tensorboard-dir "${TENSORBOARD_DIR:-$HOME/tf-logs}/evaluation/$experiment/$run" \
    "$@"
