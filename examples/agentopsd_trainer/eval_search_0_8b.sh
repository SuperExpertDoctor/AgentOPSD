#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
source "$(dirname "$0")/single_gpu.bash"
export HF_HOME="${HF_HOME:-$base/cache/huggingface}" PYTHONDONTWRITEBYTECODE=1
export SEARCH_URL="${SEARCH_URL:-http://127.0.0.1:8000/retrieve}"

experiment="search_0_8b"
checkpoint="${CHECKPOINT:-$(latest_checkpoint search "$experiment")}"
name="$(basename "$(dirname "$checkpoint")")-$(basename "$checkpoint")"
run="${EVAL_RUN:-$name}"

exec python -m examples.agentopsd_trainer.evaluate_single_gpu \
    --env search \
    --checkpoint "$checkpoint" \
    --batch-size "${EVAL_BATCH_SIZE:-128}" \
    --seed "${EVAL_SEED:-42}" \
    --search-data "${SEARCH_DATA:-$base/datasets/searchR1_processed_direct}" \
    --output-dir "${EVAL_ROOT:-$PWD/outputs/evaluation}/$experiment/$run" \
    --tensorboard-dir "${TENSORBOARD_DIR:-$HOME/tf-logs}/evaluation/$experiment/$run" \
    "$@"
