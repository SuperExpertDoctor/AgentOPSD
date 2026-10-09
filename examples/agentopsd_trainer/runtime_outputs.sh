#!/usr/bin/env bash

# Source after cleanup setup and experiment_name are defined.
OUTPUT_DIR="${AGENTOPSD_OUTPUT_DIR:-${AGENTOPSD_OUTPUT_ROOT:-${AGENTOPSD_REPO_ROOT}/outputs}/$(date +%Y-%m-%d_%H-%M-%S-%N)/${experiment_name}}"
mkdir -p -- "$OUTPUT_DIR"
OUTPUT_DIR="$(cd -- "$OUTPUT_DIR" && pwd -P)"
export AGENTOPSD_OUTPUT_DIR="$OUTPUT_DIR"
export TENSORBOARD_DIR="${TENSORBOARD_DIR:-${OUTPUT_DIR}/tensorboard}"
export WANDB_DIR="${WANDB_DIR:-${OUTPUT_DIR}}"
export SAVE_CGTD_DEBUG_DIR="${SAVE_CGTD_DEBUG_DIR:-${OUTPUT_DIR}/opsd_debug}"
mkdir -p -- "$TENSORBOARD_DIR" "$WANDB_DIR"
