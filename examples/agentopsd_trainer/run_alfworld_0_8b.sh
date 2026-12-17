#!/usr/bin/env bash
set -euo pipefail

base="${AGENTOPSD_ROOT:-$(realpath "$(dirname "$0")/../../..")}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-$base/datasets/alfworld}"
export MAX_STEPS="${MAX_STEPS:-50}" MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
export BATCH_SIZE="${BATCH_SIZE:-8}" GROUP_SIZE="${GROUP_SIZE:-8}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-64}" MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-48}"
exec bash "$(dirname "$0")/run_single_gpu.sh" alfworld "$@"
