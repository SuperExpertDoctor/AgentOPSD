#!/usr/bin/env bash
set -euo pipefail

base="${AGENTOPSD_ROOT:-$(realpath "$(dirname "$0")/../../..")}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
export ECOMMERCEBENCH_ROOT="${ECOMMERCEBENCH_ROOT:-$base/datasets/E-CommerceBench}"
# Allow time for supplier deliveries and marketplace settlement.
export ECOMMERCEBENCH_MAX_DAYS="${ECOMMERCEBENCH_MAX_DAYS:-30}"
export ECOMMERCEBENCH_REWARD="${ECOMMERCEBENCH_REWARD:-return}"
export BATCH_SIZE="${BATCH_SIZE:-2}" GROUP_SIZE="${GROUP_SIZE:-4}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}" MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-2}"
export MAX_STEPS="${MAX_STEPS:-80}" HISTORY_LENGTH="${HISTORY_LENGTH:-2}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}" MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"

if [[ "${1:-}" == --interactive ]]; then
    shift
    cd "$(dirname "$0")/../.."
    prefix="${AGENTOPSD_PYTHON_ENV:-$base/conda/envs/agent_train}"
    export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1
    export PATH="$prefix/bin:$PATH"
    exec python -m agent_system.environments.env_package.ecommercebench "$@"
fi

exec bash "$(dirname "$0")/run_single_gpu.sh" ecommercebench 0_8b "$@"
