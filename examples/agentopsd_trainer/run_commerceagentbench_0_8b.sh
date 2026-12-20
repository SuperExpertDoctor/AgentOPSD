#!/usr/bin/env bash
set -euo pipefail

base="${AGENTOPSD_ROOT:-$(realpath "$(dirname "$0")/../../..")}"
export COMMERCEAGENTBENCH_ROOT="${COMMERCEAGENTBENCH_ROOT:-$base/datasets/CommerceAgentBench}"
export COMMERCEAGENTBENCH_REWARD="${COMMERCEAGENTBENCH_REWARD:-capacity}"
export BATCH_SIZE="${BATCH_SIZE:-4}"
export GROUP_SIZE="${GROUP_SIZE:-8}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-16}" MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-2}"
export MAX_STEPS="${MAX_STEPS:-24}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"

exec bash "$(dirname "$0")/run_single_gpu.sh" commerceagentbench 0_8b "$@"
