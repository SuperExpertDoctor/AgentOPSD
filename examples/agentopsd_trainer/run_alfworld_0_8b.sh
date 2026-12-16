#!/usr/bin/env bash
set -euo pipefail

base="${AGENTOPSD_ROOT:-$(realpath "$(dirname "$0")/../../..")}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-$base/datasets/alfworld}"
export MAX_STEPS="${MAX_STEPS:-50}" MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
exec bash "$(dirname "$0")/run_single_gpu.sh" alfworld "$@"
