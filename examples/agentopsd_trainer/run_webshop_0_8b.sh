#!/usr/bin/env bash
set -euo pipefail

export JAVA_HOME="${JAVA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")}"
export BATCH_SIZE="${BATCH_SIZE:-20}" GROUP_SIZE="${GROUP_SIZE:-8}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-160}" MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-32}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-24}"
exec bash "$(dirname "$0")/run_single_gpu.sh" webshop "$@"
