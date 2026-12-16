#!/usr/bin/env bash
set -euo pipefail

base="${AGENTOPSD_ROOT:-$(realpath "$(dirname "$0")/../../..")}"
export SEARCH_TRAIN_DATA="${SEARCH_TRAIN_DATA:-$base/datasets/searchR1_processed_direct/train.parquet}"
export SEARCH_URL="${SEARCH_URL:-http://127.0.0.1:8000/retrieve}"
export HISTORY_LENGTH="${HISTORY_LENGTH:-4}"
export MAX_STEPS="${MAX_STEPS:-4}" MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
exec bash "$(dirname "$0")/run_single_gpu.sh" search "$@"
