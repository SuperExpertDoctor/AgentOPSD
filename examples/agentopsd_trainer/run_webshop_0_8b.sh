#!/usr/bin/env bash
set -euo pipefail

base="${AGENTOPSD_ROOT:-$(realpath "$(dirname "$0")/../../..")}"
if [[ -z "${WEBSHOP_DATA_DIR:-}" ]]; then
    for data in "$base/datasets/webshop" "$base/datasets/webshop/data"; do
        if [[ -f "$data/items_shuffle_1000.json" ]]; then
            export WEBSHOP_DATA_DIR="$data"
            break
        fi
    done
fi
if [[ -n "${WEBSHOP_DATA_DIR:-}" && -d "$WEBSHOP_DATA_DIR/indexes" ]]; then
    export WEBSHOP_INDEX_DIR="${WEBSHOP_INDEX_DIR:-$WEBSHOP_DATA_DIR/indexes}"
fi

export JAVA_HOME="${JAVA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")}"
export BATCH_SIZE="${BATCH_SIZE:-20}" GROUP_SIZE="${GROUP_SIZE:-8}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-160}" MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-32}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-24}"
exec bash "$(dirname "$0")/run_single_gpu.sh" webshop "$@"
