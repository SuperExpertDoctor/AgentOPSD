#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname "$0")/eval_single_gpu.sh" search 1_7b 128 "$@"
