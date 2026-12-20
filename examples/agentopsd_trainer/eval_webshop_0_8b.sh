#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname "$0")/eval_single_gpu.sh" webshop 0_8b 100 "$@"
