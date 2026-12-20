#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname "$0")/eval_single_gpu.sh" webshop 2b 100 "$@"
