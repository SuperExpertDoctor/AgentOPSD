#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname "$0")/run_single_gpu.sh" search 0_8b "$@"
