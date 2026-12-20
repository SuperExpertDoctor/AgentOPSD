#!/usr/bin/env bash
# Sourced by the single-GPU launchers. Each experiment supplies its own CLI.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
base="${AGENTOPSD_ROOT:-$(dirname "$PWD")}"
prefix="${AGENTOPSD_PYTHON_ENV:-$base/conda/envs/agentopsd}"
if [[ -x "$prefix/bin/python" ]]; then
    export PATH="$prefix/bin:$PATH"
    if [[ -d "$prefix/lib/cuda-compat-12.4" ]]; then
        export LD_LIBRARY_PATH="$prefix/lib/cuda-compat-12.4:$prefix/lib:${LD_LIBRARY_PATH:-}"
    fi
fi

export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_NVML_BASED_CUDA_CHECK=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TMPDIR="${TMPDIR:-$base/tmp}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$base/cache}"
export TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$XDG_CACHE_HOME/cuda}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$XDG_CACHE_HOME/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/agentopsd-triton}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"

for flag in "$@"; do
    if [[ "$flag" == --preflight ]]; then
        export CUDA_VISIBLE_DEVICES=""
    fi
done

latest_checkpoint() {
    python - "$1" "$2" <<'PY'
import json
import sys
from pathlib import Path

task = sys.argv[1]
runs = Path("checkpoints") / sys.argv[2]
for config_path in sorted(runs.glob("*/config.json"), reverse=True):
    config = json.loads(config_path.read_text())
    ckpt = config_path.parent / f"checkpoint-{config['max_updates']}"
    if config["env"] == task and (ckpt / "adapter_model.safetensors").is_file():
        print(ckpt.resolve())
        break
else:
    raise SystemExit(f"No completed run under {runs}. Set CHECKPOINT explicitly.")
PY
}
