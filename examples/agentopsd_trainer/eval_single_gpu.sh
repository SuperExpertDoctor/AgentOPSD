#!/usr/bin/env bash
set -eo pipefail

task="$1"
experiment="${task}_$2"
default_batch="$3"
shift 3
cd "$(dirname "$0")/../.."
base="${AGENTOPSD_ROOT:-$(dirname "$PWD")}"
prefix="${AGENTOPSD_PYTHON_ENV:-$base/conda/envs/agentopsd}"
export PATH="$prefix/bin:$PATH"
if [[ -d "$prefix/lib/cuda-compat-12.4" ]]; then
    export LD_LIBRARY_PATH="$prefix/lib/cuda-compat-12.4:$prefix/lib:${LD_LIBRARY_PATH:-}"
fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false PYTORCH_NVML_BASED_CUDA_CHECK=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export HF_HOME="${HF_HOME:-$base/cache/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$base/cache}"
export TMPDIR="${TMPDIR:-$base/tmp}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/agentopsd-triton}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$XDG_CACHE_HOME/cuda}"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"

case "$task" in
    alfworld)
        export ALFWORLD_DATA="${ALFWORLD_DATA:-$base/datasets/alfworld}"
        ;;
    webshop)
        if [[ -f "$base/setup/webshop.sh" ]]; then
            source "$base/setup/webshop.sh"
        fi
        ;;
    search)
        export SEARCH_URL="${SEARCH_URL:-http://127.0.0.1:8000/retrieve}"
        set -- --search-data "${SEARCH_DATA:-$base/datasets/searchR1_processed_direct}" "$@"
        ;;
esac
set -u

checkpoint="${CHECKPOINT:-}"
if [[ -z "$checkpoint" ]]; then
    checkpoint=$(python - "$task" "$experiment" <<'PY'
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
)
fi
name="$(basename "$(dirname "$checkpoint")")-$(basename "$checkpoint")"
run="${EVAL_RUN:-$name}"
exec python -m examples.agentopsd_trainer.evaluate_single_gpu \
    --env "$task" --checkpoint "$checkpoint" --batch-size "${EVAL_BATCH_SIZE:-$default_batch}" \
    --output-dir "${EVAL_ROOT:-$PWD/outputs/evaluation}/$experiment/$run" \
    --tensorboard-dir "${TENSORBOARD_DIR:-$HOME/tf-logs}/evaluation/$experiment/$run" "$@"
