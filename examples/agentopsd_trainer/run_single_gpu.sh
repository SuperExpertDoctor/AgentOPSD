#!/usr/bin/env bash
set -euo pipefail

env_name="$1"
shift
cd "$(dirname "$0")/../.."
base="${AGENTOPSD_ROOT:-$(dirname "$PWD")}"
prefix="${AGENTOPSD_PYTHON_ENV:-$base/conda/envs/agentopsd}"
if [[ -x "$prefix/bin/python" ]]; then
    export PATH="$prefix/bin:$PATH"
    if [[ -d "$prefix/lib/cuda-compat-12.4" ]]; then
        export LD_LIBRARY_PATH="$prefix/lib/cuda-compat-12.4:$prefix/lib:${LD_LIBRARY_PATH:-}"
    fi
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTORCH_NVML_BASED_CUDA_CHECK=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TMPDIR="${TMPDIR:-$base/tmp}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$base/cache}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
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
model="${MODEL_PATH:-$base/weights/Qwen3.5-0.8B}"
if [[ -n "${INVALID_ACTION_PENALTY:-}" ]]; then
    set -- --invalid-action-penalty "$INVALID_ACTION_PENALTY" "$@"
fi
output="${OUTPUT_DIR:-$base/AgentOPSD/checkpoints/${env_name}_0_8b/$(date +%Y%m%d-%H%M%S)-$$}"
exec python -m examples.agentopsd_trainer.train_single_gpu \
    --env "$env_name" --model "$model" --output-dir "$output" \
    --tensorboard-dir "${TENSORBOARD_DIR:-$HOME/tf-logs}/${env_name}_0_8b/$(basename "$output")" \
    --batch-size "${BATCH_SIZE:-20}" --group-size "${GROUP_SIZE:-8}" \
    --max-steps "${MAX_STEPS:-15}" --history-length "${HISTORY_LENGTH:-2}" \
    --max-updates "${MAX_UPDATES:-150}" --micro-batch-size "${MICRO_BATCH_SIZE:-8}" \
    --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-40}" --max-new-tokens "${MAX_NEW_TOKENS:-96}" \
    --max-prompt-length "${MAX_PROMPT_LENGTH:-4096}" --lr "${LR:-1e-5}" \
    --lora-rank "${LORA_RANK:-16}" --save-every "${SAVE_EVERY:-5}" \
    --seed "${SEED:-42}" --temperature "${TEMPERATURE:-0.9}" \
    --kl-coef "${KL_COEF:-0.001}" "$@"
