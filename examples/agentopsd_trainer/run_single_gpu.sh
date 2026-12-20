#!/usr/bin/env bash
set -euo pipefail

env_name="$1"
size="$2"
shift 2
cd "$(dirname "$0")/../.."
base="${AGENTOPSD_ROOT:-$(dirname "$PWD")}"
case "$size" in
    0_8b) weights=Qwen3.5-0.8B ;;
    1_7b) weights=Qwen3-1.7B ;;
    2b) weights=Qwen3.5-2B ;;
    *) echo "Unknown Qwen size: $size" >&2; exit 2 ;;
esac
case "$env_name" in
    alfworld)
        export ALFWORLD_DATA="${ALFWORLD_DATA:-$base/datasets/alfworld}"
        MAX_STEPS="${MAX_STEPS:-50}"
        MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
        BATCH_SIZE="${BATCH_SIZE:-16}"
        GROUP_SIZE="${GROUP_SIZE:-8}"
        ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-$((BATCH_SIZE * GROUP_SIZE))}"
        if [[ "$size" == 0_8b ]]; then
            MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-128}"
        else
            MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-64}"
        fi
        ;;
    webshop)
        if [[ -f "$base/setup/webshop.sh" ]]; then
            source "$base/setup/webshop.sh"
        fi
        export JAVA_HOME="${JAVA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")}"
        GROUP_SIZE="${GROUP_SIZE:-8}"
        MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-24}"
        if [[ "$size" == 0_8b ]]; then
            BATCH_SIZE="${BATCH_SIZE:-24}"
            MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-48}"
        else
            BATCH_SIZE="${BATCH_SIZE:-32}"
            MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-64}"
        fi
        ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-$((BATCH_SIZE * GROUP_SIZE))}"
        ;;
    search)
        export SEARCH_TRAIN_DATA="${SEARCH_TRAIN_DATA:-$base/datasets/searchR1_processed_direct/train.parquet}"
        export SEARCH_URL="${SEARCH_URL:-http://127.0.0.1:8000/retrieve}"
        HISTORY_LENGTH="${HISTORY_LENGTH:-4}"
        MAX_STEPS="${MAX_STEPS:-4}"
        MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
        ;;
esac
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
model="${MODEL_PATH:-$base/weights/$weights}"
if [[ -n "${INVALID_ACTION_PENALTY:-}" ]]; then
    set -- --invalid-action-penalty "$INVALID_ACTION_PENALTY" "$@"
fi
experiment="${env_name}_$size"
output="${OUTPUT_DIR:-$base/AgentOPSD/checkpoints/$experiment/$(date +%Y%m%d-%H%M%S)-$$}"
exec python -m examples.agentopsd_trainer.train_single_gpu \
    --env "$env_name" --model "$model" --output-dir "$output" \
    --tensorboard-dir "${TENSORBOARD_DIR:-$HOME/tf-logs}/$experiment/$(basename "$output")" \
    --batch-size "${BATCH_SIZE:-20}" --group-size "${GROUP_SIZE:-8}" \
    --max-steps "${MAX_STEPS:-15}" --history-length "${HISTORY_LENGTH:-2}" \
    --max-updates "${MAX_UPDATES:-150}" --micro-batch-size "${MICRO_BATCH_SIZE:-8}" \
    --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-40}" --max-new-tokens "${MAX_NEW_TOKENS:-96}" \
    --max-prompt-length "${MAX_PROMPT_LENGTH:-4096}" --lr "${LR:-1e-5}" \
    --lora-rank "${LORA_RANK:-16}" --save-every "${SAVE_EVERY:-5}" \
    --seed "${SEED:-42}" --temperature "${TEMPERATURE:-0.9}" \
    --kl-coef "${KL_COEF:-0.001}" "$@"
