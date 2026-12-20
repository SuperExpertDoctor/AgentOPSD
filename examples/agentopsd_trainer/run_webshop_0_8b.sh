#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
source "$(dirname "$0")/single_gpu.bash"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
if [[ -f "$base/setup/webshop.sh" ]]; then
    source "$base/setup/webshop.sh"
fi
export JAVA_HOME="${JAVA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")}"

experiment="webshop_0_8b"
output="${OUTPUT_DIR:-$base/AgentOPSD/checkpoints/$experiment/$(date +%Y%m%d-%H%M%S)-$$}"
BATCH_SIZE="${BATCH_SIZE:-24}"
GROUP_SIZE="${GROUP_SIZE:-8}"

exec python -m examples.agentopsd_trainer.train_single_gpu \
    --env webshop \
    --model "${MODEL_PATH:-$base/weights/Qwen3.5-0.8B}" \
    --output-dir "$output" \
    --tensorboard-dir "${TENSORBOARD_DIR:-$HOME/tf-logs}/$experiment/$(basename "$output")" \
    --batch-size "$BATCH_SIZE" \
    --group-size "$GROUP_SIZE" \
    --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-$((BATCH_SIZE * GROUP_SIZE))}" \
    --micro-batch-size "${MICRO_BATCH_SIZE:-48}" \
    --max-steps "${MAX_STEPS:-15}" \
    --history-length "${HISTORY_LENGTH:-2}" \
    --max-prompt-length "${MAX_PROMPT_LENGTH:-4096}" \
    --max-new-tokens "${MAX_NEW_TOKENS:-24}" \
    --max-updates "${MAX_UPDATES:-150}" \
    --lr "${LR:-1e-5}" \
    --lora-rank "${LORA_RANK:-16}" \
    --temperature "${TEMPERATURE:-0.9}" \
    --kl-coef "${KL_COEF:-0.001}" \
    --invalid-action-penalty "${INVALID_ACTION_PENALTY:-0.1}" \
    --save-every "${SAVE_EVERY:-5}" \
    --seed "${SEED:-42}" \
    "$@"
