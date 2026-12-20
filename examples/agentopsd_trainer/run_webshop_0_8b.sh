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

LORA_RANK="${LORA_RANK:-16}"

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
    --granularity "${GRANULARITY:-token}" \
    --v0-prior "${V0_PRIOR:-0.5}" \
    --belief-mult "${BELIEF_MULT:-true}" \
    --signed "${SIGNED:-true}" \
    --mult-lambda "${MULT_LAMBDA:-0.5}" \
    --mult-band "${MULT_BAND:-0.2}" \
    --skills-dir "${SKILLS_DIR:-skills/webshop}" \
    --skill-all "${SKILL_ALL:-false}" \
    --gradient-checkpointing "${GRADIENT_CHECKPOINTING:-true}" \
    --weight-decay "${WEIGHT_DECAY:-0.0}" \
    --max-grad-norm "${MAX_GRAD_NORM:-1.0}" \
    --use-kl-loss "${USE_KL_LOSS:-true}" \
    --kl-loss-type "${KL_LOSS_TYPE:-low_var_kl}" \
    --lr "${LR:-1e-5}" \
    --lora-rank "$LORA_RANK" \
    --lora-alpha "${LORA_ALPHA:-$((2 * LORA_RANK))}" \
    --temperature "${TEMPERATURE:-0.9}" \
    --kl-coef "${KL_COEF:-0.01}" \
    --invalid-action-penalty "${INVALID_ACTION_PENALTY:-0.1}" \
    --save-every "${SAVE_EVERY:-5}" \
    --seed "${SEED:-42}" \
    "$@"
