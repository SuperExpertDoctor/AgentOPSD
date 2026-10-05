#!/usr/bin/env bash

set -euo pipefail
set -x

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RAY_num_server_call_thread=4
export TMPDIR="${AGENTOPSD_TMPDIR:-/root/autodl-tmp/tmp}"
mkdir -p "$TMPDIR"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
source "${SCRIPT_DIR}/../process_cleanup/agentopsd_process_cleanup.sh"
agentopsd_cleanup_setup "$PYTHON_BIN"
# AgentOPSD training script (paper name: AgentOPSD; internal impl name: opsd).
# Set AGENTOPSD_METHOD_NAME to re-brand the run/experiment name in one place.
# This is the full method (belief_mult + signed). Drop the signed=true line for the unsigned variant.
ENGINE=vllm
if [[ "${1:-}" == "vllm" || "${1:-}" == "sglang" ]]; then
    ENGINE="$1"
    shift
fi

ASSET_DATA_DIR="/root/autodl-fs/datasets"
ASSET_WEIGHTS_DIR="/root/autodl-fs/cache/weights"
export ASSET_DATA_DIR ASSET_WEIGHTS_DIR
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/root/autodl-fs/cache/huggingface/datasets}"
MODEL_PATH="${ASSET_WEIGHTS_DIR}/Qwen2.5-3B-Instruct"

export WANDB_API_KEY=your_key_here
export HIGHLIGHT_CONFIGS='<search>:0,0,255;</search>:0,0,255;<information>:255,0,0;</information>:255,0,0'

# AgentOPSD (internal name: opsd) hyperparameters
v0_prior=0.5
mult_lambda=0.5
granularity=token
skill_all=false

experiment_name="${AGENTOPSD_METHOD_NAME:-AgentOPSD}_search_${granularity}_lambda${mult_lambda}_skill${skill_all}_3b_lora16"
OUTPUT_DIR="${AGENTOPSD_OUTPUT_DIR:-${AGENTOPSD_OUTPUT_ROOT:-/root/autodl-tmp/agentopsd_outputs}/${experiment_name}}"
export SAVE_CGTD_DEBUG_DIR="${SAVE_CGTD_DEBUG_DIR:-${OUTPUT_DIR}/opsd_debug}"

train_data_size=128
val_data_size=512
group_size=8

# Conservative memory settings below: offload optimizer state between updates
# so it does not overlap vLLM wake-up; reduce rollout budget and micro-batches.
# Keep the effective training batch and context lengths unchanged. CPU offload
# trades throughput and host RAM for VRAM; shared GPUs still need free headroom.
# Trailing Hydra overrides ("$@") can tune these defaults for dedicated GPUs.

TRAIN_DATA="${ASSET_DATA_DIR}/searchR1_processed_direct/train.parquet"
VAL_DATA="${ASSET_DATA_DIR}/searchR1_processed_direct/test.parquet"

export RETRIEVAL_GPU_ID="${RETRIEVAL_GPU_ID:-1}"
source "${SCRIPT_DIR}/../search/retriever/training_service.sh"
agentopsd_search_setup "$@"
if [[ "${RETRIEVAL_CHECK_ONLY:-0}" == "1" ]]; then
    exit 0
fi

"$PYTHON_BIN" -m verl.trainer.main_opsd \
    hydra.run.dir="${OUTPUT_DIR}/hydra/${AGENTOPSD_RUN_ID}" \
    algorithm.adv_estimator=grpo \
    data.train_files=$TRAIN_DATA \
    data.val_files=$VAL_DATA \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=4096 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    data.return_raw_chat=True \
    local_assets.data_dir=$ASSET_DATA_DIR \
    local_assets.weights_dir=$ASSET_WEIGHTS_DIR \
    local_assets.model_path=$MODEL_PATH \
    actor_rollout_ref.model.lora_rank=16 \
    actor_rollout_ref.model.lora_alpha=16 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    +actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.62 \
    actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
    actor_rollout_ref.rollout.max_num_seqs=64 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.01 \
    algorithm.use_kl_in_reward=False \
    +algorithm.opsd.v0_prior=$v0_prior \
    +algorithm.opsd.belief_mult=true \
    +algorithm.opsd.mult_lambda=$mult_lambda \
    +algorithm.opsd.granularity=$granularity \
    +algorithm.opsd.signed=true \
    +algorithm.opsd.skills_dir="${AGENTOPSD_REPO_ROOT}/skills/search" \
    +algorithm.opsd.skill_all=$skill_all \
    env.env_name=search \
    env.seed=0 \
    env.max_steps=4 \
    env.rollout.n=$group_size \
    env.history_length=4 \
    env.search.search_url="$SEARCH_URL" \
    env.search.max_concurrent_requests=8 \
    trainer.device="[0,1]" \
    ray_init.num_cpus=16 \
    trainer.critic_warmup=0 \
    trainer.logger="['console','tensorboard']" \
    +ray_init.runtime_env.env_vars.TENSORBOARD_DIR="/root/tf-logs/search_3b/${experiment_name}" \
    +ray_init.runtime_env.env_vars.RAY_num_server_call_thread=4 \
    +ray_init.runtime_env.env_vars.TMPDIR="$TMPDIR" \
    +ray_init.runtime_env.env_vars.SAVE_CGTD_DEBUG="${SAVE_CGTD_DEBUG:-0}" \
    +ray_init.runtime_env.env_vars.SAVE_CGTD_DEBUG_DIR="${SAVE_CGTD_DEBUG_DIR}" \
    trainer.project_name='verl_agent_search' \
    trainer.experiment_name=$experiment_name \
    trainer.ray_wait_register_center_timeout=600 \
    trainer.nnodes=1 \
    trainer.default_local_dir="${OUTPUT_DIR}/checkpoints" \
    +trainer.adapter_only_checkpoint=true \
    trainer.save_freq=50 \
    trainer.resume_mode=auto \
    trainer.test_freq=150 \
    trainer.total_training_steps=150 \
    trainer.val_before_train=False "$@"
