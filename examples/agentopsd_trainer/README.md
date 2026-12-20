# Qwen3 and Qwen3.5 on one GPU

The single-GPU launchers use Transformers, PEFT and the repository's
signed OPSD advantages. ALFWorld defaults to turn-level credit. WebShop and
Search default to token-level credit. These scripts run without Ray, vLLM or a
separate teacher server. The same trainable policy is evaluated with skill
context for the teacher and without it for the student. The KL reference
is the frozen base model. Existing 3B/7B scripts keep their own runtime.
The single-GPU policy uses Qwen's chat template with thinking disabled.
ALFWorld and WebShop place the action protocol in the system message
and the current observation in the user message. Skills only enter the
teacher's system message. Only sampled response tokens contribute to loss.

## Preflight and launch

ALFWorld, WebShop and Search each have matching `run_<task>_<size>.sh` and
`eval_<task>_<size>.sh` scripts. Store each model and tokenizer together
in its own directory under `$AGENTOPSD_ROOT/weights`.

| Size | Model directory | WebShop training script |
| --- | --- | --- |
| `0_8b` | `Qwen3.5-0.8B` | `run_webshop_0_8b.sh` |
| `1_7b` | `Qwen3-1.7B` | `run_webshop_1_7b.sh` |
| `2b` | `Qwen3.5-2B` | `run_webshop_2b.sh` |

Use the corresponding suffix when overriding `MODEL_PATH`. The local
Transformers configuration selects the decoder architecture. LoRA targets
only text decoder layers, including linear attention where present.

### Tuning one experiment

Edit the matching script directly. Each training script contains its own
weights, rollout and learner batch sizes, token limits, learning rate, LoRA,
loss coefficients, update budget, and seed. Changing the defaults in
`run_webshop_2b.sh` affects only future WebShop 2B launches.
`single_gpu.bash` handles the runtime environment and checkpoint lookup.

For one run, environment variables override script defaults. Explicit CLI
flags take precedence over those values. When changing the group count or
size, set `BATCH_SIZE` and `GROUP_SIZE` in the environment so that the
script can recompute the rollout size before invoking Python.

```bash
LR=5e-6 MICRO_BATCH_SIZE=32 bash examples/agentopsd_trainer/run_webshop_2b.sh
```

Each evaluation script sets its own `EVAL_BATCH_SIZE` and `EVAL_SEED`.
The evaluator reads the original model path, step limits, context lengths
and temperature from the checkpoint's training run. The run's `config.json`
records launch settings, while `metrics.jsonl` records the batch sizes
actually used after any memory retries.

## Running a preflight check

From the project root on the training server:

```bash
export AGENTOPSD_ROOT="$(dirname "$PWD")"
bash examples/agentopsd_trainer/run_webshop_0_8b.sh --preflight
BATCH_SIZE=2 GROUP_SIZE=2 bash examples/agentopsd_trainer/run_alfworld_0_8b.sh --preflight
BATCH_SIZE=1 GROUP_SIZE=2 bash examples/agentopsd_trainer/run_search_0_8b.sh --preflight
bash examples/agentopsd_trainer/run_commerceagentbench_0_8b.sh --preflight
bash examples/agentopsd_trainer/run_ecommercebench_0_8b.sh --preflight
```

Preflight hides CUDA and checks grouped reset and real environment steps.
It does not load the model, train, or establish that a GPU is available.
By default the launcher uses `$AGENTOPSD_ROOT/conda/envs/agentopsd`,
the selected weights and device 0. Override these with
`AGENTOPSD_PYTHON_ENV`, `MODEL_PATH` and `CUDA_VISIBLE_DEVICES`.
TensorBoard events go to `${TENSORBOARD_DIR:-$HOME/tf-logs}/<env>_<size>/<run>`.
Checkpoints and metrics go to `checkpoints/<env>_<size>/<run>` in the project.
The launcher keeps temporary files and runtime caches under
`$AGENTOPSD_ROOT/tmp` and `$AGENTOPSD_ROOT/cache` unless overridden.
On AutoDL check `readlink -f /root/autodl-fs` before copying anything:
when it points into `/root/autodl-tmp`, the project, datasets and checkpoints
are already on the local disk. Preserve the queue's `OUTPUT_DIR` for resume
and back up completed runs to independent storage before releasing the instance.
WebShop uses the local small catalogue, Lucene index and Java 11.
ALFWorld expects the text games under `$AGENTOPSD_ROOT/datasets/alfworld`.
[CommerceAgentBench](../../agent_system/environments/env_package/commerceagentbench/README.md)
supports four offline tasks and two optional PDF tasks, not full-suite evaluation.
[E-CommerceBench](../../agent_system/environments/env_package/ecommercebench/README.md)
uses Qwen's store simulator. Use `--interactive` instead of `--preflight`
to play an episode without loading a model. Supplier replies are offline by default.
Search requires a separate `SEARCH_TRAIN_DATA` parquet and `SEARCH_URL` retriever.

### Search on one GPU

The Search 0.8B launcher defaults to 150 updates. The 1,000-update run
used these overrides in addition to the local retrieval service:

```bash
BATCH_SIZE=32 GROUP_SIZE=8 ROLLOUT_BATCH_SIZE=256 MICRO_BATCH_SIZE=32 \
    MAX_UPDATES=1000 MAX_NEW_TOKENS=128 \
    bash examples/agentopsd_trainer/run_search_0_8b.sh
```

`run_search_0_8b.sh` asks Qwen for one line per turn, limited to 64 new
tokens. The first prompt requests a Wikipedia query. After retrieval the
model can answer or request another lookup, with the final turn reserved
for answering. The adapter maps `Search:` and `Answer:` lines to native
Search-R1 actions. Direct answers still receive the native exact-match
score. The default Search invalid-action penalty is zero so an all-wrong
group gives no advantage for formatting alone. Set `INVALID_ACTION_PENALTY`
to override it. Other tasks keep their default of 0.1.

Each rollout logs `train/search_requests` and `train/searches_with_docs`.
The first counts submitted queries and the second counts replies with
documents. Both `train/retrieval_episode_rate` and
`train/retrieved_correct_rate` use **all trajectories** as the denominator.
The former counts trajectories receiving documents at least once. The
latter also requires an exact match. Neither metric adds a search bonus.

For a new run, **only when the GPU is available**:

```bash
run="webshop-$(date +%Y%m%d-%H%M%S)"
out="$PWD/checkpoints/$run"
log="${TENSORBOARD_DIR:-$HOME/tf-logs}/webshop_0_8b/$run/train.log"
mkdir -p "$(dirname "$log")"
tmux -L agentopsd new-session -d -s "$run" \
    "CUDA_VISIBLE_DEVICES=0 OUTPUT_DIR='$out' bash examples/agentopsd_trainer/run_webshop_0_8b.sh >'$log' 2>&1"
tmux -L agentopsd new-session -d -s "watch-$run" \
    "python3 examples/agentopsd_trainer/monitor.py '$run' '$out' '$log' --gpu 0 >'${log%.log}.watch.log' 2>&1"
```

The monitor samples every 20 seconds and records progress, GPU use, stalls,
missing checkpoints and exit state. It never restarts a process or contacts
an external service. Inspect `$out/metrics.jsonl` after the first update.

## Batch sizes and checkpoints

Each training script specifies its own OPSD settings. The default GRPO
advantage is scaled by the signed belief multiplier. Set GRANULARITY to
turn or token. V0_PRIOR, MULT_LAMBDA, MULT_BAND, BELIEF_MULT, SIGNED,
SKILLS_DIR and SKILL_ALL control belief updates and teacher context.
Turn credit uses the complete ordered trajectory before gradient accumulation.
Single-GPU runs use one AdamW update per rollout. USE_KL_LOSS controls the
reference term. KL_LOSS_TYPE defaults to low_var_kl. KL_COEF defaults to 0.01
for ALFWorld and WebShop and 0.001 for Search. To continue an existing
experiment, preserve its coefficient and granularity as environment overrides.

ALFWorld uses 16 tasks with 8 trajectories each, up to 50 turns per
trajectory. TextWorld runs 128 independent workers. Each seeded game draw
is repeated across one group. ALFWorld's native `dqn` environment setting
omits the unused DAgger expert; it does not change the OPSD learner.
The policy samples up to 128 actions at once. Learner microbatches contain
up to 128 turns for 0.8B and 64 for 1.7B and 2B. The update includes all turns, including
the last partial microbatch, and uses a single global response-token mean.
`valid_action_ratio` measures action format. `admissible_action_ratio`
measures projected commands present in the preceding state's legal list.
Only the format check contributes to the existing invalid-action penalty.

WebShop groups live sessions by action type and prompt length. At 0.8B it
uses 24 goals with 8 sessions each, up to 192 decisions per rollout forward
and 48 turns per learner microbatch. The 1.7B and 2B launchers start with
32 goals, 8 sessions each, up to 256 decisions per forward and 64 turns per
microbatch. Each update still covers every active turn from the whole rollout.

For both tasks, `ROLLOUT_BATCH_SIZE` defaults to `BATCH_SIZE * GROUP_SIZE`.
`MICRO_BATCH_SIZE` controls gradient accumulation, not the number of goals.
The rollout and update phases report separate peak allocated memory (decimal GB).
`update_turns_per_second` excludes environment sampling and checkpoint writes.
An OOM halves the affected batch limit. A backward retry discards partial
gradients first; optimizer steps are not replayed. Zero-gradient batches
do not advance the update counter.

Search pages ask for a query directly. Product pages sample among legal
click labels, excluding the no-op Search button. In token mode a one-token click has zero
within-turn variance, so its signed OPSD multiplier is exactly one; only
the sequence advantage and KL are needed. Multi-token queries still use
the privileged teacher. `teacher_delta_abs_mean` is averaged over the
`teacher_tokens` actually evaluated. The default history is two prior
observation/action pairs for WebShop, ALFWorld and CommerceAgentBench.

WebShop preserves the native 0 to 1 partial reward. `valid_action_ratio`
counts legal actions, `positive_purchase_rate` counts trajectories with
any credit, and `perfect_purchase_rate` counts only exact matches. None
is a held-out test result. Evaluate exact matches on separate tasks before
deciding whether to collect demonstrations for SFT.

The default rank-16 LoRA adapter is saved at update 1, every `SAVE_EVERY`
updates (default 5), and the last update. Each `checkpoint-N` contains
`adapter_model.safetensors`, `adapter_config.json` and `optimizer.pt`, not
the base model. Use `--resume-from /path/to/checkpoint-N` to continue with
update N+1 of the same task. `--max-updates` counts total updates, not
additional ones. Older adapter-only checkpoints restore the update number
but start a fresh AdamW. Neither path restores environment or RNG state.
Pass `--adapter /path/to/checkpoint-N` to start a new run from an adapter.
This resets AdamW, RNG and update numbering; it is not a full-state resume.

## Paired evaluation on one GPU

Use the training environment and dataset setup. From the repository root, run
the entry point for each task. Search requires a working retrieval service
at `SEARCH_URL` and both processed parquet files in `SEARCH_DATA`.

```bash
bash examples/agentopsd_trainer/eval_alfworld_0_8b.sh
bash examples/agentopsd_trainer/eval_webshop_0_8b.sh
bash examples/agentopsd_trainer/eval_search_0_8b.sh
```

Each launcher selects the latest completed run for the task and model size with an adapter at its
configured final update. Set `CHECKPOINT` to select another checkpoint.
Keep the run configuration and WebShop training logs with the checkpoints.
Override parallelism with `EVAL_BATCH_SIZE`. For a short test use
`EVAL_RUN=smoke bash examples/agentopsd_trainer/eval_search_0_8b.sh --limit 4`.

The frozen adapter and its base model each attempt every selected case once
using greedy student decoding, the training chat template and the same step
and token budgets. Teacher skills are excluded. Rates are per episode except
for action validity and admissibility, which are per active decision.

- ALFWorld reports success for seen and unseen evaluation games separately
  and by task type. A win has score 1.
- WebShop uses synthetic goals 0 through 499 with seed 42. It reports mean
  native reward, positive purchase rate and perfect purchase rate (success).
  The clean subset excludes catalogue goal positions sampled in training,
  reconstructed from seeds and logged draws across resumed runs.
- Search scores every test row by native exact match and reports breakdowns
  by source. The clean subset keeps the first occurrence of each question
  absent from train after lowercasing and collapsing whitespace.

`outputs/evaluation/<task>_<size>/<run>/` holds evaluation settings, per-split
paired batch results and final `summary.json` files. Score deltas are adapter
minus base. The paired standard error uses sample standard deviation divided
by the square root of the episode count. TensorBoard uses
`$TENSORBOARD_DIR/evaluation` (default `~/tf-logs/evaluation`) with completed
episode pairs on the horizontal axis. Rerun the same command to reuse complete
batches. Set a new `EVAL_RUN` when changing the inputs or settings.
