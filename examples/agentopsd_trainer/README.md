# Qwen3.5-0.8B on one GPU

The `run_*_0_8b.sh` scripts use Transformers, PEFT and the repository's
signed token-level OPSD advantages. They do not start Ray, vLLM or a
separate teacher server. The same trainable policy is evaluated with skill
context for the teacher and without it for the student. The KL reference
is the frozen base model. Existing 3B/7B scripts keep their own runtime.

## Preflight and launch

From the project root on the training server:

```bash
export AGENTOPSD_ROOT="$(dirname "$PWD")"
bash examples/agentopsd_trainer/run_webshop_0_8b.sh --preflight
BATCH_SIZE=2 GROUP_SIZE=2 bash examples/agentopsd_trainer/run_alfworld_0_8b.sh --preflight
bash examples/agentopsd_trainer/run_commerceagentbench_0_8b.sh --preflight
bash examples/agentopsd_trainer/run_ecommercebench_0_8b.sh --preflight
```

Preflight hides CUDA and checks grouped reset and real environment steps.
It does not load the model, train, or establish that a GPU is available.
By default the launcher uses `$AGENTOPSD_ROOT/conda/envs/agent_train`,
`$AGENTOPSD_ROOT/weights/Qwen3.5-0.8B` and device 7. Override these with
`AGENTOPSD_PYTHON_ENV`, `MODEL_PATH` and `CUDA_VISIBLE_DEVICES`.
WebShop uses the local small catalogue, Lucene index and Java 11.
The 0.8B launcher looks for the small catalogue under
`$AGENTOPSD_ROOT/datasets/webshop` or its `data/` subdirectory and picks
up an `indexes/` folder alongside the JSON files. To select other locations,
set `WEBSHOP_DATA_DIR` and `WEBSHOP_INDEX_DIR`. If unset and no catalogue
or index is found there, the original WebShop package paths still apply.
Each checkout writes its own `checkpoints/` directory unless `OUTPUT_DIR`
is supplied.
ALFWorld expects the text games under `$AGENTOPSD_ROOT/datasets/alfworld`.
[CommerceAgentBench](../../agent_system/environments/env_package/commerceagentbench/README.md)
supports four offline tasks and two optional PDF tasks, not full-suite evaluation.
[E-CommerceBench](../../agent_system/environments/env_package/ecommercebench/README.md)
uses Qwen's store simulator. Use `--interactive` instead of `--preflight`
to play an episode without loading a model. Supplier replies are offline by default.
Search requires a separate `SEARCH_TRAIN_DATA` parquet and `SEARCH_URL` retriever.

For a new run, **only when the GPU is available**:

```bash
run="webshop-$(date +%Y%m%d-%H%M%S)"
out="$PWD/checkpoints/$run"
log="$AGENTOPSD_ROOT/setup/agentopsd/$run.log"
mkdir -p "$(dirname "$log")"
tmux -L agentopsd new-session -d -s "$run" \
    "CUDA_VISIBLE_DEVICES=7 OUTPUT_DIR='$out' bash examples/agentopsd_trainer/run_webshop_0_8b.sh >'$log' 2>&1"
tmux -L agentopsd new-session -d -s "watch-$run" \
    "python3 examples/agentopsd_trainer/monitor.py '$run' '$out' '$log' --gpu 7 >'${log%.log}.watch.log' 2>&1"
```

The monitor samples every 20 seconds and records progress, GPU use, stalls,
missing checkpoints and exit state. It never restarts a process or contacts
an external service. Inspect `$out/metrics.jsonl` after the first update.

## Batch sizes and checkpoints

WebShop starts 20 goals with 8 independent trajectories each. Live slots are
batched by action type and prompt length, up to 160 per forward pass.
`MICRO_BATCH_SIZE=32` controls gradient accumulation, not the number of goals.
An OOM halves the affected batch limit. A backward retry discards partial
gradients first; optimizer steps are not replayed. Zero-gradient batches
do not advance the update counter.

Search pages ask for a query directly. Product pages sample among legal
click labels, excluding the no-op Search button. A one-token click has zero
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
`adapter_model.safetensors` and `adapter_config.json`, not the base model.
Pass `--adapter /path/to/checkpoint-N` to start a new run from an adapter.
This resets AdamW, RNG and update numbering; it is not a full-state resume.
