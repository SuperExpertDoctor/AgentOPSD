# E-CommerceBench in AgentOPSD

This adapter runs the [QwenLM/E-CommerceBench simulator](https://github.com/QwenLM/E-CommerceBench/tree/b84678071c424fc94713b0a9e1ae86c519bd74c7).
It is independent of the Accio CommerceAgentBench file tasks. The server
checkout (including the CSV data, tools, CLI and license) is in
`$AGENTOPSD_ROOT/datasets/E-CommerceBench`. No Docker or GPU is
needed for environment interaction.

## Play or preflight

From the AgentOPSD root:

```bash
bash examples/agentopsd_trainer/run_ecommercebench_0_8b.sh --interactive
```

Send one JSON object per line. The following actions use the same shop:

```jsonl
{"tool":"open_store","arguments":{"store_type":"beauty","store_name":"My shop"}}
{"tool":"check_balance"}
{"tool":"market_search","arguments":{"category":"Beauty Devices"}}
{"tool":"supplier_search","arguments":{"category":"Beauty Devices"}}
{"tool":"chatbox","arguments":{"uid":"novaexpress.sup-0248@wholesale.com","content":"Please send your catalog."}}
{"tool":"chatbox","arguments":{"uid":"novaexpress.sup-0248@wholesale.com","negotiate":{"sku_id":"7215bb8b8489","action":"offer","price":300,"quantity":5}}}
{"tool":"wait_for_next_day","arguments":{"current_day":"2026-01-01"}}
```

Use the current date from the prompt on each subsequent wait. A supplier
accepting an offer places an order immediately. To accept a counteroffer,
use `"action":"accept"` and the exact returned price in the negotiation.
The adapter converts `negotiate` to the official fenced message format;
the original `content` form is also supported. Use `:tools`, `:full`,
`:reset` and `:quit` to list tools, inspect the full response, reset the
simulation or exit. For a full year, add `--max-days 365 --max-steps 4096`.

```bash
bash examples/agentopsd_trainer/run_ecommercebench_0_8b.sh --preflight
```

Preflight opens stores, checks balances and advances a day in eight slots
(2 groups of 4). It loads no policy. To start LoRA training when the GPU is
available, omit `--preflight`. The 0.8B launcher defaults to 30 days, 80
calls, 2 past observation/action pairs, an 8192-token prompt limit and a
256-token action limit. Override with `ECOMMERCEBENCH_MAX_DAYS`, `MAX_STEPS`,
`HISTORY_LENGTH`, `MAX_PROMPT_LENGTH` and `MAX_NEW_TOKENS`, respectively.
Thirty days allow time for procurement, delivery, sales and settlement;
an unfinished episode is still finalized when the action budget runs out.

## Python interface

Set `ECOMMERCEBENCH_ROOT` to the checkout or pass `root=` explicitly.

```python
from agent_system.environments.env_package.ecommercebench import make_manager

env = make_manager(seed=42, max_days=21, max_steps=80, history_length=2)
try:
    obs, infos = env.reset()
    obs, rewards, dones, infos = env.step(['<action>{"tool":"check_balance"}</action>'])
    print(obs["anchor"][0], infos[0]["date"])
finally:
    env.close()
```

Each slot owns one simulator, including its cash, inventory, supplier
relationships and random stream. Only group members start with identical
seeds. The model sees a bounded view in `obs["text"]`; `obs["anchor"]`
contains the full current tool result without earlier turns. Filter broad
catalog queries by store type or category. 17 business tools are exposed.
Long-term notes and chat history retrieval are disabled to keep the same
short-memory policy as the other environments. Malformed actions consume
a turn. Finished slots cannot earn another reward.

The default Python reward is the terminal asset multiplier. The launcher
uses `ECOMMERCEBENCH_REWARD=return` (multiplier minus 1). Set it to
`multiplier` for the raw score. Both modes call the upstream final-state
settlement, including pending returns, and report `info["asset_multiplier"]`.
`won` means ending above the initial CNY 100,000. An exact break-even is
not a win. Intermediate rewards are zero.

## Supplier modes

The default `ECOMMERCEBENCH_SUPPLIER_MODE=offline` never contacts an API.
It renders the simulator's catalog, negotiation decisions and supplier
pitches using local templates. VIP consent uses a conservative explicit
phrase, e.g. "I agree to pay the VIP fee." Pricing, procurement, fraud
outcomes, delivery, sales, shipping, returns and settlement run upstream.
This is a training variant, not an official leaderboard evaluation.

Set `ECOMMERCEBENCH_SUPPLIER_MODE=official` and provide `GPT_API_KEY` in
the process environment to enable upstream NPC responses and VIP intent
classification. Optional: `GPT_BASE_URL` and `NPC_MODEL`. This sends chat
and simulation data to the configured model service and may incur charges.
For the original agent, tool and memory protocol use the upstream
`run.py` directly with its own provider configuration.

## Reproduce setup and tests

On another machine use Python 3.10+ with AgentOPSD installed:

```bash
export ECOMMERCEBENCH_ROOT="$HOME/datasets/E-CommerceBench"
git clone https://github.com/QwenLM/E-CommerceBench.git "$ECOMMERCEBENCH_ROOT"
git -C "$ECOMMERCEBENCH_ROOT" switch --detach b84678071c424fc94713b0a9e1ae86c519bd74c7
python -m pip install -r "$ECOMMERCEBENCH_ROOT/requirements.txt" 'jsonschema>=4'
PYTHONHASHSEED=0 python -m pytest -q tests/test_ecommercebench*.py
```

The market replay test exercises 21 days of a shop, including an order,
stocking and seven shipments. Its fixed-seed final balance is checked
against a direct simulator run. It is a scripted regression test, not
a model score.

For Ray, generate slots with
`python -m examples.data_preprocess.ecommercebench --local-dir "$HOME/datasets/ecommercebench-slots"`.
The server already has them under `datasets/ecommercebench-slots`. Use the
following overrides with an existing Ray AgentOPSD model configuration:

```bash
data.train_files="$HOME/datasets/ecommercebench-slots/train.parquet" \
data.val_files="$HOME/datasets/ecommercebench-slots/test.parquet" \
data.train_batch_size=2 data.val_batch_size=4 data.max_prompt_length=8192 \
data.max_response_length=256 data.truncation=left data.return_raw_chat=True \
env.env_name=E-CommerceBench env.history_length=2 env.max_steps=80 env.rollout.n=4 \
env.ecommercebench.max_days=30 env.ecommercebench.reward_mode=return \
+algorithm.opsd.skills_dir=skills/ecommercebench
```
