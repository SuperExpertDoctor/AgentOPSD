# CommerceAgentBench offline text adapter

This is a restricted training interface for **four default tasks and two
opt-in PDF text tasks**, not a full-suite evaluation. It uses the original public instructions, workspace
files, deterministic verifiers and `bench_core/reward.py` from
[CommerceAgentBench d38bd17](https://github.com/Accio-org/CommerceAgentBench/tree/d38bd1711aa3926653452458a1be02c1efd12930).
No browser, model shell, network, Docker, LLM judge or external service is
available. Other task IDs are rejected. Scores are not leaderboard results.

## Setup

From the AgentOPSD root, with the training environment activated:

```bash
export COMMERCEAGENTBENCH_ROOT="${AGENTOPSD_ROOT:-$HOME}/datasets/CommerceAgentBench"
git clone --filter=blob:none --sparse https://github.com/Accio-org/CommerceAgentBench.git "$COMMERCEAGENTBENCH_ROOT"
git -C "$COMMERCEAGENTBENCH_ROOT" switch --detach d38bd1711aa3926653452458a1be02c1efd12930
git -C "$COMMERCEAGENTBENCH_ROOT" sparse-checkout set bench_core \
    datasets_domain_v1/file/commerce-ops/search-ad-bid-optimization \
    datasets_domain_v1/file/commerce-ops/thailand-gadgets-1111-promo-plan \
    datasets_domain_v1/file/commerce-ops/lc-eco-tote-discrepancy-audit \
    datasets_domain_v1/cli/commerce/skincare-order-reconciliation
python -m examples.data_preprocess.commerceagentbench
bash examples/agentopsd_trainer/run_commerceagentbench_0_8b.sh --preflight
```

The first check runs every selected verifier with an empty submission. The
second exercises the trainer's grouped reset, list and finish without loading
the model. Omit `--preflight` to train with the shared single-GPU launcher.
Set `HISTORY_LENGTH=0` to omit prior pairs; the default is two. The current
observation and task instruction are always rendered separately. Independent
rollouts within a group start with the same task and read-only inputs, but
have different output dictionaries, scores and histories.

The default pool contains the four IDs below. To restrict it, set
`COMMERCEAGENTBENCH_TASKS` to a comma-separated list of IDs:

- `file-commerce-ops-search-ad-bid-optimization`
- `file-commerce-ops-thailand-gadgets-1111-promo-plan`
- `file-commerce-ops-lc-eco-tote-discrepancy-audit`
- `cli-commerce-skincare-order-reconciliation`

## Optional PDF tasks

Both tasks have text-layer PDFs and one JSON deliverable. The same `read`
action returns extracted text with page numbers. Scans and image-only
evidence are unsupported. The original four tasks do not require `pypdf`.

```bash
python -m pip install pypdf
git -C "$COMMERCEAGENTBENCH_ROOT" sparse-checkout add \
    datasets_domain_v1/file/logistics/cargo-insurance-multiparty-allocation \
    datasets_domain_v1/file/commerce-ops/multilang-rfq-contradiction-extract
export COMMERCEAGENTBENCH_TASKS=file-logistics-cargo-insurance-multiparty-allocation,file-commerce-ops-multilang-rfq-contradiction-extract
python -m examples.data_preprocess.commerceagentbench
MAX_STEPS=40 bash examples/agentopsd_trainer/run_commerceagentbench_0_8b.sh --preflight
```

The cargo task requires `outputs/insurance_settlement.json`; the multilingual
RFQ task requires `outputs/rfq_analysis.json`. Allow 40 steps for training:
reading every input once takes about 19 and 22 steps respectively. Unset
`COMMERCEAGENTBENCH_TASKS` to restore the four-task default.

## Ray configuration

Generate the default 16 train and 4 validation slots with
`python -m examples.data_preprocess.commerceagentbench --local-dir "$HOME/datasets/cab-slots"`.
Use these overrides alongside the existing AgentOPSD model, optimizer and
distributed training settings:

```bash
data.train_files="$HOME/datasets/cab-slots/train.parquet" \
data.val_files="$HOME/datasets/cab-slots/test.parquet" \
data.train_batch_size=16 data.val_batch_size=4 \
data.max_prompt_length=8192 data.max_response_length=512 \
data.truncation=left data.return_raw_chat=True \
env.env_name=CommerceAgentBench env.rollout.n=4 env.history_length=2 env.max_steps=40 \
+algorithm.opsd.skills_dir=skills/commerceagentbench
```

New slot files supply per-row `env_kwargs` so the manager follows the actual
validation batch size, including the last partial batch or the whole dataset
when `data.val_batch_size=null`. Regenerate older slot files if necessary.
The keys
`env.commerceagentbench.task_ids` and `env.commerceagentbench.eval_task_ids`
accept separate lists; by default validation samples from the same pool,
not a held-out split.

## Actions and rewards

Submit one JSON object per turn in an `<action>` block. For example:

```text
<action>{"tool":"list"}</action>
<action>{"tool":"read","path":"workspace/lc_document.txt","offset":0}</action>
<action>{"tool":"write","path":"outputs/discrepancy_audit.json","content":"{}","append":false}</action>
<action>{"tool":"finish"}</action>
```

Reads return up to 2,400 characters. Writes are limited to the task's exact
deliverable names and 1 MiB each. Append allows longer files to be built in
chunks. Invalid actions consume a turn. Finish or the final step runs the
hash-checked verifier in a fresh temporary directory with only the selected
outputs and a 60-second timeout. No check reasons are returned to the policy.
Malformed deliverables that cause an uncaught parser error receive zero and
set `verifier_error`; runtime failures raise an exception.

Only the terminal step pays reward. The manager defaults to the benchmark's
binary all-checks result. The single-GPU training script selects `capacity`
(the official fraction of passed checks) for a less sparse learning signal.
Set `COMMERCEAGENTBENCH_REWARD=binary` to use the strict score. `won` is always binary.

Run `python -m pytest -q tests/test_commerceagentbench.py` with the checkout
variable set to include the real-verifier tests.
