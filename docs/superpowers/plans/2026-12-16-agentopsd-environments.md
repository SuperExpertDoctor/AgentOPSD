# AgentOPSD environments implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Run Qwen3.5-0.8B LoRA on WebShop on GPU 7 and add CommerceAgentBench with the same recent-history semantics.

**Architecture:** Preserve the Ray trainer and environment manager protocol. Use a single-GPU Transformers/PEFT path for the newer agent_train runtime, reusing AgentOPSD advantage logic. Keep the benchmark task sandbox separate from the GPU process.

**Tech Stack:** Python 3.12, PyTorch, Transformers, PEFT, Bash, upstream CommerceAgentBench.

## Constraints

Keep Stage2 and other workloads running. Do not stop the identified Judge until CPU preflight succeeds. Restrict model actions to isolated environments. Keep data under the user's datasets directory. Never downgrade the shared training stack.

### Task 1: Training

- [x] Test the missing update, teacher and checkpoint paths in verl/trainer/ppo/opsd_ray_trainer.py and restore them following the sibling RLSD trainer.
- [x] Exercise grouping, token masking, recursive weighting and adapter saves in tests before implementing examples/agentopsd_trainer/train_single_gpu.py.
- [x] Verify nonempty LoRA weights and finite metrics on the first updates.

### Task 2: CommerceAgentBench

- [x] Check reset, actions, terminal reward, isolation, history truncation, and invalid actions with a fixture backend.
- [x] Implement agent_system/environments/env_package/commerceagentbench and register it in env_manager.py and ppo_trainer.yaml.
- [x] Add run_commerceagentbench_0_8b.sh and preflight the official runtime before starting a model.

### Task 3: Deployment

- [x] Prepare WebShop and ALFWorld dependencies and datasets. Test reset and step without a GPU.
- [x] Add run_webshop_0_8b.sh, run_alfworld_0_8b.sh, run_search_0_8b.sh; check Bash syntax and launch arguments.
- [x] Verify the exact tmux pane, process and GPU again before the handoff. Monitor progress, failures and LoRA files; record unresolved issues.

## Verification on 2026-12-16

- The agent_train CPU test selection passed 64 tests. Real preflights covered
  WebShop (160 slots), ALFWorld (4), and the restricted CommerceAgentBench
  tasks (32 default slots and 4 optional PDF slots). The full Docker suite,
  a live Search retriever and a distributed Ray job were not run.
- With adapters disabled, 8 training goals with 4 samples each produced
  1/32 valid first searches with the old XML prompt and 32/32 using direct
  queries. A seven-turn diagnostic had 203/204 valid actions, 11 purchases,
  9 with positive reward and 0 perfect purchases. This diagnoses the action
  interface, not held-out performance. No demonstration SFT was run.
- Run webshop-native-1550 continued from the first older adapter with a new
  optimizer. Its first update had 1,895/1,903 valid actions, 54/160 positive
  scores, mean reward 0.12565 and pre-clipping gradient norm 1.37844.
  All 264 LoRA tensors were finite and changed. Update 2 started. The
  perfect-purchase metric and one-token teacher optimization were added
  after launch, so they apply to future processes only.
