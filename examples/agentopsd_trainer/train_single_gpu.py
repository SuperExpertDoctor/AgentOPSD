"""Single-GPU AgentOPSD for local Qwen3 and Qwen3.5 checkpoints."""

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

# Keep dependency availability probes from opening a CUDA context during CPU staging.
os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
# Import only the pure PPO helpers: importing verl itself initializes the distributed runtime.
sys.path.insert(0, str(ROOT / "verl" / "trainer"))
try:
    from ppo.opsd_utils import SkillProvider, compute_opsd_token_advantage
finally:
    sys.path.pop(0)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", required=True,
                        choices=["webshop", "alfworld", "search", "commerceagentbench", "ecommercebench"])
    parser.add_argument("--model", type=Path)
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--adapter", type=Path, help="Start a new run from a local LoRA adapter.")
    initial.add_argument("--resume-from", type=Path, help="Continue a saved checkpoint-N toward max-updates.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--tensorboard-dir", type=Path, help="Per-run event directory.")
    parser.add_argument("--preflight", action="store_true", help="Exercise reset and step without loading a model.")
    parser.add_argument("--wait-for-gpu-file", type=Path, help="After CPU staging, wait up to 15 min for this file.")
    parser.add_argument("--batch-size", type=int, default=2, help="Number of prompt groups.")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--history-length", type=int, default=2)
    parser.add_argument("--max-updates", type=int, default=100)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--rollout-batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-prompt-length", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--kl-coef", type=float, default=0.001)
    parser.add_argument("--invalid-action-penalty", type=float)
    args = parser.parse_args(argv)
    # An all-wrong Search group must not reward guesses for formatting alone.
    if args.invalid_action_penalty is None:
        args.invalid_action_penalty = 0.0 if args.env == "search" else 0.1
    if not args.preflight and (args.model is None or args.output_dir is None):
        parser.error("--model and --output-dir are required for training")
    if not args.preflight and args.group_size < 2:
        parser.error("--group-size must be at least 2 for GRPO")
    for key, value in vars(args).items():
        if key in {"seed", "preflight"} or not isinstance(value, (float, int)):
            continue
        allow_zero = key in {"history_length", "kl_coef", "invalid_action_penalty"}
        if not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
            parser.error(f"invalid --{key.replace('_', '-')}: {value}")
    return args


def load_skills(args):
    return SkillProvider(str(ROOT / "skills" / args.env), skill_all=False)


def reset(args, env, *, indices=None):
    obs, infos = env.reset(kwargs={} if indices is None else {"indices": indices})
    texts = obs["text"]
    size = args.batch_size * args.group_size if indices is None else len(indices)
    if len(texts) != size or len(infos) != size or not all(isinstance(t, str) and t for t in texts):
        raise RuntimeError(f"Expected {size} non-empty observations and info records")
    if any(texts[i] != texts[i - i % args.group_size] for i in range(size)):
        raise RuntimeError("GRPO slots within one group did not reset to the same task")
    return obs, infos


def preflight(args, env):
    skills = load_skills(args)
    obs, infos = reset(args, env)
    size = len(obs["text"])

    def next_day(info):
        action = {"tool": "wait_for_next_day", "arguments": {"current_day": info["date"]}}
        return f"<action>{json.dumps(action)}</action>"

    actions = {
        "webshop": ["blue shirt"],
        "alfworld": ["<action>look</action>"],
        "search": ["Search: capital of France"],
        "commerceagentbench": ['<action>{"tool":"list"}</action>', '<action>{"tool":"finish"}</action>'],
        "ecommercebench": [
            '<action>{"tool":"open_store","arguments":{"store_type":"fashion","store_name":"Preflight"}}</action>',
            '<action>{"tool":"check_balance","arguments":{}}</action>',
            next_day,
        ],
    }
    for action in actions[args.env]:
        texts = [action(info) for info in infos] if callable(action) else [action] * size
        obs, rewards, dones, infos = env.step(texts)
        if any(len(values) != size for values in (obs["text"], rewards, dones, infos)):
            raise RuntimeError("Unexpected batch shape in environment step")
        if not all(math.isfinite(float(r)) for r in rewards) or not all(bool(i["is_action_valid"]) for i in infos):
            raise RuntimeError(f"Invalid preflight transition: {action}")
        if all(dones):
            break
    return {"preflight": "ok", "env": args.env, "slots": size, "skills": len(skills.skill_contents),
            "done": sum(bool(done) for done in dones), "reward_mean": float(np.mean(rewards))}


@dataclass
class Turn:
    slot: int
    prompt: list[int]
    teacher: list[int]
    response: list[int]
    valid: bool
    candidates: list[int] | None = None
    admissible: bool = False
    retrieved: bool = False


SYSTEM_PROMPTS = {
    "alfworld": (
        "Choose one listed command that advances the task. "
        "Respond only with <action>command</action>."
    ),
    "webshop": (
        "Follow the WebShop goal. Reply with only the requested search keywords or "
        "one available click label."
    ),
}


def qwen_prompt(tokenizer, system, text):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": text})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def prompts(tokenizer, skills, text, info, limit, system):
    student = qwen_prompt(tokenizer, system, text)
    head = limit // 3
    tail = limit - head
    if skills is None:
        # Evaluation and single-token clicks only need student-visible context.
        if len(student) > limit:
            student = student[:head] + student[-tail:]
        return student, []

    gamefile = info.get("extra.gamefile")
    if gamefile:
        skill = skills.get_privileged_info(str(gamefile))
    else:
        skill = skills.get_privileged_info_from_data_source(info.get("data_source", "text"), text)
    # Both policies see the same observation. Only the teacher receives skill context.
    teacher = qwen_prompt(tokenizer, f"[Privileged Skill Information]\n{skill}\n\n{system}", text)
    if len(student) > limit:
        # Remove the same middle span of the observation from both prompts.
        extra = len(teacher) - len(student)
        student = student[:head] + student[-tail:]
        teacher = teacher[:extra + head] + teacher[-tail:]
    return student, teacher


def padded(sequences, pad_id, device, left=False):
    width = max(map(len, sequences))
    ids, masks = [], []
    for seq in sequences:
        n = width - len(seq)
        ids.append([pad_id] * n + seq if left else seq + [pad_id] * n)
        masks.append([0] * n + [1] * len(seq) if left else [1] * len(seq) + [0] * n)
    return torch.tensor(ids, device=device), torch.tensor(masks, device=device)


def encode_choices(tokenizer, labels, cache):
    for label in labels:
        if label not in cache:
            ids = tokenizer.encode(label, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Choice label {label!r} must encode to exactly one token")
            cache[label] = ids[0]
    candidates = [cache[label] for label in labels]
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError("Choice labels must map to nonempty, distinct token IDs")
    return candidates


def choice_logits(model, prompts, candidates, pad_id, temperature):
    device = next(model.parameters()).device
    ids, mask = padded(prompts, pad_id, device, left=True)
    labels, valid = padded(candidates, pad_id, device)
    last = model(
        input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp_min(0),
        use_cache=False, logits_to_keep=1,
    ).logits[:, -1, :]
    logits = last.gather(1, labels).float() / temperature
    return labels, logits.masked_fill(~valid.bool(), -torch.inf)


def generate_batch(args, model, prompts, pad_id, stops, candidates=None, *, greedy=False):
    if candidates is not None:
        labels, logits = choice_logits(model, prompts, candidates, pad_id, args.temperature)
        if greedy:
            index = logits.argmax(dim=-1, keepdim=True)
        else:
            index = torch.multinomial(logits.softmax(dim=-1), 1)
        return labels.gather(1, index).tolist()
    ids, mask = padded(prompts, pad_id, next(model.parameters()).device, left=True)
    sampling = {} if greedy else dict(temperature=args.temperature, top_k=0, top_p=1.0)
    output = model.generate(
        input_ids=ids, attention_mask=mask, max_new_tokens=args.max_new_tokens,
        do_sample=not greedy, repetition_penalty=1.0, **sampling,
        pad_token_id=pad_id, eos_token_id=sorted(stops), use_cache=True, logits_to_keep=1,
    )
    return output[:, ids.shape[1]:].tolist()


def recover_oom(phase, batch_size):
    # Only call after leaving the except block: tracebacks can hold the failed batch's tensors.
    gc.collect()
    torch.cuda.empty_cache()
    new_size = batch_size // 2
    print(f"CUDA OOM during {phase}: retrying with batch size {batch_size} -> {new_size}", flush=True)
    return new_size


@torch.no_grad()
def rollout(args, env, model, tokenizer, skills, *, greedy=False, indices=None):
    model.eval()
    obs, infos = reset(args, env, indices=indices)
    size = len(infos)
    returns = [0.0] * size
    active = list(range(size))
    rows = []
    label_cache = {}
    system = SYSTEM_PROMPTS.get(args.env, "")
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, (list, tuple)) else [eos])
    stops.add(tokenizer.eos_token_id)
    stops.discard(None)
    if args.env == "search":
        # Qwen encodes both line breaks as individual tokens. Keep the delimiter
        # in the sampled response for training, but send only the action to SkyRL.
        for delimiter in ("\n", "\n\n"):
            (token,) = tokenizer.encode(delimiter, add_special_tokens=False)
            stops.add(token)
    for turn in range(1, args.max_steps + 1):
        print(f"Rollout turn {turn}/{args.max_steps}: active={len(active)}", flush=True)
        actions = [""] * size
        choices = {
            i: encode_choices(tokenizer, infos[i]["choice_labels"], label_cache) for i in active
            if args.env == "webshop" and infos[i].get("choice_labels")
        }
        # A click's centered one-token advantage has no teacher contribution.
        contexts = {
            i: prompts(
                tokenizer, None if i in choices else skills, obs["text"][i],
                infos[i], args.max_prompt_length, system,
            )
            for i in active
        }
        ordered = sorted(active, key=lambda i: (i in choices, len(contexts[i][0])), reverse=True)
        pending = {}
        start = 0
        while start < len(ordered):
            # Keep constrained click decisions separate from free-form generation.
            finite = start < len(choices)
            stop = len(choices) if finite else len(ordered)
            slots = ordered[start:min(stop, start + args.rollout_batch_size)]
            candidates = [choices[i] for i in slots] if finite else None
            try:
                generated = generate_batch(
                    args, model, [contexts[i][0] for i in slots], tokenizer.pad_token_id, stops, candidates,
                    greedy=greedy,
                )
            except torch.cuda.OutOfMemoryError:
                if len(slots) == 1:
                    raise
            else:
                for i, tokens in zip(slots, generated, strict=True):
                    prompt, teacher = contexts[i]
                    if finite:
                        actions[i] = infos[i]["choice_labels"][choices[i].index(tokens[0])]
                    else:
                        end = next((j for j, token in enumerate(tokens) if token in stops), len(tokens))
                        actions[i] = tokenizer.decode(tokens[:end], skip_special_tokens=False)
                        tokens = tokens[:end + 1]
                    pending[i] = Turn(i, prompt, teacher, tokens, False, choices.get(i))
                start += len(slots)
                continue
            args.rollout_batch_size = recover_oom("generation", len(slots))
        obs, rewards, dones, step_infos = env.step(actions)
        for i in active:
            returns[i] += float(rewards[i])
            pending[i].valid = bool(step_infos[i]["is_action_valid"])
            if args.env == "alfworld":
                pending[i].admissible = step_infos[i]["is_action_admissible"]
            elif args.env == "search":
                pending[i].retrieved = step_infos[i].get("retrieved", False)
            rows.append(pending[i])
            infos[i] = {**infos[i], "choice_labels": None, **step_infos[i]}
        active = [i for i in active if not dones[i]]
        if not active:
            break
    return rows, returns


def group_advantages(rows, returns, group_size, penalty):
    # Match core_algos.compute_grpo_outcome_advantage(compute_mean_std_cross_steps=True).
    scores = torch.tensor([returns[r.slot] - penalty * (not r.valid) for r in rows], dtype=torch.float32)
    groups = torch.tensor([r.slot // group_size for r in rows])
    advantages = torch.empty_like(scores)
    for group in groups.unique():
        indices = groups == group
        values = scores[indices]
        advantages[indices] = 0 if values.min() == values.max() else (values - values.mean()) / (values.std() + 1e-6)
    return scores, advantages


def token_advantages(student, teacher, mask, scores, seq):
    rewards = torch.zeros_like(student).scatter_(1, mask.long().sum(1, keepdim=True) - 1, scores[:, None])
    return compute_opsd_token_advantage(
        token_level_rewards=rewards, student_log_probs=student, teacher_log_probs=teacher,
        response_mask=mask, seq_advantage_per_row=seq, v0_prior=0.5,
        belief_mult=True, signed=True, mult_lambda=0.5, mult_band=0.2,
    )


def log_probs(model, prompts, response, mask, pad_id, temperature, candidates=None):
    if candidates is not None:
        labels, logits = choice_logits(model, prompts, candidates, pad_id, temperature)
        # Normalize over the same legal labels used by the sampler, including for teacher and reference.
        selected = logits.log_softmax(dim=-1).masked_fill(labels != response, -torch.inf)
        return selected.logsumexp(dim=-1, keepdim=True) * mask
    prompt, prompt_mask = padded(prompts, pad_id, response.device, left=True)
    # Position P-1 predicts the first sampled token. Never materialize prompt-vocabulary logits.
    ids = torch.cat((prompt, response[:, :-1]), dim=1)
    attention = torch.cat((prompt_mask, mask[:, :-1]), dim=1)
    logits = model(
        input_ids=ids, attention_mask=attention, position_ids=(attention.cumsum(-1) - 1).clamp_min(0),
        use_cache=False, logits_to_keep=response.shape[1],
    ).logits
    logits = logits.flatten(0, 1).float()
    if temperature != 1.0:
        logits = logits / temperature
    return -F.cross_entropy(logits, response.flatten(), reduction="none").view_as(response) * mask


def accumulate_gradients(args, model, rows, scores, seq, tokens, pad_id):
    device = next(model.parameters()).device
    totals = torch.zeros(4, device=device)
    n_choices = sum(row.candidates is not None for row in rows)
    sections = [
        slice(start, min(end, start + args.micro_batch_size))
        for first, end in ((0, n_choices), (n_choices, len(rows)))
        for start in range(first, end, args.micro_batch_size)
    ]
    count = len(sections)
    for number, section in enumerate(sections, 1):
        if number == 1 or number % 8 == 0 or number == count:
            print(f"Training microbatch {number}/{count}: tokens={tokens}", flush=True)
        batch = rows[section]
        candidates = [r.candidates for r in batch] if batch[0].candidates is not None else None
        response, mask = padded([r.response for r in batch], pad_id, device)
        inputs = [r.prompt for r in batch]
        model.eval()
        with torch.no_grad():
            # A constrained click is one token. Its within-response centered belief
            # increment is exactly zero, so the signed OPSD multiplier is always 1.
            teacher = None if candidates is not None else log_probs(
                model, [r.teacher for r in batch], response, mask, pad_id, args.temperature
            )
            if args.kl_coef:
                with model.disable_adapter():
                    reference = log_probs(model, inputs, response, mask, pad_id, args.temperature, candidates)
        model.train()
        current = log_probs(model, inputs, response, mask, pad_id, args.temperature, candidates)
        old = current.detach()
        sequence_adv = seq[section].to(device)
        if teacher is None:
            adv = sequence_adv[:, None]
        else:
            adv = token_advantages(old, teacher, mask, scores[section].to(device), sequence_adv)
            totals[3] += (teacher - old).abs().sum()
        # One optimizer step per fresh rollout, zero dropout. The on-policy PPO ratio is 1
        # at evaluation but its gradient is d log pi; clipping cannot bind on this first step.
        policy_loss = -((current - old).exp() * adv).sum()
        kl = current.new_zeros(())
        if args.kl_coef:
            log_ratio = reference - current
            kl = ((log_ratio.clamp(max=20).expm1() - log_ratio).clamp(0, 10) * mask).sum()
        loss = (policy_loss + args.kl_coef * kl) / tokens
        loss.backward()
        totals[:3] += torch.stack((policy_loss.detach(), kl.detach(), adv.abs().sum()))

    grad = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True
    ).item()
    pg, kl, mean_adv = (totals[:3] / tokens).tolist()
    teacher_tokens = tokens - n_choices
    delta = totals[3].item() / max(teacher_tokens, 1)
    if not all(math.isfinite(value) for value in (pg, kl, mean_adv, delta)):
        raise FloatingPointError("Non-finite AgentOPSD metrics")
    return grad, pg, kl, mean_adv, delta, teacher_tokens


def update(args, model, optimizer, rows, returns, pad_id):
    scores, seq = group_advantages(rows, returns, args.group_size, args.invalid_action_penalty)
    if not torch.isfinite(scores).all():
        raise ValueError("Environment returned a non-finite score")
    tokens = sum(len(row.response) for row in rows)
    optimizer.zero_grad(set_to_none=True)
    grad = pg = kl = mean_adv = delta = 0.0
    teacher_tokens = 0
    if seq.count_nonzero():
        # Group statistics belong to the original slots. Permute rows and both scalars together.
        order = sorted(range(len(rows)), key=lambda i: (
            rows[i].candidates is not None, len(rows[i].teacher), len(rows[i].prompt), len(rows[i].response)
        ), reverse=True)
        ordered = [rows[i] for i in order]
        scores, seq = scores[order], seq[order]
        while True:
            try:
                grad, pg, kl, mean_adv, delta, teacher_tokens = accumulate_gradients(
                    args, model, ordered, scores, seq, tokens, pad_id
                )
                break
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                size = min(len(ordered), args.micro_batch_size)
                if size == 1:
                    raise
            args.micro_batch_size = recover_oom("backward pass", size)
        # Never retry optimizer.step(): some parameters may already have changed on failure.
        if grad > 0:
            optimizer.step()
    metrics = {
        "loss": pg + args.kl_coef * kl, "policy_loss": pg, "kl": kl, "grad_norm": grad,
        "adv_abs_mean": mean_adv, "teacher_delta_abs_mean": delta, "teacher_tokens": teacher_tokens,
        "tokens": tokens, "turns": len(rows),
        "reward_mean": sum(returns) / len(returns), "score_mean": scores.mean().item(),
        "valid_action_ratio": sum(row.valid for row in rows) / len(rows),
        "rollout_batch_size": args.rollout_batch_size, "micro_batch_size": args.micro_batch_size,
    }
    if args.env == "alfworld":
        # Fraction of attempted turns whose projected command was offered in the prior state.
        metrics["admissible_action_ratio"] = sum(row.admissible for row in rows) / len(rows)
    elif args.env == "webshop":
        metrics["positive_purchase_rate"] = sum(reward > 0 for reward in returns) / len(returns)
        metrics["perfect_purchase_rate"] = sum(reward == 1 for reward in returns) / len(returns)
    return metrics


def wait_for_gpu(path):
    if path is None:
        return
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA was initialized before the handoff barrier")
    print("READY_FOR_GPU", flush=True)
    deadline = time.monotonic() + 900
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"GPU handoff file not received within 15 minutes: {path}")
        time.sleep(0.5)


def load_local_policy(args, *, training):
    """Load the requested Qwen architecture and its language-only adapter."""
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import (
        AutoConfig,
        AutoTokenizer,
        Qwen3ForCausalLM,
        Qwen3_5ForConditionalGeneration,
    )

    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    model_class = {
        "qwen3": Qwen3ForCausalLM,
        "qwen3_5": Qwen3_5ForConditionalGeneration,
    }[config.model_type]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = model_class.from_pretrained(
        args.model,
        config=config,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    adapter = args.resume_from or args.adapter
    if adapter is not None:
        model = PeftModel.from_pretrained(
            base, str(adapter), is_trainable=training, torch_device="cpu", local_files_only=True,
        )
    else:
        # Only the text decoder is adapted. Qwen3.5 nests it under language_model.
        lora = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=2 * args.lora_rank,
            lora_dropout=0.0,
            bias="none",
            target_modules=(
                r"model\.(?:language_model\.)?layers\.\d+\."
                r"(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj|linear_attn\.(in_proj_qkv|out_proj))"
            ),
        )
        model = get_peft_model(base, lora)
    if training:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.print_trainable_parameters()
    else:
        model.requires_grad_(False).eval()
    return model, tokenizer


def load_policy(args, *, training=True):
    model, tokenizer = load_local_policy(args, training=training)
    wait_for_gpu(args.wait_for_gpu_file)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A visible BF16 CUDA device is required; use --preflight for CPU environment checks")
    return model.to("cuda:0"), tokenizer


def should_save(args, step):
    return step == 1 or step % args.save_every == 0 or step == args.max_updates


def save_adapter(args, model, step, optimizer=None):
    folder = args.output_dir / f"checkpoint-{step}"
    model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
    if optimizer is not None:
        torch.save(optimizer.state_dict(), folder / "optimizer.pt")


def resume_step(args, optimizer):
    if args.resume_from is None:
        return 0
    step = int(args.resume_from.name.removeprefix("checkpoint-"))
    saved = json.loads((args.resume_from.parent / "config.json").read_text(encoding="utf-8"))
    if saved["env"] != args.env or not 0 < step < args.max_updates:
        raise ValueError("Resume requires a checkpoint of this task below max-updates.")
    state = args.resume_from / "optimizer.pt"
    if state.is_file():
        optimizer.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))
    else:
        print("LoRA-only checkpoint: restarting AdamW without saved moments.", flush=True)
    print(f"Resuming after update {step}/{args.max_updates} from {args.resume_from}", flush=True)
    return step


def log_scalars(writer, metrics):
    for name, value in metrics.items():
        if name != "step" and isinstance(value, (int, float)):
            writer.add_scalar(f"train/{name}", float(value), metrics["step"])
    writer.flush()


def train(args, env):
    skills = load_skills(args)
    model, tokenizer = load_policy(args)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    step = resume_step(args, optimizer)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as out:
        json.dump(vars(args), out, default=str, indent=2)
    events = nullcontext()
    if args.tensorboard_dir is not None:
        from torch.utils.tensorboard import SummaryWriter

        events = SummaryWriter(log_dir=str(args.tensorboard_dir))
    with events as writer, (args.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as log:
        empty = 0
        while step < args.max_updates:
            start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            print(f"Rollout for update {step + 1}/{args.max_updates}", flush=True)
            rows, returns = rollout(args, env, model, tokenizer, skills)
            rollout_seconds = time.perf_counter() - start
            rollout_peak_gb = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.reset_peak_memory_stats()
            update_start = time.perf_counter()
            metrics = update(args, model, optimizer, rows, returns, tokenizer.pad_token_id)
            if args.env == "search":
                metrics.update(env.search_metrics())
            update_seconds = time.perf_counter() - update_start
            update_peak_gb = torch.cuda.max_memory_allocated() / 1e9
            if metrics["grad_norm"] > 0:
                step += 1
                empty = 0
                if should_save(args, step):
                    save_adapter(args, model, step, optimizer)
            else:
                empty += 1
            seconds = time.perf_counter() - start
            metrics.update(
                step=step, skipped=bool(empty), samples=len(returns), seconds=seconds, rollout_seconds=rollout_seconds,
                samples_per_second=len(returns) / seconds, tokens_per_second=metrics["tokens"] / seconds,
                rollout_samples_per_second=len(returns) / rollout_seconds,
                rollout_tokens_per_second=metrics["tokens"] / rollout_seconds,
                update_seconds=update_seconds,
                update_turns_per_second=len(rows) / update_seconds if metrics["grad_norm"] > 0 else 0.0,
                rollout_peak_allocated_gb=rollout_peak_gb,
                update_peak_allocated_gb=update_peak_gb,
                peak_allocated_gb=max(rollout_peak_gb, update_peak_gb),
            )
            line = json.dumps(metrics, allow_nan=False)
            print(line, file=log, flush=True)
            if writer is not None:
                log_scalars(writer, metrics)
            print(line, flush=True)
            if empty >= 10:
                raise RuntimeError("Ten consecutive zero-gradient batches; inspect reward diversity and action format")


def main():
    args = parse_args()
    if not __package__:
        sys.path.insert(0, str(ROOT))
    from examples.agentopsd_trainer.single_env import make_env

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = make_env(args)
    try:
        if args.preflight:
            print(json.dumps(preflight(args, env)), flush=True)
        else:
            train(args, env)
    finally:
        env.close()


if __name__ == "__main__":
    main()
