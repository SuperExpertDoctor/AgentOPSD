import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from examples.agentopsd_trainer import train_single_gpu as train


def test_grouping_uses_active_turns_and_only_penalizes_the_invalid_turn():
    rows = [
        train.Turn(slot, [1], [2, 1], [3], valid)
        for slot, valid in [(0, True), (1, True), (2, True), (3, True), (0, False)]
    ]
    scores, adv = train.group_advantages(rows, [1.0, 0.0, 0.5, 0.5], 2, 0.1)
    torch.testing.assert_close(scores, torch.tensor([1.0, 0.0, 0.5, 0.5, 0.9]))
    first = scores[[0, 1, 4]]
    torch.testing.assert_close(adv[[0, 1, 4]], (first - first.mean()) / (first.std() + 1e-6))
    assert adv[[2, 3]].count_nonzero() == 0


def test_search_wrong_guesses_get_no_format_only_advantage():
    args = train.parse_args(["--env", "search", "--preflight"])
    rows = [train.Turn(i, [1], [1], [3], valid) for i, valid in enumerate([True, False])]
    scores, adv = train.group_advantages(rows, [0.0, 0.0], 2, args.invalid_action_penalty)
    assert scores.count_nonzero() == adv.count_nonzero() == 0
    _, adv = train.group_advantages(rows, [1.0, 0.0], 2, args.invalid_action_penalty)
    assert adv[0] > 0 and adv[1] < 0


def test_search_stops_at_first_line_and_keeps_the_sampled_delimiter(tmp_path):
    args = train.parse_args([
        "--env", "search", "--batch-size", "1", "--group-size", "2",
        "--model", "toy", "--output-dir", str(tmp_path),
    ])
    tokenizer = Tokenizer()
    tokenizer.apply_chat_template = lambda *a, **kw: [1]
    tokenizer.encode = lambda text, **kw: {"\n": [4], "\n\n": [5]}[text]
    tokenizer.decode = lambda tokens, **kw: "".join({1: "Answer: Paris", 4: "\n", 5: "\n\n"}[t] for t in tokens)
    model = ToyPolicy()

    def generate(input_ids, eos_token_id, **kwargs):
        assert set(eos_token_id) == {4, 5, 6, 7}
        return torch.cat([input_ids, torch.tensor([[1, 4, 0], [1, 5, 0]])], dim=1)

    def step(actions):
        assert actions == ["Answer: Paris"] * 2
        return {}, [1.0] * 2, [True] * 2, [{"is_action_valid": True}] * 2

    model.generate = generate
    env = ToyEnv()
    env.step = step
    rows, _ = train.rollout(args, env, model, tokenizer, train.load_skills(args))
    assert [row.response for row in rows] == [[1, 4], [1, 5]]


def test_signed_belief_mult_recurses_and_masks_padding():
    student = torch.zeros(2, 4, requires_grad=True)
    teacher = torch.tensor([[2.0, -1.0, 1.0, 10.0]] * 2)
    mask = torch.tensor([[1, 1, 1, 0]] * 2, dtype=torch.bool)
    seq = torch.tensor([1.0, -1.0])
    advantage = train.token_advantages(train.parse_args(["--env", "webshop", "--preflight"]), student, teacher, mask, seq, seq)
    beliefs = torch.tensor([0.0, 2.0, 1.0, 2.0]).sigmoid()
    increments = beliefs.diff()
    z = (increments - increments.mean()) / ((increments.var(unbiased=False) + 1e-6).sqrt() + 1e-6)
    torch.testing.assert_close(advantage[:, :3], seq[:, None] + 0.1 * z.clamp(-1, 1))
    assert not advantage.requires_grad and advantage[:, -1].count_nonzero() == 0


def test_turn_credit_respects_episode_order_across_microbatches():
    args = train.parse_args([
        "--env", "alfworld", "--preflight", "--granularity", "turn",
        "--mult-lambda", "0.7", "--v0-prior", "0.3",
    ])
    model = ToyPolicy()
    rows = [
        train.Turn(0, [1], [3, 4], [2, 3], True),
        train.Turn(1, [1, 2], [1], [6], True),
        train.Turn(0, [2, 2], [1], [5], True),
        train.Turn(1, [2], [4], [3, 6], True),
    ]
    scores, seq = train.group_advantages(rows, [1, 0], 2, 0.1)
    response, mask = train.padded([r.response for r in rows], 0, "cpu")
    student, teacher = [
        train.log_probs(model, prompts, response, mask, 0, args.temperature)
        for prompts in ([r.prompt for r in rows], [r.teacher for r in rows])
    ]
    expected = train.compute_opsd_turn_advantage(
        token_level_rewards=scores[:, None] * mask / mask.sum(1, keepdim=True),
        student_log_probs=student,
        teacher_log_probs=teacher,
        response_mask=mask,
        traj_uid=[0, 1, 0, 1],
        turn_step=[0, 0, 1, 1],
        seq_advantage_per_row=seq,
        v0_prior=0.3, belief_mult=True, signed=True, mult_lambda=0.7, mult_band=0.2,
    )
    order = [2, 1, 3, 0]
    actual, _ = train.turn_advantages(
        args, model, [rows[i] for i in order], [slice(0, 3), slice(3, 4)],
        scores[order], seq[order], order, 0,
    )
    torch.testing.assert_close(actual * mask[order], expected[order])
    assert not torch.allclose(actual[:, 0], seq[order])
    metrics = train.update(
        args, model, torch.optim.SGD(model.parameters(), lr=0.01), rows, [1, 0], 0
    )
    assert metrics["teacher_tokens"] == 6 and metrics["grad_norm"] > 0


def test_single_token_clicks_have_identical_advantages_for_any_teacher():
    seq = torch.tensor([1.2, -0.4, 0.0])
    student = torch.tensor([[-0.03], [-0.7], [-3.0]])
    teacher = torch.tensor([[-10.0], [-0.01], [-3.0]])
    mask = torch.ones_like(student)
    actual = train.token_advantages(train.parse_args(["--env", "webshop", "--preflight"]), student, teacher, mask, torch.tensor([1.0, 0.3, 0.0]), seq)
    torch.testing.assert_close(actual, seq[:, None], rtol=0, atol=0)


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 6

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {
            "add_generation_prompt": True,
            "tokenize": True,
            "return_dict": False,
            "enable_thinking": False,
        }
        assert [m["role"] for m in messages] == ["system", "user"]
        system, user = [m["content"] for m in messages]
        assert "Privileged Skill" not in user
        return ([2, 3] if "Privileged Skill" in system else []) + self.encode(user)

    def encode(self, text, **kwargs):
        return [2, 3] if "Privileged Skill" in text else [1]

    def decode(self, ids, **kwargs):
        assert ids == [4] and not kwargs["skip_special_tokens"]
        return "<action>look</action>"


class ToyPolicy(torch.nn.Module):
    generation_config = SimpleNamespace(eos_token_id=[6, 7])

    def __init__(self):
        super().__init__()
        self.adapter = torch.nn.Parameter(torch.tensor(0.2))
        self.enabled = True
        self.generate_sizes = []
        self.calls = []

    @contextmanager
    def disable_adapter(self):
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = True

    def generate(self, input_ids, **kwargs):
        self.generate_sizes.append(len(input_ids))
        return torch.cat([input_ids, torch.tensor([[4, 7, 0]] * len(input_ids))], dim=1)

    def forward(self, input_ids, attention_mask, logits_to_keep, **kwargs):
        self.calls.append((self.enabled, torch.is_grad_enabled(), logits_to_keep, input_ids.tolist()))
        x = (input_ids * attention_mask).cumsum(dim=1)[:, -logits_to_keep:]
        logits = (x[..., None].float() * 0.03 + self.adapter * self.enabled) * torch.arange(8)
        return SimpleNamespace(logits=logits)


class ToyEnv:
    def reset(self, kwargs=None):
        self.step_count = 0
        return {"text": ["shirt", "shirt"]}, [{}, {}]

    def step(self, actions):
        self.step_count += 1
        assert actions[1] == "<action>look</action>"
        if self.step_count == 2:
            assert not actions[0]
        return ({"text": ["", "shirt"]}, [1.0, 0.0], [True, self.step_count == 2],
                [{"is_action_valid": True}, {"is_action_valid": self.step_count == 1}])


def test_rollout_keeps_eos_ignores_inactive_and_trains_only_adapter(tmp_path):
    args = train.parse_args(["--env", "webshop", "--batch-size", "1", "--group-size", "2",
                             "--model", "toy", "--output-dir", str(tmp_path)])
    model = ToyPolicy()
    skills = train.load_skills(args)
    rows, returns = train.rollout(args, ToyEnv(), model, Tokenizer(), skills)
    assert model.generate_sizes == [2, 1]
    assert returns == [1.0, 0.0] and [r.slot for r in rows] == [0, 1, 1]
    assert all(r.response == [4, 7] and r.prompt == [1] and r.teacher == [2, 3, 1] for r in rows)
    rows[1].response = [7]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)
    before = model.adapter.detach().clone()
    metrics = train.update(args, model, optimizer, rows, returns, Tokenizer.pad_token_id)
    assert metrics["grad_norm"] > 0 and metrics["kl"] > 0 and metrics["tokens"] == 5
    assert model.adapter.item() != before.item()
    assert any(not enabled and not grad for enabled, grad, *_ in model.calls)
    assert any(enabled and not grad for enabled, grad, *_ in model.calls)
    assert any(enabled and grad and keep == 2 for enabled, grad, keep, _ in model.calls)


def test_log_probs_predict_first_token_from_prompt_and_mask_only_padding():
    model = ToyPolicy()
    responses, mask = train.padded([[4, 7], [6]], 0, "cpu")
    actual = train.log_probs(model, [[1, 2], [1]], responses, mask, 0, 0.8)
    scale = (torch.tensor([3.0, 7.0, 1.0]) * 0.03 + 0.2) / 0.8
    expected = (scale[:, None] * torch.arange(8)).log_softmax(-1)[torch.arange(3), [4, 7, 6]]
    torch.testing.assert_close(actual[mask.bool()], expected)
    assert actual[1, 1] == 0


def test_alfworld_admissibility_is_reported_separately_from_the_format_penalty():
    args = train.parse_args(["--env", "alfworld", "--preflight", "--batch-size", "1", "--group-size", "2"])
    model, env = ToyPolicy(), ToyEnv()
    infos = [{"is_action_valid": True, "is_action_admissible": value} for value in (True, False)]
    env.step = lambda actions: ({}, [0, 0], [True, True], infos)
    rows, returns = train.rollout(args, env, model, Tokenizer(), train.load_skills(args))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    metrics = train.update(args, model, optimizer, rows, returns, Tokenizer.pad_token_id)
    assert metrics["valid_action_ratio"] == 1
    assert metrics["admissible_action_ratio"] == 0.5
    assert metrics["score_mean"] == metrics["grad_norm"] == 0


def test_alfworld_parallel_slots_share_tasks_but_not_terminal_rewards(monkeypatch):
    from examples.agentopsd_trainer.single_env import AlfworldBatch

    class Batch:
        def seed(self, seed):
            assert seed == 42
            self._gamefiles_iterator = iter(["a", "b", "c", "d"])

        def reset(self):
            games = [next(self._gamefiles_iterator) for _ in range(4)]
            return games, {"admissible_commands": [["look"]] * 4, "extra.gamefile": games}

        def step(self, actions):
            return ["room"] * 4, [0] * 4, [True, False, False, False], {
                "won": [True, False, False, False],
                "admissible_commands": [["inventory"]] * 4,
            }

    class World:
        num_games = 4

        def __init__(self, config, train_eval):
            assert train_eval == "train"
            assert config["general"]["training_method"] == "dqn"
            assert config["rl"]["training"]["max_nb_steps_per_episode"] == 50

        def init_env(self, batch_size):
            assert batch_size == 4
            return Batch()

    monkeypatch.setitem(
        sys.modules, "alfworld.agents.environment.alfred_tw_env", SimpleNamespace(AlfredTWEnv=World)
    )
    env = AlfworldBatch(SimpleNamespace(seed=42, batch_size=2, group_size=2, max_steps=50))
    assert env.reset()[0] == ["a", "a", "b", "b"]
    _, _, rewards, _, infos = env.step(["look", "inventory", "look", "look"])
    assert rewards == [10, 0, 0, 0]
    assert [info["is_action_admissible"] for info in infos] == [True, False, True, True]
    assert env.step(["", "inventory", "look", "inventory"])[2] == [0, 0, 0, 0]
    assert env.reset()[0] == ["c", "c", "d", "d"]
    assert env.step(["look"] * 4)[2] == [10, 0, 0, 0]


def test_microbatching_preserves_global_token_mean_and_zero_advantages_do_not_train(tmp_path):
    args = train.parse_args(["--env", "webshop", "--model", "toy", "--output-dir", str(tmp_path),
                             "--group-size", "2", "--kl-coef", "0"])
    rows = [train.Turn(0, [1], [2, 1], [4, 7], True), train.Turn(1, [1, 2], [3, 1, 2], [6], True)]
    results = []
    for micro_size in (1, 2):
        model = ToyPolicy()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        args.micro_batch_size = micro_size
        metrics = train.update(args, model, optimizer, rows, [1, 0], 0)
        assert all(enabled for enabled, *_ in model.calls)
        assert metrics["positive_purchase_rate"] == 0.5
        results.append((model.adapter.item(), metrics["grad_norm"], metrics["loss"]))
        before = model.adapter.item()
        model.calls.clear()
        args.kl_coef = 0.01
        metrics = train.update(args, model, optimizer, rows, [0, 0], 0)
        assert not model.calls and metrics["grad_norm"] == 0 and model.adapter.item() == before
        args.kl_coef = 0.0
    assert results[0] == pytest.approx(results[1], abs=1e-6)


def test_adapter_save_schedule_and_cpu_preflight(tmp_path):
    args = train.parse_args(["--env", "webshop", "--preflight", "--batch-size", "1",
                             "--group-size", "2", "--max-updates", "7", "--save-every", "3"])
    assert [step for step in range(1, 8) if train.should_save(args, step)] == [1, 3, 6, 7]
    saved = []
    args.output_dir = tmp_path
    train.save_adapter(args, SimpleNamespace(save_pretrained=lambda path, **kw: saved.append((path, kw))), 1)
    assert saved == [(tmp_path / "checkpoint-1", {"safe_serialization": True, "save_embedding_layers": False})]
    env = ToyEnv()
    env.step = lambda actions: ({"text": actions}, [0, 0], [False, False], [{"is_action_valid": True}] * 2)
    assert train.preflight(args, env)["slots"] == 2


@pytest.mark.parametrize("model_type", ["qwen3", "qwen3_5"])
@pytest.mark.parametrize("resume", [False, True])
def test_gpu_handoff_loads_lora_before_wait_and_touches_cuda_only_after_release(
    tmp_path, monkeypatch, capsys, resume, model_type
):
    flag = tmp_path / "go"
    args = train.parse_args(["--env", "webshop", "--model", "toy", "--output-dir", str(tmp_path),
                             "--wait-for-gpu-file", str(flag)] + (["--adapter", str(tmp_path)] if resume else []))
    events = []

    class FakeModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert kwargs["dtype"] == torch.bfloat16 and kwargs["local_files_only"]
            events.append("base")
            return cls()

        def gradient_checkpointing_enable(self, **kwargs):
            events.append("checkpointing")

        def print_trainable_parameters(self):
            pass

        def to(self, device):
            events.append(device)
            return self

    def adapter(base, config):
        assert not resume
        language = "model.language_model" if model_type == "qwen3_5" else "model"
        assert re.fullmatch(config.target_modules, f"{language}.layers.0.self_attn.q_proj")
        assert re.fullmatch(config.target_modules, f"{language}.layers.0.mlp.down_proj")
        assert not re.fullmatch(config.target_modules, "model.visual.layers.0.self_attn.q_proj")
        assert not re.fullmatch(config.target_modules, "mtp.layers.0.self_attn.q_proj")
        if model_type == "qwen3_5":
            assert re.fullmatch(config.target_modules, f"{language}.layers.0.linear_attn.in_proj_qkv")
        events.append("adapter")
        return base

    def load_adapter(base, path, **kwargs):
        assert resume and str(path) == str(tmp_path)
        assert kwargs["is_trainable"] and kwargs["local_files_only"] and kwargs["torch_device"] == "cpu"
        events.append("adapter")
        return base

    def release(_):
        assert "READY_FOR_GPU" in capsys.readouterr().out
        events.append("release")
        flag.touch()

    tokenizer = SimpleNamespace(from_pretrained=lambda *a, **kw: Tokenizer())
    config = SimpleNamespace(from_pretrained=lambda *a, **kw: SimpleNamespace(model_type=model_type))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=tokenizer,
        AutoConfig=config,
        Qwen3ForCausalLM=FakeModel if model_type == "qwen3" else None,
        Qwen3_5ForConditionalGeneration=FakeModel if model_type == "qwen3_5" else None,
    ))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        PeftModel=SimpleNamespace(from_pretrained=load_adapter),
        LoraConfig=SimpleNamespace, TaskType=SimpleNamespace(CAUSAL_LM="causal"), get_peft_model=adapter))
    monkeypatch.setattr(train.time, "sleep", release)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: events.append("cuda-check") or True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: events.append("bf16-check") or True)
    train.load_policy(args)
    assert events == ["base", "adapter", "checkpointing", "release", "cuda-check", "bf16-check", "cuda:0"]


def test_gpu_handoff_times_out_without_loading_onto_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    clock = iter([0.0, 901.0])
    monkeypatch.setattr(train.time, "monotonic", lambda: next(clock))
    with pytest.raises(TimeoutError):
        train.wait_for_gpu(tmp_path / "not-released")


@pytest.mark.parametrize("env", ["alfworld", "webshop"])
def test_qwen_roles_keep_skills_private_and_preserve_the_same_observation(env):
    args = train.parse_args(["--env", env, "--preflight"])
    tokenizer = Tokenizer()
    system = train.SYSTEM_PROMPTS[env]
    messages = []
    template = tokenizer.apply_chat_template

    def capture(chat, **kwargs):
        messages.append(chat)
        return template(chat, **kwargs)

    tokenizer.apply_chat_template = capture
    tokenizer.encode = lambda text: list(text.encode())
    text = "task" + "x" * 256 + "state"
    prompt, teacher = train.prompts(
        tokenizer, train.load_skills(args), text, {}, 90, system
    )
    assert messages[0][0] == {"role": "system", "content": system}
    assert messages[1][0]["content"].startswith("[Privileged Skill Information]\n")
    assert messages[1][0]["content"].endswith(system)
    assert messages[0][1] == messages[1][1] == {"role": "user", "content": text}
    assert len(prompt) == 90 and bytes(prompt).startswith(b"task") and bytes(prompt).endswith(b"state")
    assert teacher == [2, 3] + prompt


def test_generation_retries_only_failed_chunk_and_restores_slot_order(tmp_path):
    args = train.parse_args(["--env", "webshop", "--model", "toy", "--output-dir", str(tmp_path),
                             "--batch-size", "3", "--group-size", "2", "--rollout-batch-size", "3"])
    model, tokenizer = ToyPolicy(), Tokenizer()
    batches = []

    def generate(input_ids, attention_mask, **kwargs):
        sizes = attention_mask.sum(-1).tolist()
        batches.append(sizes)
        if len(batches) == 2:
            raise torch.cuda.OutOfMemoryError("synthetic generation OOM")
        return torch.cat((input_ids, torch.tensor([[length, 7] for length in sizes])), dim=1)

    model.generate = generate
    tokenizer.encode = lambda text, **kw: [1] * (int(text[0]) if text[0].isdigit() else 3)
    tokenizer.decode = lambda ids, **kw: f"<action>search[{ids[0]}]</action>"
    env = ToyEnv()
    lengths = [4, 4, 1, 1, 2, 2]
    env.reset = lambda kwargs: ({"text": list(map(str, lengths))}, [{}] * 6)

    def step(actions):
        assert all(a.endswith(f"<action>search[{n}]</action>") for a, n in zip(actions, lengths))
        return {}, lengths, [True] * 6, [{"is_action_valid": True}] * 6

    env.step = step
    rows, returns = train.rollout(args, env, model, tokenizer, train.load_skills(args))
    assert args.rollout_batch_size == 1 and [len(batch) for batch in batches] == [3, 3, 1, 1, 1]
    emitted = batches[0] + [b[0] for b in batches[2:]]
    assert emitted in (sorted(lengths), sorted(lengths, reverse=True))
    assert [row.slot for row in rows] == list(range(6)) and [row.response[0] for row in rows] == lengths
    assert returns == lengths


def test_oom_during_backward_restarts_whole_update_with_clean_gradients(tmp_path):
    args = train.parse_args(["--env", "webshop", "--model", "toy", "--output-dir", str(tmp_path),
                             "--group-size", "2", "--micro-batch-size", "2", "--kl-coef", "0"])
    rows = [train.Turn(i, [i + 1], [1] * n, [i + 1, 7], True) for i, n in enumerate([8, 3, 7, 2])]
    model = ToyPolicy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
    count = 0

    def fail_second(grad):
        nonlocal count
        count += 1
        if count == 2:
            raise torch.cuda.OutOfMemoryError("synthetic backward OOM")
        return grad

    model.adapter.register_hook(fail_second)
    actual = train.update(args, model, optimizer, rows, [1, 0, 0, 1], 0)
    assert count == 6 and args.micro_batch_size == 1
    widths = [len(inputs[0]) for _, grad, _, inputs in model.calls if not grad and len(inputs) == 1]
    assert widths in ([9, 8, 4, 3], [3, 4, 8, 9])
    fresh = ToyPolicy()
    expected = train.update(args, fresh, torch.optim.SGD(fresh.parameters(), lr=0.02), rows, [1, 0, 0, 1], 0)
    torch.testing.assert_close(model.adapter, fresh.adapter)
    assert actual["grad_norm"] == pytest.approx(expected["grad_norm"])
    assert [row.slot for row in rows] == list(range(4))


def test_oom_in_optimizer_is_never_retried(tmp_path, monkeypatch):
    args = train.parse_args(["--env", "webshop", "--model", "toy", "--output-dir", str(tmp_path),
                             "--group-size", "2", "--micro-batch-size", "2"])
    rows = [train.Turn(i, [1], [2, 1], [i + 1, 7], True) for i in range(2)]
    model = ToyPolicy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    calls = []

    def step():
        calls.append(True)
        raise torch.cuda.OutOfMemoryError("optimizer")

    monkeypatch.setattr(optimizer, "step", step)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="optimizer"):
        train.update(args, model, optimizer, rows, [1, 0], 0)
    assert len(calls) == 1 and args.micro_batch_size == 2


def test_training_reports_trajectory_and_token_throughput(tmp_path, monkeypatch):
    args = train.parse_args(["--env", "webshop", "--batch-size", "1", "--group-size", "2", "--max-updates", "1",
                             "--model", "toy", "--output-dir", str(tmp_path)])
    monkeypatch.setattr(train, "load_policy", lambda _: (ToyPolicy(), Tokenizer()))
    monkeypatch.setattr(train, "save_adapter", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    peaks = iter([12_000_000_000, 10_000_000_000])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: next(peaks))
    train.train(args, ToyEnv())
    metrics = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8"))
    assert metrics["samples"] == 2 and metrics["turns"] == 3 and metrics["tokens"] == 6
    assert metrics["samples_per_second"] == pytest.approx(2 / metrics["seconds"])
    assert metrics["tokens_per_second"] == pytest.approx(6 / metrics["seconds"])
    assert metrics["rollout_samples_per_second"] == pytest.approx(2 / metrics["rollout_seconds"])
    assert metrics["rollout_tokens_per_second"] == pytest.approx(6 / metrics["rollout_seconds"])
    assert metrics["rollout_peak_allocated_gb"] == metrics["peak_allocated_gb"] == 12
    assert metrics["update_peak_allocated_gb"] == 10
    assert metrics["update_turns_per_second"] == pytest.approx(3 / metrics["update_seconds"])


def test_resume_preserves_optimizer_step_and_writes_tensorboard(tmp_path, monkeypatch):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = tmp_path / "tf-logs" / "run"
    args = train.parse_args([
        "--env", "webshop", "--batch-size", "1", "--group-size", "2",
        "--max-updates", "2", "--model", "toy", "--output-dir", str(tmp_path),
        "--tensorboard-dir", str(events),
    ])
    model = ToyPolicy()
    monkeypatch.setattr(train, "load_policy", lambda _: (model, Tokenizer()))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    model.save_pretrained = lambda path, **kw: path.mkdir()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    model.adapter.square().backward()
    optimizer.step()
    train.save_adapter(args, model, 1, optimizer)
    (tmp_path / "config.json").write_text(json.dumps({"env": "webshop"}))
    args.resume_from = tmp_path / "checkpoint-1"

    train.train(args, ToyEnv())

    metrics = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert metrics["step"] == 2
    saved = torch.load(tmp_path / "checkpoint-2" / "optimizer.pt", weights_only=True)
    assert saved["state"][0]["step"].item() == 2
    records = EventAccumulator(str(events)).Reload().Scalars("train/grad_norm")
    assert [s.step for s in records] == [2]
    assert records[0].value == pytest.approx(metrics["grad_norm"])


def test_old_lora_only_resume_continues_counter_and_checks_task(tmp_path):
    checkpoint = tmp_path / "checkpoint-135"
    checkpoint.mkdir()
    (tmp_path / "config.json").write_text(json.dumps({"env": "webshop"}))
    args = SimpleNamespace(resume_from=checkpoint, env="webshop", max_updates=149)
    assert train.resume_step(args, None) == 135
    args.env = "alfworld"
    with pytest.raises(ValueError, match="checkpoint of this task"):
        train.resume_step(args, None)


def test_webshop_distinguishes_partial_credit_from_perfect_matches(tmp_path):
    args = train.parse_args(["--env", "webshop", "--model", "toy", "--output-dir", str(tmp_path),
                             "--batch-size", "1", "--group-size", "3"])
    model = ToyPolicy()
    rows = [train.Turn(i, [1], [2, 1], [3], True, [1, 3]) for i in range(3)]
    metrics = train.update(args, model, torch.optim.SGD(model.parameters(), lr=0.01), rows, [1, 0.3, 0], 0)
    assert metrics["positive_purchase_rate"] == pytest.approx(2 / 3)
    assert metrics["perfect_purchase_rate"] == pytest.approx(1 / 3)
    assert metrics["teacher_tokens"] == 0 and metrics["teacher_delta_abs_mean"] == 0
    assert not any(enabled and not grad for enabled, grad, *_ in model.calls)


class ChoiceTokenizer(Tokenizer):
    def encode(self, text, **kwargs):
        if text.isdigit():
            return [int(text) * 2 + 1]
        return super().encode(text, **kwargs)


@pytest.mark.parametrize("labels", [["0", "0"], ["0", "multi"]])
def test_choice_labels_must_have_distinct_single_token_encodings(labels):
    tokenizer = ChoiceTokenizer()
    tokenizer.encode = lambda text, **kwargs: [1, 2] if text == "multi" else [1]
    with pytest.raises(ValueError, match="Choice label"):
        train.encode_choices(tokenizer, labels, {})


def test_mixed_choice_batches_mask_logits_restore_slot_order_and_clear_stale_labels(tmp_path, monkeypatch):
    args = train.parse_args(["--env", "webshop", "--model", "toy", "--output-dir", str(tmp_path),
                             "--batch-size", "2", "--group-size", "2", "--micro-batch-size", "8",
                             "--temperature", "0.5"])
    model, tokenizer, env = ToyPolicy(), ChoiceTokenizer(), ToyEnv()
    labels = [{"choice_labels": ["0", "1"]}, {"choice_labels": ["0", "1", "2"]}]
    env.reset = lambda kwargs: ({"text": ["shirt"] * 4}, [labels[0], {}, labels[1], {}])
    calls = []

    def sample(probs, num_samples):
        calls.append(probs)
        assert num_samples == 1 and probs.shape == (2, 3)
        expected = torch.tensor([[1, 3, -torch.inf], [1, 3, 5]]) * 0.23 / 0.5
        torch.testing.assert_close(probs, expected.softmax(dim=-1))
        return probs.argmax(-1, keepdim=True)

    monkeypatch.setattr(torch, "multinomial", sample)
    actions_by_turn = []

    def step(actions):
        actions_by_turn.append(actions)
        return ({"text": ["shirt"] * 4}, [1, 0, 0, 1], [len(actions_by_turn) == 2, True, True, True],
                [{"is_action_valid": True}] * 4)

    env.step = step
    rows, returns = train.rollout(args, env, model, tokenizer, train.load_skills(args))
    assert len(calls) == 1 and model.generate_sizes == [2, 1]
    assert actions_by_turn[0] == ["1", "<action>look</action>", "2", "<action>look</action>"]
    assert actions_by_turn[1] == ["<action>look</action>", "", "", ""]
    assert [r.candidates for r in rows] == [[1, 3], None, [1, 3, 5], None, None]
    assert all(not row.teacher for row in rows if row.candidates)
    assert all(row.teacher for row in rows if not row.candidates)
    assert [r.response for r in rows] == [[3], [4, 7], [5], [4, 7], [4, 7]]
    model.calls.clear()
    metrics = train.update(args, model, torch.optim.SGD(model.parameters(), lr=0.01), rows, returns, 0)
    assert metrics["tokens"] == 8 and metrics["grad_norm"] > 0
    assert sorted((keep, len(inputs)) for _, _, keep, inputs in model.calls) == [(1, 2)] * 2 + [(2, 3)] * 3
    assert metrics["teacher_tokens"] == 6


def test_choice_log_probs_renormalize_for_current_teacher_and_reference():
    model = ToyPolicy()
    y, mask = torch.tensor([[3], [1]]), torch.ones((2, 1), dtype=torch.long)
    candidates = [[1, 3], [1, 3, 5]]
    for prompt, enabled in (([1], True), ([2, 3, 1], True), ([1], False)):
        model.enabled = enabled
        actual = train.log_probs(model, [prompt, prompt], y, mask, 0, 0.5, candidates=candidates)
        scale = (sum(prompt) * 0.03 + 0.2 * enabled) / 0.5
        expected = torch.stack([(torch.tensor(options) * scale).log_softmax(-1)[j]
                                for options, j in zip(candidates, [1, 0])])
        torch.testing.assert_close(actual, expected[:, None])
        if enabled:
            actual.sum().backward()
            assert model.adapter.grad.abs() > 0


@pytest.mark.parametrize("greedy", [False, True])
def test_choice_recomputes_nonfinite_row_without_padding(monkeypatch, greedy):
    args = train.parse_args(["--env", "webshop", "--preflight"])
    model = ToyPolicy()
    original = model.forward

    def forward(**kwargs):
        result = original(**kwargs)
        if len(kwargs["input_ids"]) > 1:
            result.logits[1, :, 4] = float("nan")
        return result

    monkeypatch.setattr(model, "forward", forward)
    with torch.no_grad():
        actions = train.generate_batch(
            args, model, [[1, 2], [3]], 0, set(), [[2, 3], [4]], greedy=greedy
        )
    assert actions[0][0] in {2, 3}
    assert actions[1] == [4]
    assert model.calls[-1][-1] == [[3]]


def test_choice_rejects_persistent_nonfinite_logits(monkeypatch):
    model = ToyPolicy()
    with torch.no_grad():
        model.adapter.fill_(float("inf"))
    args = train.parse_args(["--env", "webshop", "--preflight"])
    with pytest.raises(FloatingPointError, match="choice"):
        train.generate_batch(args, model, [[2]], 0, set(), [[3, 4]])


def test_choice_oom_retries_without_falling_back_to_unrestricted_generation(tmp_path, monkeypatch):
    args = train.parse_args(["--env", "webshop", "--model", "toy", "--output-dir", str(tmp_path),
                             "--batch-size", "1", "--group-size", "2"])
    env = ToyEnv()
    env.reset = lambda kwargs: ({"text": ["a", "a"]}, [{"choice_labels": ["0"]}] * 2)
    env.step = lambda actions: ({}, [0, 0], [True, True], [{"is_action_valid": True}] * 2)
    model = ToyPolicy()
    original = model.forward

    def forward(**kwargs):
        if len(kwargs["input_ids"]) > 1:
            raise torch.cuda.OutOfMemoryError("choice")
        return original(**kwargs)

    monkeypatch.setattr(model, "forward", forward)
    rows, _ = train.rollout(args, env, model, ChoiceTokenizer(), train.load_skills(args))
    assert not model.generate_sizes and [r.response for r in rows] == [[1], [1]]
    assert args.rollout_batch_size == 1


@pytest.mark.parametrize("task", ["alfworld", "webshop", "search"])
@pytest.mark.parametrize(
    "size, model",
    [("0_8b", "Qwen3.5-0.8B"), ("1_7b", "Qwen3-1.7B"), ("2b", "Qwen3.5-2B")],
)
def test_task_launchers_keep_weights_checkpoints_and_events_together(tmp_path, task, size, model):
    # Capture the actual CLI without starting a model or opening a CUDA context.
    binary = tmp_path / "bin"
    binary.mkdir()
    python = binary / "python"
    python.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
    python.chmod(0o755)
    env = dict(
        PATH=os.environ["PATH"],
        HOME=str(tmp_path),
        JAVA_HOME=str(tmp_path),
        AGENTOPSD_ROOT=str(tmp_path),
        AGENTOPSD_PYTHON_ENV=str(tmp_path),
    )
    prefix = f"{task}_{size}"
    scripts = Path(train.__file__).parent
    for command in ["run", "eval"]:
        script = scripts / f"{command}_{prefix}.sh"
        if command == "eval":
            env["CHECKPOINT"] = str(tmp_path / prefix / "run/checkpoint-150")
        output = subprocess.check_output(["bash", str(script)], env=env, text=True)
        flags = output.splitlines()
        # Every experiment owns the settings it passes to the Python entry point.
        source = script.read_text()
        for flag in flags[2::2]:
            assert flag in source, f"{script.name} delegates {flag}"
        assert flags[flags.index("--env") + 1] == task
        for key in ["--output-dir", "--tensorboard-dir"]:
            assert Path(flags[flags.index(key) + 1]).parent.name == prefix
        if command == "run":
            args = train.parse_args(flags[2:])
            assert args.granularity == ("turn" if task == "alfworld" else "token")
            assert args.belief_mult and args.signed and not args.skill_all
            assert args.v0_prior == args.mult_lambda == 0.5
            assert args.mult_band == 0.2
            assert args.skills_dir == Path("skills") / task
            assert args.gradient_checkpointing and args.max_grad_norm == 1.0
            assert args.lora_alpha == 2 * args.lora_rank
            assert args.kl_coef == (0.001 if task == "search" else 0.01)
            for option in (
                "--granularity", "--v0-prior", "--mult-lambda", "--mult-band",
                "--signed", "--belief-mult", "--skill-all", "--skills-dir",
                "--weight-decay", "--max-grad-norm", "--gradient-checkpointing",
                "--lora-alpha", "--use-kl-loss", "--kl-loss-type",
            ):
                assert option in flags and option in source
            assert "--invalid-action-penalty" in flags
            assert args.invalid_action_penalty == (0.0 if task == "search" else 0.1)
            assert model in source
            assert args.model == tmp_path / "weights" / model
            assert args.rollout_batch_size <= args.batch_size * args.group_size
            if task == "webshop" and size == "2b":
                assert args.batch_size * args.group_size == 256
                assert args.max_new_tokens == 24
        else:
            assert flags[flags.index("--seed") + 1] == "42"
            assert flags[flags.index("--checkpoint") + 1] == env["CHECKPOINT"]


def test_webshop_reuses_parsed_pages_without_mixing_sessions(monkeypatch):
    pytest.importorskip("pyserini")
    webshop = train.ROOT / "agent_system/environments/env_package/webshop/webshop"
    monkeypatch.syspath_prepend(str(webshop))
    from web_agent_site.engine.engine import map_action_to_html
    from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv, app

    with app.test_request_context():
        first = map_action_to_html("start", session_id="one", instruction_text="First goal")
        second = map_action_to_html("start", session_id="two", instruction_text="Second goal")
        assert "First goal" in first and "First goal" not in second
        assert "Second goal" in second
        assert any(key[1] == "search_page.html" for key in app.jinja_env.cache)

    env = object.__new__(WebAgentTextEnv)
    page = env._parse_html(first)
    assert env._parse_html(first) is page
    assert env._parse_html(second) is not page
