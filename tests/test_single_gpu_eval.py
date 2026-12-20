"""Paired, student-only benchmark evaluation."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def test_greedy_student_does_not_load_skills_or_sample(monkeypatch):
    from examples.agentopsd_trainer import train_single_gpu as train

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.ones(1))
            self.generation_config = SimpleNamespace(eos_token_id=7)

        def generate(self, input_ids, **kwargs):
            assert not kwargs["do_sample"] and not torch.is_grad_enabled()
            return torch.cat([input_ids, torch.tensor([[5, 7]])], dim=1)

        def forward(self, **kwargs):
            return SimpleNamespace(logits=torch.tensor([[[0., 3., 5., 9.]]]))

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 7

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            assert len(messages) == 2 and "Privileged" not in messages[0]["content"]
            return [1, 2, 3, 4, 5]

        def encode(self, text, **kwargs):
            return [{"a": 1, "b": 2}[text]]

        def decode(self, tokens, **kwargs):
            assert tokens == [5]
            return "a search"

    class Env:
        def reset(self, kwargs):
            return {"text": ["item", "menu"]}, [{}, {"choice_labels": ["a", "b"]}]

        def step(self, actions):
            assert actions == ["a search", "b"]
            return {}, [0, 0.5], [True, True], [{"is_action_valid": True}] * 2

    args = SimpleNamespace(
        env="webshop", batch_size=2, group_size=1, rollout_batch_size=2,
        max_steps=1, max_new_tokens=4, max_prompt_length=3, temperature=0.9,
    )
    monkeypatch.setattr(torch, "multinomial", lambda *a: pytest.fail("sampled"))
    turns, scores = train.rollout(args, Env(), Policy(), Tokenizer(), None, greedy=True)
    assert scores == [0, 0.5]
    assert all(row.prompt == [1, 4, 5] and not row.teacher for row in turns)


def test_search_scores_all_rows_and_flags_duplicates_and_overlap():
    from examples.agentopsd_trainer.evaluate_single_gpu import search_cases

    train = [" Who  won? "]
    test = [
        {"question": name, "data_source": "nq"}
        for name in ["Which?", "who WON?", "Which? ", "Next?"]
    ]
    cases = search_cases(train, test)
    assert [case["id"] for case in cases] == [0, 1, 2, 3]
    assert [case["clean"] for case in cases] == [True, False, False, True]


def test_partial_purchase_does_not_count_as_success_and_scores_are_paired():
    from examples.agentopsd_trainer.evaluate_single_gpu import summarize

    def record(index, base, final):
        def metrics(score):
            return dict(score=score, steps=2, valid=1)

        return dict(
            id=index, group="test", clean=index != 0, base=metrics(base), final=metrics(final)
        )

    report = summarize("webshop", [record(0, 1, 0.75), record(1, 0, 1), record(2, 0.5, 1)])
    assert report["all"]["final"]["success_rate"] == pytest.approx(2 / 3)
    assert report["all"]["final"]["mean_score"] == pytest.approx(2.75 / 3)
    assert report["all"]["final"]["valid_action_rate"] == 0.5
    assert report["clean"]["episodes"] == 2
    assert report["clean"]["paired"]["score_delta"] == 0.75
    assert report["all"]["paired"]["wins"] == 2
    assert report["all"]["paired"]["losses"] == 1


def test_webshop_replays_changed_seed_without_altering_original_split():
    from examples.agentopsd_trainer.evaluate_single_gpu import webshop_cases

    cases = webshop_cases(6910, 42, [(42, 20, 135), (177, 24, 14)])
    assert [c["id"] for c in cases] == list(range(500))
    assert sum(c["clean"] for c in cases) == 479


def test_resume_pairs_only_remaining_cases_and_reports_clean_tail(tmp_path, monkeypatch):
    from examples.agentopsd_trainer import evaluate_single_gpu as evaluation

    args = SimpleNamespace(env="webshop", output_dir=tmp_path, limit=None, batch_size=2)
    model = SimpleNamespace(disable_adapter=nullcontext)
    cases = [dict(id=i, group="test", clean=i != 2) for i in [2, 0, 1]]
    calls = []

    def score_batch(args, env, model, tokenizer, indices):
        calls.append(indices)
        return [dict(score=float(i == 1), steps=1, valid=1) for i in indices]

    monkeypatch.setattr(evaluation, "score_batch", score_batch)
    writer = Mock()
    evaluation.evaluate(args, "test", None, cases[:2], model, None, writer)
    evaluation.evaluate(args, "test", None, cases, model, None, writer)
    assert calls == [[2, 0], [2, 0], [1], [1]]
    summary = json.loads((tmp_path / "test/summary.json").read_text())
    assert summary["all"]["episodes"] == 3
    assert summary["clean"]["episodes"] == 2
    writer.add_scalar.assert_any_call("test/clean/final/mean_score", 0.5, 3)
    with pytest.raises(ValueError, match="Different task order"):
        evaluation.evaluate(args, "test", None, cases[::-1], model, None, writer)


def test_explicit_search_indices_never_wrap_training_rows(monkeypatch):
    import pyarrow as pa
    from examples.agentopsd_trainer.single_search import make_search

    monkeypatch.delenv("SEARCH_TRAIN_DATA", raising=False)
    args = SimpleNamespace(
        batch_size=3, group_size=1, history_length=4, max_steps=4, seed=42, preflight=False
    )
    questions = pa.array([
        dict(question=f"Q{i}", ground_truth={"target": ["yes"]}, data_source="nq")
        for i in range(4)
    ])
    env = make_search(args, questions=questions)
    try:
        assert not env.envs.is_train
        obs, info = env.reset({"indices": [3, 0]})
        assert obs["anchor"] == ["Q3", "Q0"] and len(info) == 2
        _, rewards, done, _ = env.step(["Answer: yes", "Answer: no"])
        assert rewards.tolist() == [1, 0] and all(done)
    finally:
        env.close()
