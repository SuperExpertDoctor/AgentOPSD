"""Single-GPU Search integration tests with an offline retriever."""

from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agent_system.environments.env_package.search.third_party.skyrl_gym.tools import search


@pytest.fixture
def args(monkeypatch, tmp_path):
    path = tmp_path / "train.parquet"
    rows = [
        {"question": f"question {i}", "data_source": f"dataset-{i}", "ground_truth": {"target": [str(i)]}}
        for i in range(4)
    ]
    pq.write_table(pa.table({"env_kwargs": rows}), path)
    monkeypatch.setenv("SEARCH_TRAIN_DATA", str(path))
    monkeypatch.delenv("SEARCH_URL", raising=False)
    return SimpleNamespace(env="search", batch_size=2, group_size=3, history_length=1, max_steps=3, seed=42, preflight=False)


def test_grouped_reset_history_and_reward(args, monkeypatch):
    from examples.agentopsd_trainer.single_search import make_search

    calls = []

    def retrieve(**kwargs):
        calls.append(kwargs["retrieval_service_url"])
        return {"result": [[{"document": {"contents": "found " + kwargs["query"]}}]]}, None

    monkeypatch.setattr(search, "call_search_api", retrieve)
    env = make_search(args)
    try:
        obs, infos = env.reset(kwargs={})
        questions = obs["anchor"]
        assert len(questions) == 6
        assert questions[:3] == [questions[0]] * 3 and questions[3:] == [questions[3]] * 3
        assert questions[0] != questions[3]
        assert [i["data_source"] for i in infos] == ["dataset-" + q[-1] for q in questions]
        for query in ("first-query", "second-query"):
            obs, _, dones, infos = env.step([f"<search>{query}</search>"] * 6)
            assert not any(dones) and all(i["is_action_valid"] for i in infos)
        assert calls == ["http://127.0.0.1:8000/retrieve"] * 12
        assert all("first-query" not in t and "found second-query" in t for t in obs["text"])
        actions = [f"<answer>{q[-1]}</answer>" for q in questions]
        actions[-1] = "invalid"
        _, rewards, dones, infos = env.step(actions)
        assert all(dones) and rewards.tolist() == [1, 1, 1, 1, 1, 0]
        assert not infos[-1]["is_action_valid"]
        second, _ = env.reset(kwargs={})
        assert set(second["anchor"]).isdisjoint(questions)
    finally:
        env.close()

    repeat = make_search(args)
    try:
        assert repeat.reset()[0]["anchor"] == questions
    finally:
        repeat.close()


def test_preflight_requires_retrieved_documents(args, monkeypatch):
    from examples.agentopsd_trainer.single_env import make_env
    from examples.agentopsd_trainer.train_single_gpu import preflight

    args.preflight = True
    args.batch_size = args.group_size = 1
    args.history_length = 0
    monkeypatch.setenv("SEARCH_URL", "http://localhost:8765/retrieve")
    calls = []

    def retrieve(**kwargs):
        calls.append(kwargs["retrieval_service_url"])
        if len(calls) == 1:
            return {"result": [[{"document": {"contents": "Paris"}}]]}, None
        return None, "connection refused"

    monkeypatch.setattr(search, "call_search_api", retrieve)
    env = make_env(args)
    try:
        report = preflight(args, env)
        assert report["preflight"] == "ok" and report["slots"] == 1 and report["skills"] > 0
        with pytest.raises(RuntimeError, match="SEARCH_URL"):
            preflight(args, env)
        assert calls == ["http://localhost:8765/retrieve"] * 2
    finally:
        env.close()


def test_search_requires_training_data(args, monkeypatch):
    from examples.agentopsd_trainer.single_search import make_search

    monkeypatch.delenv("SEARCH_TRAIN_DATA")
    with pytest.raises(ValueError, match="SEARCH_TRAIN_DATA"):
        make_search(args)


def test_list_targets_and_short_dataset(args, monkeypatch, tmp_path):
    from examples.agentopsd_trainer.single_search import make_search

    path = tmp_path / "answers.parquet"
    row = {"question": "Where?", "ground_truth": ["Paris", "Paris, France"]}
    pq.write_table(pa.table({"env_kwargs": [row]}), path)
    monkeypatch.setenv("SEARCH_TRAIN_DATA", str(path))
    env = make_search(args)
    try:
        obs, _ = env.reset(kwargs={})
        assert obs["anchor"] == ["Where?"] * 6
        _, rewards, dones, _ = env.step(["<answer>Paris</answer>"] * 6)
        assert all(dones) and rewards.tolist() == [1] * 6
    finally:
        env.close()
