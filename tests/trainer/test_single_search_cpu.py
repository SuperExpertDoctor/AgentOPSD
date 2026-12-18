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


def test_search_evidence_and_outcomes_are_counted_per_episode(args, monkeypatch):
    from examples.agentopsd_trainer.single_search import make_search

    def retrieve(query, **kwargs):
        if query == "offline":
            return None, "connection refused"
        return {"result": [[{"document": {"contents": f"Found\n{query}"}}]]}, None

    monkeypatch.setattr(search, "call_search_api", retrieve)
    env = make_search(args)
    try:
        obs, _ = env.reset()
        questions = obs["anchor"]
        correct = [f"Answer: {q[-1]}" for q in questions]
        assert all("<think>" not in text and "Search:" in text for text in obs["text"])
        obs, _, dones, infos = env.step([
            "Search: first", "Search: second", "Search: offline",
            correct[3], "Search:  ", "Search: first\nAnswer: second",
        ])
        assert dones.tolist() == [False, False, False, True, False, False]
        assert [bool(i["is_action_valid"]) for i in infos] == [True, True, True, True, False, False]
        assert "Found\nfirst" in obs["text"][0] and "Found\nsecond" not in obs["text"][0]
        assert "Found\nsecond" in obs["text"][1] and "Answer:" in obs["text"][1]
        obs, rewards, _, _ = env.step(["Search: more", "Answer: wrong", correct[2], "", "", ""])
        assert rewards[1] == 0 and rewards[2] == 1
        assert "Search:" not in obs["text"][0].split("Question:")[-1]
        _, rewards, dones, infos = env.step([correct[0], "", "", "", "Search: late", ""])
        assert all(dones) and rewards[0] == 1
        assert not infos[4]["is_action_valid"]
        assert env.search_metrics() == {
            "search_requests": 4,
            "searches_with_docs": 3,
            "retrieval_episode_rate": 2 / 6,
            "retrieved_correct_rate": 1 / 6,
        }
        env.reset()
        assert not any(env.search_metrics().values())
    finally:
        env.close()


def test_search_observes_current_results_without_history_and_ignores_empty_tags(args, monkeypatch):
    from examples.agentopsd_trainer.single_search import make_search

    def retrieve(query, **kwargs):
        return {"result": [[{"document": {"contents": f"Result for {query}"}}]]}, None

    monkeypatch.setattr(search, "call_search_api", retrieve)
    args.history_length = 0
    args.batch_size = 1
    env = make_search(args)
    try:
        env.reset()
        obs, _, _, infos = env.step(["<search> </search>", "Search: old", "Search: a <answer>b</answer>"])
        assert [bool(i["is_action_valid"]) for i in infos] == [False, True, False]
        assert env.search_metrics()["search_requests"] == 1
        assert "Result for old" in obs["text"][1]
        obs, _, _, _ = env.step(["", "Search: new", ""])
        assert "Result for new" in obs["text"][1] and "Result for old" not in obs["text"][1]
    finally:
        env.close()
