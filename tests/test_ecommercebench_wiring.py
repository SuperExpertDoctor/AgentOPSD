import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from agent_system.environments import make_envs
from examples.agentopsd_trainer import train_single_gpu as train
from examples.agentopsd_trainer.single_env import make_env


@pytest.fixture
def factory(monkeypatch):
    def make_manager(**kwargs):
        return kwargs

    module = SimpleNamespace(make_manager=make_manager)
    monkeypatch.setitem(sys.modules, "agent_system.environments.env_package.ecommercebench", module)


@pytest.mark.parametrize("name", ["E-CommerceBench", "ecommercebench"])
def test_ray_factory_uses_store_settings_and_separate_validation_seeds(factory, name):
    config = OmegaConf.load(Path(__file__).parents[1] / "verl/trainer/config/ppo_trainer.yaml")
    config.env.env_name = name
    config.env.rollout.n = 4
    config.env.history_length, config.env.max_steps = 2, 45
    config.env.ecommercebench.root = "/datasets/E-CommerceBench"
    config.env.ecommercebench.max_days = 7
    config.env.ecommercebench.reward_mode = "multiplier"
    config.data.train_batch_size, config.data.val_batch_size = 3, None
    train_env, val_env = make_envs(config)
    common = dict(history_length=2, max_steps=45, root="/datasets/E-CommerceBench",
                  max_days=7, reward_mode="multiplier")
    assert train_env == dict(batch_size=3, group_size=4, seed=config.env.seed, **common)
    assert val_env == dict(batch_size=None, group_size=1, seed=config.env.seed + 1000, **common)


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_single_gpu_preflight_opens_a_store_then_advances_correct_date(factory, monkeypatch, limit):
    args = train.parse_args(["--env", "ecommercebench", "--preflight", "--max-steps", str(limit),
                             "--batch-size", "2", "--group-size", "2", "--history-length", "2"])
    assert make_env(args) == dict(batch_size=2, group_size=2, max_steps=limit, history_length=2, seed=42)
    monkeypatch.setattr(train, "load_skills", lambda args: SimpleNamespace(skill_contents=["store"]))
    calls = []
    dates = ["2026-02-03"] * 2 + ["2026-04-05"] * 2
    obs = {"text": dates}
    infos = [{"date": date, "is_action_valid": True} for date in dates]

    def step(texts):
        actions = [json.loads(t.removeprefix("<action>").removesuffix("</action>")) for t in texts]
        expected = ["open_store", "check_balance", "wait_for_next_day"][len(calls)]
        assert len(actions) == 4 and all(a["tool"] == expected for a in actions)
        if expected == "open_store":
            assert all(a["arguments"]["store_type"] == "fashion" and a["arguments"]["store_name"] for a in actions)
        if expected == "wait_for_next_day":
            assert [a["arguments"]["current_day"] for a in actions] == dates
        calls.append(expected)
        return obs, [0.0] * 4, [len(calls) >= limit] * 4, infos

    result = train.preflight(args, SimpleNamespace(reset=lambda kwargs: (obs, infos), step=step))
    assert len(calls) == limit and result["done"] == result["slots"] == 4


def test_ray_slots_do_not_embed_simulator_state(tmp_path):
    parquet = pytest.importorskip("pyarrow.parquet")
    from examples.data_preprocess.ecommercebench import write_slots

    write_slots(tmp_path, train_size=4, val_size=2)
    for split, size in [("train", 4), ("test", 2)]:
        rows = parquet.read_table(tmp_path / f"{split}.parquet").to_pylist()
        assert [row["env_kwargs"] for row in rows] == [{"slot": i} for i in range(size)]
        assert all(row["prompt"] == [{"role": "user", "content": ""}] for row in rows)
