"""CPU tests; set COMMERCEAGENTBENCH_ROOT to exercise the upstream verifiers."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from agent_system.environments import make_envs
from agent_system.environments.env_package import commerceagentbench as cab


AUDIT = "file-commerce-ops-lc-eco-tote-discrepancy-audit"
OUTPUT = "outputs/discrepancy_audit.json"


def action(tool, **kwargs):
    return "<action>" + json.dumps({"tool": tool, **kwargs}) + "</action>"


@pytest.fixture
def task(monkeypatch):
    calls = []
    fixture = cab.Task(
        AUDIT, Path("unused"), "Check the invoice.", {"workspace/details.txt": "details: ABC"}, (OUTPUT,)
    )

    def grade(self, outputs):
        calls.append(outputs.copy())
        passed = outputs.get(OUTPUT) == "approved"
        return {"won": passed, "capacity_score": 1.0 if passed else 0.25}

    monkeypatch.setattr(cab, "load_tasks", lambda *args, **kwargs: [fixture])
    monkeypatch.setattr(cab.Task, "grade", grade)
    return calls


def test_group_isolation_terminal_idempotence_and_reset(task):
    manager = cab.make_manager(batch_size=1, group_size=2, max_steps=6)
    obs, infos = manager.reset({})
    assert obs["text"][0] == obs["text"][1]
    assert "Check the invoice." in obs["text"][0]
    assert "workspace/details.txt" in obs["anchor"][0]
    assert infos[0]["task_id"] == infos[1]["task_id"] == AUDIT
    _, rewards, dones, _ = manager.step([action("write", path=OUTPUT, content="appro"), action("list")])
    assert rewards.tolist() == [0, 0] and not dones.any()
    obs, _, _, infos = manager.step([
        action("write", path=OUTPUT, append=True, content="ved"),
        action("read", path=OUTPUT),
    ])
    assert not infos[1]["is_action_valid"] and "appro" not in obs["text"][1]
    obs, rewards, dones, infos = manager.step([action("finish"), action("list")])
    assert rewards.tolist() == [1, 0] and dones.tolist() == [True, False]
    assert infos[0]["won"] and not infos[1]["won"]
    terminal = obs["text"][0]
    obs, rewards, dones, infos = manager.step([action("write", path=OUTPUT, content="x"), action("finish")])
    assert rewards.tolist() == [0, 0] and dones.all()
    assert obs["text"][0] == terminal and infos[0]["won"]
    assert task == [{OUTPUT: "approved"}, {}]
    obs, _ = manager.reset({})
    assert "appro" not in obs["text"][0] and "Observation 1:" not in obs["text"][0]
    manager.close()


@pytest.mark.parametrize("length", [0, 1, 2])
def test_bounded_recent_previous_pairs_and_current_observation(task, length):
    manager = cab.make_manager(history_length=length)
    manager.reset({})
    for offset in range(3):
        obs, _, _, _ = manager.step([action("read", path="workspace/details.txt", offset=offset)])
    text = obs["text"][0]
    assert "tails: ABC" in obs["anchor"][0] and obs["anchor"][0] in text
    assert len(manager.memory[0]) == length
    for step in range(1, 4):
        assert (f"Observation {step}:" in text) == (step > 3 - length)
        assert (f"Action {step}:" in text) == (step > 3 - length)


@pytest.mark.parametrize("bad", [
    "bash ls", "<action>{}</action>", action("shell", command="ls"),
    action("list") + action("finish"), action("read", path="../private/expected_answer.json"),
    action("read", path="workspace/details.txt", offset=-1), action("read", path="/etc/passwd"),
    action("write", path="outputs/../answer.json", content="x"),
    action("write", path="workspace/details.txt", content="x"),
    action("write", path=OUTPUT, content=["x"]), action("finish", command="ls"),
])
def test_invalid_actions_do_not_mutate_workspace(task, bad):
    manager = cab.make_manager(max_steps=2, reward_mode="capacity")
    manager.reset({})
    _, rewards, dones, infos = manager.step([bad])
    assert not infos[0]["is_action_valid"] and not dones[0] and rewards[0] == 0
    obs, rewards, dones, infos = manager.step([action("read", path="workspace/details.txt")])
    assert infos[0]["is_action_valid"] and dones[0] and not infos[0]["won"]
    assert rewards[0] == 0.25 and task == [{}]
    assert "details: ABC" in obs["anchor"][0]


def test_manager_factory_uses_grouped_train_and_ungrouped_validation(task):
    config = OmegaConf.load(Path(__file__).parents[1] / "verl/trainer/config/ppo_trainer.yaml")
    config.env.env_name = "CommerceAgentBench"
    config.env.rollout.n = 3
    config.data.train_batch_size, config.data.val_batch_size = 2, 1
    train, val = make_envs(config)
    assert len(train.reset({})[1]) == 6 and len(val.reset({})[1]) == 1
    with pytest.raises(ValueError):
        train.step([action("finish")])
    assert not task


@pytest.mark.parametrize("val_size", [None, 4])
def test_ray_validation_uses_actual_slot_count_including_last_partial_batch(task, val_size):
    config = OmegaConf.load(Path(__file__).parents[1] / "verl/trainer/config/ppo_trainer.yaml")
    config.env.env_name = "CommerceAgentBench"
    config.data.val_batch_size = val_size
    _, val = make_envs(config)
    if val_size is None:
        with pytest.raises(ValueError, match="data.val_batch_size"):
            val.reset(None)
    for size in (4, 2, 4):
        slots = np.array([{"slot": i} for i in range(size)], dtype=object)
        obs, infos = val.reset(kwargs=slots)
        assert len(obs["text"]) == len(infos) == size
        _, rewards, dones, _ = val.step([action("finish")] * size)
        assert len(rewards) == size and dones.all()


def test_unsupported_task_fails_before_loading_grader(tmp_path):
    with pytest.raises(ValueError, match="Unsupported"):
        cab.make_manager(root=tmp_path, task_ids=["browser-unsupported"])


def test_skill_files_exist_and_reference_no_private_data():
    directory = Path(__file__).parents[1] / "skills/commerceagentbench"
    mapping = json.loads((directory / "skill_mapping.json").read_text(encoding="utf-8"))
    assert "general_skills" in mapping["skill_files"]
    for file in mapping["skill_files"].values():
        content = (directory / file).read_text(encoding="utf-8")
        assert content and "expected_answer" not in content


def test_offline_ray_slot_preparation(tmp_path):
    parquet = pytest.importorskip("pyarrow.parquet")
    from examples.data_preprocess.commerceagentbench import write_slots

    write_slots(tmp_path, train_size=4, val_size=2)
    rows = parquet.read_table(tmp_path / "train.parquet").to_pylist()
    assert len(rows) == 4 and rows[0]["prompt"] == [{"role": "user", "content": ""}]
    assert [row["extra_info"]["index"] for row in rows] == list(range(4))
    val = parquet.read_table(tmp_path / "test.parquet").to_pylist()
    assert [row["env_kwargs"]["slot"] for row in val] == [0, 1]


@pytest.mark.skipif(not os.getenv("COMMERCEAGENTBENCH_ROOT"), reason="no upstream checkout")
def test_official_partial_credit_and_malformed_deliverable():
    manager = cab.make_manager(task_ids=[AUDIT], max_steps=2, reward_mode="capacity")
    manager.reset({})
    audit = {"material_discrepancies": [], "non_material_examined": [], "decision_enum": "compliant"}
    manager.step([action("write", path=OUTPUT, content=json.dumps(audit))])
    _, rewards, _, infos = manager.step([action("finish")])
    assert 0 < rewards[0] < 1 and not infos[0]["won"]
    assert rewards[0] == pytest.approx(infos[0]["capacity_score"])
    manager = cab.make_manager(task_ids=["cli-commerce-skincare-order-reconciliation"], max_steps=1)
    manager.reset({})
    _, rewards, dones, infos = manager.step([action("write", path="outputs/exceptions.json", content="[]")])
    assert dones.all() and rewards[0] == 0 and not infos[0]["won"]
    assert infos[0]["verifier_error"]


@pytest.mark.skipif(not os.getenv("COMMERCEAGENTBENCH_ROOT"), reason="no upstream checkout")
def test_official_offline_verifiers(monkeypatch):
    monkeypatch.delenv("COMMERCEAGENTBENCH_TASKS", raising=False)
    defaults = cab.load_tasks()
    assert len(defaults) == 4
    for task_id in [task.task_id for task in defaults]:
        manager = cab.make_manager(task_ids=[task_id], max_steps=3, reward_mode="binary")
        obs, _ = manager.reset({})
        assert "expected_answer.json" not in obs["text"][0]
        assert "workspace/" in obs["anchor"][0]
        manager.step([action("list")])
        _, rewards, dones, infos = manager.step([action("finish")])
        assert dones.all() and rewards.tolist() == [0] and not infos[0]["won"]
        assert 0 <= infos[0]["capacity_score"] < 1
        assert infos[0]["checks_total"] > 0
        manager.close()


@pytest.mark.parametrize("relative,output", [
    ("file/logistics/cargo-insurance-multiparty-allocation", "outputs/insurance_settlement.json"),
    ("file/commerce-ops/multilang-rfq-contradiction-extract", "outputs/rfq_analysis.json"),
])
def test_optional_pdf_text_tasks_use_real_graders(relative, output):
    root = os.getenv("COMMERCEAGENTBENCH_ROOT")
    if not root or not (Path(root) / "datasets_domain_v1" / relative).is_dir():
        pytest.skip("optional upstream task not checked out")
    pytest.importorskip("pypdf")
    task_id = relative.replace("/", "-")
    manager = cab.make_manager(task_ids=[task_id], max_steps=40)
    obs, _ = manager.reset({})
    assert output in obs["anchor"][0]
    inputs = manager.tasks[0].inputs
    pdfs = [name for name in inputs if name.endswith(".pdf")]
    assert len(pdfs) in (2, 7)
    for name in pdfs:
        obs, _, _, infos = manager.step([action("read", path=name)])
        assert infos[0]["is_action_valid"] and len(obs["anchor"][0]) > 1000
        assert "%PDF" not in obs["anchor"][0]
    manager.step([action("write", path=output, content="{}")])
    _, rewards, dones, infos = manager.step([action("finish")])
    assert dones.all() and rewards[0] == 0 and not infos[0]["won"]
    assert infos[0]["checks_total"] > 0
