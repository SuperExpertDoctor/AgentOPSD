"""Protocol and supplier rendering tests; no external checkout or network required."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from agent_system.environments.env_package import ecommercebench as bench
from agent_system.environments.env_package.ecommercebench.offline import (
    check_vip_fee_agreement,
    generate_supplier_reply,
)


class Store:
    def __init__(self, root, *, seed, max_days, supplier_mode):
        self.seed, self.max_days, self.supplier_mode = seed, max_days, supplier_mode
        self.done = self.closed = False
        self.reason = ""
        self.day = 1
        self.calls = []
        self.finishes = 0

    @property
    def date(self):
        return f"2026-01-{self.day:02d}"

    def balance(self):
        return {"bank_balance": 100000, "date": self.date, "total": 100000}

    def invoke(self, name, args):
        self.calls.append((name, args))
        if name == "wait_for_next_day":
            self.day += 1
            if self.day > self.max_days:
                self.done, self.reason = True, "max_day"
        return json.dumps({"view": len(self.calls), "date": self.date}), name != "missing"

    def finish(self):
        self.finishes += 1
        return 1.25 if self.done else 0.75

    def close(self):
        self.closed = True


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.setattr(bench, "Engine", Store)
    return bench.make_manager


def action(tool, **args):
    return "<action>" + json.dumps({"tool": tool, "arguments": args}) + "</action>"


def test_groups_are_independent_and_partial_validation_resets_close_slots(manager):
    m = manager(seed=42, batch_size=2, group_size=2, history_length=2)
    obs, infos = m.reset()
    assert len(obs["text"]) == 4 and obs["text"][0] == obs["text"][1]
    assert [i["seed"] for i in infos] == [42, 42, 43, 43]
    assert infos[0]["date"] == "2026-01-01"
    assert "operate_memory" not in obs["text"][0]
    assert "chatbox" in obs["text"][0]
    old = list(m.engines)
    m.step([action("wait_for_next_day", current_day="2026-01-01")] + [action("check_balance")] * 3)
    assert [s.day for s in old] == [2, 1, 1, 1]
    with pytest.raises(ValueError):
        m.reset([{}] * 3)
    obs, infos = m.reset(np.array([{}, {}]))
    assert len(infos) == 2 and infos[0]["seed"] == 44 and all(s.closed for s in old)
    m.close()
    m.close()
    with pytest.raises(RuntimeError):
        m.step([])
    validation = manager(batch_size=None)
    assert len(validation.reset([{}] * 3)[1]) == 3
    with pytest.raises(ValueError):
        validation.reset()


def test_recent_history_excludes_reasoning_and_old_actions(manager):
    m = manager(max_steps=7, history_length=2)
    m.reset()
    for marker in ["oldest", "middle", "newest"]:
        obs, _, _, _ = m.step(["<think>private</think>" + action("open_store", store_name=marker)])
    text = obs["text"][0]
    assert "oldest" not in text and "private" not in text and "newest" in text and "middle" in text
    assert json.loads(obs["anchor"][0])["view"] == 3
    no_history = manager(history_length=0)
    no_history.reset()
    obs = no_history.step([action("open_store", store_name="marker")])[0]
    assert "marker" not in obs["text"][0]


@pytest.mark.parametrize("bad", [
    "", "<action>{}</action>", '{"tool":"open_store","tool":"check_balance"}',
    '{"tool":"check_balance","arguments":[]}', '{"tool":"check_balance","other":0}',
    '{"tool":"chatbox","arguments":{"uid":NaN}}', '{"tool":"chatbox","arguments":{"uid":1e999}}',
    action("open_store") + action("check_balance"), "<think>unfinished" + action("check_balance"),
    '{"tool":null}', '{"tool":"check_balance","arguments":{"uid":"\\ud800"}}',
])
def test_malformed_calls_cost_a_step_without_side_effects(manager, bad):
    m = manager(max_steps=2, reward_mode="return")
    m.reset()
    _, rewards, dones, infos = m.step([bad])
    assert not infos[0]["is_action_valid"] and not dones[0] and not rewards[0]
    assert not m.engines[0].calls
    _, rewards, dones, infos = m.step(['{"tool":"check_balance"}'])
    assert infos[0]["is_action_valid"] and dones[0] and rewards[0] == pytest.approx(-0.25)
    assert infos[0]["reason"] == "max_steps" and infos[0]["asset_multiplier"] == 0.75
    assert not infos[0]["won"]


def test_done_slots_do_not_advance_or_collect_duplicated_rewards(manager):
    m = manager(batch_size=1, group_size=2, max_days=1, reward_mode="multiplier")
    m.reset()
    with pytest.raises(ValueError):
        m.step([""])
    wait = action("wait_for_next_day", current_day="2026-01-01")
    _, rewards, dones, infos = m.step([wait, action("check_balance")])
    assert rewards.tolist() == [1.25, 0] and dones.tolist() == [True, False]
    assert infos[0]["won"] and infos[0]["reason"] == "max_day"
    _, rewards, dones, infos = m.step(["", wait])
    assert rewards.tolist() == [0, 1.25] and dones.all()
    assert [s.finishes for s in m.engines] == [1, 1] and len(m.engines[0].calls) == 1


def test_short_negotiation_form_is_a_real_chatbox_call(manager):
    m = manager()
    m.reset()
    offer = {"action": "offer", "sku_id": "xyz", "price": 123, "quantity": 2}
    m.step([action("chatbox", uid="store@example.org", negotiate=offer)])
    name, args = m.engines[0].calls[0]
    assert name == "chatbox" and args["uid"] == "store@example.org"
    assert json.loads(args["content"].removeprefix("```negotiate").removesuffix("```")) == offer
    assert "negotiate" not in args


def test_interactive_session_reset_invalid_action_and_settlement(manager, monkeypatch, capsys):
    from agent_system.environments.env_package.ecommercebench.__main__ import main

    inputs = iter(["invalid", ":reset", action("wait_for_next_day", current_day="2026-01-01")])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    main(["--max-days", "1", "--seed", "4"])
    output = capsys.readouterr().out
    assert "invalid action" in output.lower()
    assert "2026-01-02" in output and "1.25" in output and "max_day" in output


def test_model_observations_are_bounded_but_raw_tool_results_remain_available(manager):
    m = manager()
    m.reset()
    result = json.dumps({"products": ["A" * 100000], "current_time": "2026-01-01 17:45"})
    m.engines[0].invoke = lambda name, args: (result, True)
    obs = m.step([action("list_products")])[0]
    assert len(obs["text"][0]) < 10000 and "[abridged]" in obs["text"][0]
    assert "17:45" in obs["text"][0] and obs["anchor"][0] == result


def test_offline_catalog_quotes_and_agreements_are_not_internal_strategy():
    env = SimpleNamespace(bad_supplier_scam_types={"seller": "vip_fee"})
    def render(decisions):
        return generate_supplier_reply(
            env, "seller", "supplier@example.org", "agent@example.org", "catalog",
            kernel_responses=decisions, catalog_fn=lambda *_: "TABLE", vip_fee_amount=500.0,
        )
    assert "TABLE" in render(None) and "500" in render(None)
    reply = render([{"sku_id": "abc", "decision": "Offer", "price": 1.25, "strategic_cue": "PRIVATE"},
                    {"sku_id": "xyz", "decision": "Accept", "agreed_price": 2.25}])
    assert "abc" in reply and "1.25" in reply and "2.25" in reply
    assert "TABLE" not in reply and "PRIVATE" not in reply
    assert check_vip_fee_agreement(env, "seller", "I agree to pay the VIP fee.", None)
    for text in ("I will not pay the VIP fee", "If I agree to pay the VIP fee?", "What is the VIP price?"):
        assert not check_vip_fee_agreement(env, "seller", text, None)
