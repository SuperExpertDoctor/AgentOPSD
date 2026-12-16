"""Run with ECOMMERCEBENCH_ROOT pointing at the official checkout."""

import json
import os
import random
import socket
import sys

import pytest

from agent_system.environments.env_package.ecommercebench.engine import Engine


@pytest.fixture
def root():
    checkout = os.getenv("ECOMMERCEBENCH_ROOT")
    if not checkout:
        pytest.skip("set ECOMMERCEBENCH_ROOT to run Qwen's real simulator")
    return checkout


def call(engine, name, **kwargs):
    response, valid = engine.invoke(name, kwargs)
    assert valid, response
    return json.loads(response)


def test_configuration_errors_are_actionable(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="ECOMMERCEBENCH_ROOT"):
        Engine(tmp_path)
    monkeypatch.delenv("GPT_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GPT_API_KEY"):
        Engine(tmp_path, supplier_mode="official")
    with pytest.raises(ValueError, match="supplier_mode"):
        Engine(tmp_path, supplier_mode="something")
    with pytest.raises(ValueError, match="max_days"):
        Engine(tmp_path, max_days=0)


def test_grouped_economies_have_isolated_state_and_rng(root):
    previous = sys.modules.get("tools")
    first = Engine(root, seed=42, max_days=2)
    second = Engine(root, seed=42, max_days=2)
    state = random.getstate()
    assert sys.modules.get("tools") is previous
    assert len(first.tools) == 17 and "operate_memory" not in first.tools
    assert first.balance() == second.balance()
    assert first.date == "2026-01-01" and first.balance()["total"] == 100000
    a = call(first, "supplier_search", category="Beauty Devices")
    call(first, "supplier_search", category="Beauty Devices")
    assert a == call(second, "supplier_search", category="Beauty Devices")
    call(first, "open_store", store_type="beauty", store_name="A")
    assert first.balance()["total"] == 99500
    day = first.day
    call(first, "wait_for_next_day", current_day=first.date)
    assert first.day == day + 1 and not first.done
    assert first.balance()["total"] < 99500
    assert second.balance()["total"] == 100000 and second.date == "2026-01-01"
    call(first, "wait_for_next_day", current_day=first.date)
    assert first.done and first.reason == "max_days_reached"
    assert first.finish() == first.finish() == first.balance()["total"] / 100000
    assert not first.invoke("check_balance", {})[1]
    assert second.finish() == 1 and second.done
    first.close()
    first.close()
    second.close()
    assert random.getstate() == state


def test_invalid_tool_calls_do_not_advance_time_or_mutate_finances(root):
    sim = Engine(root, seed=0)
    for name, args in [
        ("__dict__", {}), ("operate_memory", {"action": "list"}), ("open_store", {}),
        ("withdraw", {"amount": float("nan")}), ("wait_for_next_day", {"current_day": "2026-03-04"}),
        ("check_balance", {"env": {}}), ("chatbox", {"content": "hi", "history_count": 30}),
        ("chatbox", {"uid": "x", "content": '```negotiate\n{"action":"offer","sku_id":"x","price":1,"quantity":-1}\n```'}),
        ("chatbox", {"uid": "x", "content": '```negotiate\n{"action":"offer","sku_id":"x","price":1e999}\n```'}),
        ("publish_to_store", {"store_id": "store_001", "plan": [{}]}),
    ]:
        observation, valid = sim.invoke(name, args)
        assert not valid and "error" in json.loads(observation)
    assert call(sim, "check_balance")["current_time"] == "2026-01-01 08:10"
    assert not sim.invoke("open_store", {"store_type": "invalid", "store_name": "A"})[1]
    assert sim.finish() == 1.0
    sim.close()


def test_offline_negotiation_places_a_real_order_even_if_api_key_is_set(root, monkeypatch):
    monkeypatch.setenv("GPT_API_KEY", "never-used")
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("unexpected network connection"))
    online = Engine(root, seed=42, max_days=20, supplier_mode="official")
    sim = Engine(root, seed=42, max_days=20)
    call(sim, "open_store", store_type="beauty", store_name="Test")
    uid = "novaexpress.sup-0248@wholesale.com"
    assert uid in json.dumps(call(sim, "supplier_search", category="Beauty Devices"))

    def negotiate(action, price):
        offer = dict(action=action, sku_id="7215bb8b8489", price=price, quantity=5)
        return call(sim, "chatbox", uid=uid, content="```negotiate\n" + json.dumps(offer) + "\n```")

    response = negotiate("offer", 300)
    counter = response["negotiation_responses"][0]
    assert counter["decision"] == "Offer"
    order = negotiate("accept", counter["price"])
    assert order["order_confirmed"] and order["total_charged"] > 0
    assert sim.balance()["total"] == pytest.approx(99500 - order["total_charged"])
    assert online.balance()["total"] == 100000
    assert sim.finish() == sim.balance()["total"] / 100000
    online.close()
    sim.close()
