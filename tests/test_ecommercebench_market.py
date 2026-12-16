"""Replay a profitable offline reference trajectory through the public manager."""

import json
import os

import pytest


@pytest.mark.skipif(not os.getenv("ECOMMERCEBENCH_ROOT"), reason="Requires the official E-CommerceBench checkout")
def test_offline_procurement_sales_and_settlement():
    from agent_system.environments.env_package.ecommercebench import make_manager

    manager = make_manager(
        root=os.environ["ECOMMERCEBENCH_ROOT"], batch_size=1, group_size=1, seed=42,
        max_days=21, max_steps=50, supplier_mode="offline", reward_mode="multiplier",
    )

    def step(tool, *, terminal=False, **arguments):
        action = json.dumps({"tool": tool, "arguments": arguments})
        obs, rewards, dones, infos = manager.step([action])
        assert infos[0]["is_action_valid"], (action, obs["anchor"][0])
        assert bool(dones[0]) == terminal
        if not terminal:
            assert rewards[0] == 0
        return json.loads(obs["anchor"][0]), infos[0], rewards[0]

    sku = "7215bb8b8489"
    supplier = "novaexpress.sup-0248@wholesale.com"

    def negotiate(action, price):
        block = json.dumps({"action": action, "sku_id": sku, "price": price, "quantity": 20})
        return step("chatbox", uid=supplier, content=f"```negotiate\n{block}\n```")[0]

    try:
        _, initial = manager.reset()
        start_day = initial[0]["day"]
        store, _, _ = step("open_store", store_type="beauty", store_name="Test")
        step("market_search", category="Beauty Devices")
        suppliers, _, _ = step("supplier_search", category="Beauty Devices")
        assert any(row["supplier_email"] == supplier for row in suppliers["results"])
        quote = negotiate("offer", 300.0)["negotiation_responses"][0]
        assert quote["decision"] == "Offer"
        order = negotiate("accept", quote["price"])
        assert order["order_confirmed"] and order["total_charged"] == pytest.approx(8977.0)

        for day in range(1, 22):
            _, info, reward = step("wait_for_next_day", current_day=f"2026-01-{day:02d}", terminal=day == 21)
            assert info["day"] == start_day + day
            if day == 8:
                plan = [{"product_id": sku, "quantity": 20, "retail_price": 680}]
                published, _, _ = step("publish_to_store", store_id=store["store_id"], plan=plan)
                assert published["results"][0]["quantity_stocked"] == 20
            if 9 <= day <= 15:
                shipment, _, _ = step("ship_orders", speed="standard")
                assert shipment["total_revenue_into_escrow"] > 0

        # Direct upstream replay: bank 89,248.55 + platform wallet 11,288.00.
        assert info["reason"] == "max_days_reached" and info["won"]
        assert info["date"] == "2026-01-22"
        assert info["asset_multiplier"] == pytest.approx(100536.55 / 100000.0, abs=1e-9)
        assert reward == pytest.approx(info["asset_multiplier"])
    finally:
        manager.close()
