"""One isolated episode backed by QwenLM/E-CommerceBench's official simulator."""

import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import sys
from functools import lru_cache, partial
from pathlib import Path
from threading import Lock

from jsonschema import Draft7Validator


_LOAD_LOCK = Lock()


def _load(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        for key in list(sys.modules):
            if key == name or key.startswith(name + "."):
                del sys.modules[key]
        raise
    return module


@lru_cache(maxsize=None)
def _runtime(root, supplier_mode):
    # Never claim the generic top-level names 'tools' or 'agent'. Separate
    # namespaces also allow official and offline NPCs in the same process.
    key = hashlib.sha256(os.fsencode(root)).hexdigest()[:16]
    name = f"_agentopsd_ecb_{key}_{supplier_mode}"
    tools = _load(name, root / "tools/__init__.py")
    simulator = importlib.import_module(f"{name}.ecommerce_env")
    runner = _load(name + "_manager", root / "agent/ecommerce_tool_manager.py")
    if supplier_mode == "offline":
        from .offline import check_vip_fee_agreement, generate_supplier_reply

        tools.chatbox.generate_supplier_reply = partial(
            generate_supplier_reply,
            catalog_fn=tools.opponent.chatbox_helpers._build_product_table,
            vip_fee_amount=tools.opponent.scam_handler.VIP_FEE_AMOUNT,
        )
        tools.chatbox.check_vip_fee_agreement = check_vip_fee_agreement
        tools.chatbox._call_supplier_llm = None

    # Long-term notes and arbitrary conversation retrieval would bypass the
    # environment manager's short observation window.
    classes = {k: v for k, v in tools.ecommerce_tool_map.items() if k != "operate_memory"}
    schemas = {name: cls.get_info()["function"] for name, cls in classes.items()}
    schemas["chatbox"]["parameters"]["properties"].pop("history_count", None)
    validators = {}
    for tool, schema in schemas.items():
        params = schema["parameters"]
        params["additionalProperties"] = False
        for prop in params["properties"].values():
            if prop["type"] == "array":
                prop["minItems"] = 1
                if prop["items"]["type"] == "object":
                    prop["items"]["additionalProperties"] = False
        validators[tool] = Draft7Validator(params)
    return simulator.EcommerceEnv, runner.EcommerceToolManager, classes, schemas, validators


def _validate_chat(args):
    if not (args.get("uid") or args.get("uids")) or not args["content"].strip():
        raise ValueError("Specify a supplier uid or uids and nonempty content")
    # The official parser tolerates malformed lines and coerces quantities.
    # Check the original payload first, before any inventory or cash mutation.
    content = args["content"]
    blocks = re.findall(r"```negotiate\s*([\s\S]*?)```", content)
    if len(blocks) != content.count("```negotiate"):
        raise ValueError("Unclosed negotiate block")
    for block in blocks:
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            data = [json.loads(line) for line in block.splitlines() if line.strip()]
        rows = data if isinstance(data, list) else [data]
        if not rows:
            raise ValueError("Empty negotiate block")
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("sku_id"), str) or not row["sku_id"].strip():
                raise ValueError("Negotiation requires a sku_id")
            action = str(row.get("action", "")).lower()
            if action not in ("offer", "accept", "reject"):
                raise ValueError("Expected offer, accept or reject")
            qty = row.get("quantity", 1)
            if type(qty) is not int or not 1 <= qty <= 10**9:
                raise ValueError("Expected a positive integer quantity up to 1e9")
            price = row.get("price")
            if action == "offer" or "price" in row:
                if type(price) not in (float, int) or not 0 < price <= 10**12:
                    raise ValueError("Expected a positive price up to 1e12")


def _valid(result):
    if result.get("error") or result.get("success") is False:
        return False
    for field in ("results", "negotiation_responses", "responses"):
        rows = result.get(field)
        if isinstance(rows, list) and rows and all(isinstance(r, dict) and r.get("error") for r in rows):
            return False
    return True


class Engine:
    def __init__(self, root=None, *, seed=0, max_days=365, supplier_mode="offline"):
        if supplier_mode not in ("offline", "official"):
            raise ValueError("supplier_mode must be offline or official")
        if supplier_mode == "official" and not os.getenv("GPT_API_KEY"):
            raise ValueError("Official supplier replies require GPT_API_KEY")
        if type(max_days) is not int or not 1 <= max_days <= 365:
            raise ValueError("max_days must be between 1 and 365")
        root = root or os.getenv("ECOMMERCEBENCH_ROOT")
        if not root or not (Path(root) / "tools/ecommerce_env.py").is_file():
            raise FileNotFoundError("Set ECOMMERCEBENCH_ROOT to the QwenLM/E-CommerceBench checkout")
        with _LOAD_LOCK:
            simulator, runner, classes, self.tools, self._validators = _runtime(Path(root).resolve(), supplier_mode)
        # Construct directly rather than calling runner.init(): its CLI setup
        # writes shared log files, imports global 'tools' and ignores seed.
        self._manager = runner()
        self._manager.env = simulator(max_day=max_days, seed=seed)
        self._manager._ecommerce_tool_map = classes
        self._job = {"final_day": self.day}
        self._score = None

    @property
    def day(self):
        return self._manager.env.day_count

    @property
    def date(self):
        return self._manager.env.current_time.date().isoformat()

    @property
    def done(self):
        return self._score is not None or self._manager.env.is_done

    @property
    def reason(self):
        return self._manager.env.termination_reason or ("max_steps_reached" if self._score is not None else "")

    def balance(self):
        return self._manager.env.get_balance()

    def invoke(self, name, arguments):
        if self.done:
            return json.dumps({"error": "Episode ended"}), False
        if not isinstance(name, str) or name not in self.tools:
            return json.dumps({"error": "Unknown tool"}), False
        try:
            json.dumps(arguments, allow_nan=False)
            error = next(self._validators[name].iter_errors(arguments), None)
            if error:
                raise ValueError(error.message[:300])
            if name == "chatbox":
                _validate_chat(arguments)
            elif name == "wait_for_next_day" and arguments["current_day"] != self.date:
                raise ValueError(f"Expected current_day={self.date}")
            elif name in ("set_prices", "publish_to_store"):
                for item in arguments.get("prices", arguments.get("plan")):
                    if not 0 < item.get("price", item.get("retail_price")) <= 10**12:
                        raise ValueError("Expected a positive price up to 1e12")
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            return json.dumps({"error": str(exc)[:300]}), False

        call = {"tool_name": name, "tool_args": arguments}
        response, = self._manager.ask_code_exec(self._job, [call])
        result = json.loads(response)
        return response, _valid(result)

    def finish(self):
        if self._score is None:
            # Settle outstanding returns/escrow even on a truncated episode.
            assets = self._manager.snapshot_final_state(self._job)
            self._score = assets / self._manager.env.initial_balance
            if not math.isfinite(self._score):
                raise FloatingPointError("Non-finite E-CommerceBench score")
        return self._score

    def close(self):
        self._manager.close()
        self._manager.env = None
