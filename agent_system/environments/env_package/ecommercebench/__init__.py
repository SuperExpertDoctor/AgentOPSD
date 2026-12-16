"""Grouped, text-only AgentOPSD episodes for QwenLM/E-CommerceBench."""

import json
import math
import os
import re
from collections import deque

import numpy as np

from agent_system.environments.base import EnvironmentManagerBase
from agent_system.environments.prompts.ecommercebench import prompt

from .engine import Engine


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in action")
    return result


def _parse(text):
    if not isinstance(text, str) or len(text) > 16384:
        raise ValueError("Expected one JSON action, at most 16384 characters")
    value = re.sub(r"^\s*<think>.*?</think>\s*", "", text, count=1, flags=re.S).strip()
    tagged = re.fullmatch(r"<action>(.*)</action>", value, re.S)
    data = json.loads(tagged[1] if tagged else value, object_pairs_hook=_object)
    if not isinstance(data, dict) or not isinstance(data.get("tool"), str) or data.keys() - {"tool", "arguments"}:
        raise ValueError("Expected tool name and arguments")
    name, args = data["tool"], data.get("arguments", {})
    if not isinstance(args, dict):
        raise ValueError("Expected an arguments object")
    # Validate finite numbers and Unicode before any tool with side effects.
    normalized = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    normalized.encode("utf-8")
    if name == "chatbox" and "negotiate" in args:
        proposal = args.pop("negotiate")
        if "content" in args or not isinstance(proposal, (dict, list)):
            raise ValueError("Use either content or a structured negotiation")
        args["content"] = "```negotiate\n" + json.dumps(proposal) + "\n```"
    return name, args, normalized


def _compact(text, limit):
    if len(text) <= limit:
        return text
    # Keep result headers and the trailing date, events and order status.
    return text[:limit * 3 // 4] + "\n[abridged]\n" + text[-(limit // 4):]


class ECommerceBenchEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, *, root, batch_size, group_size, history_length, max_steps, max_days, seed,
                 reward_mode, supplier_mode):
        if (batch_size is not None and batch_size < 1) or min(group_size, max_steps) < 1 or history_length < 0:
            raise ValueError("Expected positive batch_size, group_size, max_steps and nonnegative history_length")
        if reward_mode not in ("return", "multiplier"):
            raise ValueError("reward_mode must be return or multiplier")
        if not 1 <= max_days <= 365:
            raise ValueError("max_days must be from 1 to 365")
        self.root = root
        self.batch_size, self.group_size = batch_size, group_size
        self.history_length, self.max_steps, self.max_days = history_length, max_steps, max_days
        self.next_seed = seed
        self.reward_mode, self.supplier_mode = reward_mode, supplier_mode
        self.engines = []
        self.close()

    def reset(self, kwargs=None):
        if isinstance(kwargs, (list, tuple, np.ndarray)):
            size = len(kwargs)
        elif self.batch_size is not None:
            size = self.batch_size * self.group_size
        else:
            raise ValueError("Supply a batch_size or a list of Ray rollout slots")
        if not size or size % self.group_size:
            raise ValueError("Expected a nonempty batch of complete rollout groups")
        self.close()
        self.num_envs = size
        self.seeds = [self.next_seed + i // self.group_size for i in range(size)]
        try:
            for seed in self.seeds:
                engine = Engine(self.root, seed=seed, max_days=self.max_days, supplier_mode=self.supplier_mode)
                self.engines.append(engine)
                self.current.append(json.dumps(engine.balance(), ensure_ascii=False, allow_nan=False))
        except Exception:
            self.close()
            raise
        self.next_seed += size // self.group_size
        self.results = [None] * size
        self.steps = [0] * size
        self.memory = [deque(maxlen=self.history_length) for _ in range(size)]
        return self._observations(), [self._info(i) for i in range(size)]

    def _observations(self):
        texts = [
            prompt(history=self.memory[i], current=_compact(self.current[i], 6600), date=engine.date,
                   step=min(self.steps[i] + 1, self.max_steps), max_steps=self.max_steps, max_days=self.max_days)
            for i, engine in enumerate(self.engines)
        ]
        return {"text": texts, "anchor": self.current.copy(), "image": None}

    def _info(self, i):
        engine = self.engines[i]
        return {"extra.gamefile": "ecommercebench", "seed": self.seeds[i], "date": engine.date,
                "day": engine.day, "won": False, "supplier_mode": self.supplier_mode, **(self.results[i] or {})}

    def step(self, text_actions):
        if not self.engines:
            raise RuntimeError("Reset E-CommerceBench before stepping")
        if len(text_actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions; received {len(text_actions)}")
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        infos = []
        for i, (engine, text) in enumerate(zip(self.engines, text_actions)):
            valid = False
            if self.results[i] is None:
                try:
                    name, args, action = _parse(text)
                except (ValueError, OverflowError, RecursionError) as exc:
                    action = "[invalid action]"
                    result = json.dumps({"error": str(exc)[:240]})
                else:
                    result, valid = engine.invoke(name, args)
                self.steps[i] += 1
                self.memory[i].append(
                    f"Observation {self.steps[i]}: {_compact(self.current[i], 1500)}\nAction: {_compact(action, 800)}"
                )
                self.current[i] = result
                if engine.done or self.steps[i] >= self.max_steps:
                    reason = engine.reason if engine.done else "max_steps"
                    score = engine.finish()
                    if not math.isfinite(score):
                        raise FloatingPointError("Non-finite E-CommerceBench asset multiplier")
                    self.results[i] = {"reason": reason, "asset_multiplier": score, "won": score > 1.0}
                    rewards[i] = score if self.reward_mode == "multiplier" else score - 1.0
            infos.append({**self._info(i), "is_action_valid": np.asarray(valid)})
        dones = np.asarray([result is not None for result in self.results])
        return self._observations(), rewards, dones, infos

    def close(self):
        for engine in self.engines:
            engine.close()
        self.engines, self.current, self.results, self.memory = [], [], [], []
        self.seeds, self.steps = [], []
        self.num_envs = 0


def make_manager(*, root=None, batch_size=1, group_size=1, history_length=2, max_steps=4096, max_days=None,
                 seed=0, reward_mode=None, supplier_mode=None):
    return ECommerceBenchEnvironmentManager(
        root=root, batch_size=batch_size, group_size=group_size, history_length=history_length,
        max_steps=max_steps, seed=seed,
        max_days=int(os.getenv("ECOMMERCEBENCH_MAX_DAYS", "365")) if max_days is None else max_days,
        reward_mode=reward_mode or os.getenv("ECOMMERCEBENCH_REWARD", "multiplier"),
        supplier_mode=supplier_mode or os.getenv("ECOMMERCEBENCH_SUPPLIER_MODE", "offline"),
    )
