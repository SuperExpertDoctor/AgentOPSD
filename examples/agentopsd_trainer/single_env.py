"""In-process environment batches for the single-GPU training entry point."""

import copy
import random
import re
import string
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

PACKAGES = Path(__file__).resolve().parents[2] / "agent_system/environments/env_package"


class WebshopBatch:
    """Share the immutable catalogue and Lucene index, never a shopping session."""

    def __init__(self, factory, args):
        self.args = args
        self.rng = random.Random(args.seed)
        self.slots = []
        for _ in range(args.batch_size * args.group_size):
            server = copy.copy(self.slots[0].server) if self.slots else None
            if server is not None:
                server.user_sessions = {}
            self.slots.append(factory(observation_mode="text", seed=args.seed, human_goals=False, server=server))

    @staticmethod
    def _info(env, score=0.0, done=False):
        allowed = env.get_available_actions()
        # WebShop renders Search as a button but explicitly ignores click[search].
        allowed["clickables"] = [item for item in allowed["clickables"] if item != "search"]
        search = allowed["has_search_bar"]
        # Qwen tokenizes multi-digit numbers one digit at a time. Each label must be one token.
        labels = string.ascii_letters + string.digits
        count = len(allowed["clickables"])
        choices = None if search or count > len(labels) else list(labels[:count])
        return dict(available_actions=allowed, choice_labels=choices,
                    task_score=float(score), won=bool(done and score == 1))

    def parse(self, texts):
        actions = []
        for text, info in zip(texts, self.infos, strict=True):
            text = text.rsplit("</think>", 1)[-1].strip()
            tagged = re.fullmatch(r"<action>(.*?)</action>", text, re.S)
            action = ""
            if tagged:
                action = tagged[1].strip().lower()
            elif info["available_actions"]["has_search_bar"]:
                query = text.removeprefix("Query:").strip().partition("\n")[0].strip()
                query = re.sub(r"^search\[(.*)\]$", r"\1", query, flags=re.I)
                if query and not re.search(r"[\[\]<>]", query):
                    action = f"search[{query.lower()}]"
            else:
                label = text.removeprefix("Choice:").strip()
                if label in (info["choice_labels"] or ()):
                    target = info["available_actions"]["clickables"][info["choice_labels"].index(label)]
                    action = f"click[{target}]"
                elif not info["choice_labels"] and label.isascii() and label.isdigit() and len(label) <= 4:
                    clicks = info["available_actions"]["clickables"]
                    if int(label) < len(clicks):
                        action = f"click[{clicks[int(label)]}]"
            actions.append(action)
        return self.project(actions, [1] * len(texts))

    def reset(self):
        groups = self.rng.sample(range(500, len(self.slots[0].server.goals)), self.args.batch_size)
        self.obs, self.infos = [], []
        self.done = [False] * len(self.slots)
        for i, env in enumerate(self.slots):
            env.server.user_sessions.clear()
            obs, _ = env.reset(session=groups[i // self.args.group_size])
            self.obs.append(obs)
            self.infos.append(self._info(env))
        return list(self.obs), list(self.infos)

    def project(self, actions, valid):
        for i, action in enumerate(actions):
            allowed = self.infos[i]["available_actions"]
            click = re.fullmatch(r"click\[(.+)\]", action)
            search = re.fullmatch(r"search\[([^\[\]<>\n]+)\]", action)
            legal = (click and click[1] in allowed["clickables"]) or (
                search and search[1].strip() and allowed["has_search_bar"]
            )
            if not valid[i] or not legal or self.done[i]:
                actions[i], valid[i] = "", 0
        return actions, valid

    def step(self, actions):
        rewards = [0.0] * len(self.slots)
        for i, (env, action) in enumerate(zip(self.slots, actions, strict=True)):
            if self.done[i] or not action:
                continue
            obs, score, done, _ = env.step(action)
            self.obs[i], self.done[i] = obs, done
            # Keep partial purchase scores for sparse-reward groups. Only exact matches win.
            rewards[i] = float(score) if done else 0.0
            self.infos[i] = self._info(env, score, done)
        return list(self.obs), rewards, list(self.done), [dict(info) for info in self.infos]

    def close(self):
        for env in self.slots:
            env.close()


class AlfworldBatch:
    def __init__(self, args):
        import yaml
        from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv

        config = yaml.safe_load((PACKAGES / "alfworld/configs/config_tw.yaml").read_text(encoding="utf-8"))
        base = AlfredTWEnv(config, train_eval="train")
        if not base.num_games:
            raise RuntimeError("No ALFWorld games found. Check ALFWORLD_DATA.")
        self.slots = []
        for i in range(args.batch_size * args.group_size):
            env = base.init_env(batch_size=1)
            env.seed(args.seed + i // args.group_size)
            self.slots.append(env)

    @property
    def get_admissible_commands(self):
        return [info["admissible_commands"] for info in self.infos]

    def reset(self):
        self.obs, self.infos = [], []
        self.done = [False] * len(self.slots)
        for env in self.slots:
            obs, info = env.reset()
            self.obs.append(obs[0])
            self.infos.append({k: v[0] for k, v in info.items()})
        return list(self.obs), None, list(self.infos)

    def step(self, actions):
        rewards = [0.0] * len(self.slots)
        for i, (env, action) in enumerate(zip(self.slots, actions, strict=True)):
            if self.done[i]:
                continue
            admissible = action in self.infos[i]["admissible_commands"]
            obs, _, done, info = env.step([action])
            self.obs[i], self.done[i] = obs[0], done[0]
            self.infos[i] = {k: v[0] for k, v in info.items()}
            self.infos[i]["is_action_admissible"] = admissible
            rewards[i] = 10.0 * float(self.infos[i]["won"])
        return list(self.obs), None, rewards, list(self.done), [dict(info) for info in self.infos]

    def close(self):
        for env in self.slots:
            env.close()


class ManagedBatch:
    def __init__(self, manager):
        self.manager = manager

    def reset(self, kwargs=None):
        return self.manager.reset(kwargs)

    def step(self, actions):
        return self.manager.step(actions)

    def close(self):
        self.manager.envs.close()


def make_env(args):
    if args.env in ("commerceagentbench", "ecommercebench"):
        if args.env == "ecommercebench":
            from agent_system.environments.env_package.ecommercebench import make_manager
        else:
            from agent_system.environments.env_package.commerceagentbench import make_manager

        return make_manager(batch_size=args.batch_size, group_size=args.group_size, seed=args.seed,
                            max_steps=args.max_steps, history_length=args.history_length)
    if args.env == "search":
        from .single_search import make_search
        return make_search(args)

    from agent_system.environments.env_manager import AlfWorldEnvironmentManager, WebshopEnvironmentManager

    config = SimpleNamespace(env=SimpleNamespace(history_length=args.history_length, action_only=True))
    if args.env == "webshop":
        sys.path.insert(0, str(PACKAGES / "webshop/webshop"))
        try:
            from web_agent_site.envs import WebAgentTextEnv
        finally:
            sys.path.pop(0)
        batch = WebshopBatch(WebAgentTextEnv, args)
        return ManagedBatch(WebshopEnvironmentManager(batch, batch.parse, config))
    if args.env == "alfworld":
        from agent_system.environments.env_package.alfworld import alfworld_projection

        project = partial(alfworld_projection, require_thinking=False)
        return ManagedBatch(AlfWorldEnvironmentManager(AlfworldBatch(args), project, config))
    raise ValueError(f"Unsupported environment: {args.env}")
