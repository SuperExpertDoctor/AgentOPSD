"""Grouped CommerceAgentBench text episodes, compatible with both AgentOPSD trainers."""

import os
import random
from collections import deque

import numpy as np

from agent_system.environments.base import EnvironmentManagerBase
from agent_system.environments.prompts.commerceagentbench import COMMERCEAGENTBENCH_TEMPLATE

from .official import TASKS, Task, load_tasks
from .tools import invoke, listing


class CommerceAgentBenchEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, tasks, batch_size, group_size, history_length, max_steps, seed, reward_mode):
        if (batch_size is not None and batch_size < 1) or min(group_size, max_steps) < 1 or history_length < 0:
            raise ValueError("Expected positive batch_size, group_size, max_steps and non-negative history_length")
        if reward_mode not in ("binary", "capacity"):
            raise ValueError("CommerceAgentBench reward_mode must be binary or capacity")
        self.pool = tasks
        self.rng = random.Random(seed)
        self.batch_size = batch_size
        self.group_size = group_size
        self.num_envs = (batch_size or 0) * group_size
        self.history_length = history_length
        self.max_steps = max_steps
        self.reward_mode = reward_mode
        self.close()

    def reset(self, kwargs=None):
        # Ray repeats env_kwargs per rollout. Its validation loader keeps the
        # final partial batch, and a null val_batch_size means the whole set.
        if isinstance(kwargs, (list, tuple, np.ndarray)):
            self.num_envs = len(kwargs)
            if not self.num_envs or self.num_envs % self.group_size:
                raise ValueError("CommerceAgentBench slots must contain complete, nonempty rollout groups")
        elif self.batch_size is None:
            raise ValueError("Set data.val_batch_size=4 or regenerate slots with examples.data_preprocess.commerceagentbench")
        else:
            self.num_envs = self.batch_size * self.group_size
        self.tasks = []
        for _ in range(self.num_envs // self.group_size):
            self.tasks.extend([self.rng.choice(self.pool)] * self.group_size)
        self.outputs = [{} for _ in self.tasks]
        self.memory = [deque(maxlen=self.history_length) for _ in self.tasks]
        self.steps = [0] * self.num_envs
        self.results = [None] * self.num_envs
        self.current = [listing(task, {}) for task in self.tasks]
        return self._observations(), [self._info(i) for i in range(self.num_envs)]

    def _info(self, i):
        task_id = self.tasks[i].task_id
        return {"task_id": task_id, "extra.gamefile": task_id, "won": False, **(self.results[i] or {})}

    def _observations(self):
        prompts = []
        for i, task in enumerate(self.tasks):
            prompts.append(COMMERCEAGENTBENCH_TEMPLATE.format(
                task_id=task.task_id, instruction=task.instruction, history="\n".join(self.memory[i]),
                step=min(self.steps[i] + 1, self.max_steps), max_steps=self.max_steps, observation=self.current[i],
            ))
        return {"text": prompts, "anchor": self.current.copy(), "image": None}

    def step(self, text_actions):
        if not self.tasks:
            raise RuntimeError("Reset CommerceAgentBench before stepping.")
        if len(text_actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions; received {len(text_actions)}")
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        infos = []
        for i, (text, task) in enumerate(zip(text_actions, self.tasks)):
            valid = False
            if self.results[i] is None:
                obs, action, valid, submit = invoke(task, self.outputs[i], text)
                self.steps[i] += 1
                step = self.steps[i]
                self.memory[i].append(f"[Observation {step}: '{self.current[i]}', Action {step}: '{action}']")
                self.current[i] = obs
                if submit or step >= self.max_steps:
                    result = self.results[i] = task.grade(self.outputs[i])
                    rewards[i] = result["won"] if self.reward_mode == "binary" else result["capacity_score"]
            infos.append({**self._info(i), "is_action_valid": np.asarray(valid)})
        dones = np.asarray([result is not None for result in self.results])
        return self._observations(), rewards, dones, infos

    def close(self):
        self.tasks = []
        self.outputs = []
        self.memory = []
        self.current = []
        self.results = []


def make_manager(*, batch_size=1, group_size=1, history_length=2, max_steps=24, seed=0,
                 root=None, task_ids=None, reward_mode=None):
    return CommerceAgentBenchEnvironmentManager(
        load_tasks(root, task_ids), batch_size, group_size, history_length, max_steps, seed,
        reward_mode or os.getenv("COMMERCEAGENTBENCH_REWARD", "binary"),
    )
