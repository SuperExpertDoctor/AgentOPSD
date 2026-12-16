"""Feed grouped Search-R1 questions to the single-GPU training loop."""

import json
import os
import random
from pathlib import Path

import pyarrow.parquet as pq
from omegaconf import OmegaConf

from agent_system.environments.env_manager import SearchEnvironmentManager
from agent_system.environments.env_package.search import build_search_envs, search_projection


class _SingleSearch(SearchEnvironmentManager):
    def __init__(self, args, questions, config):
        envs = build_search_envs(
            seed=args.seed, env_num=args.batch_size, group_n=args.group_size, is_train=True, env_config=config.env
        )
        super().__init__(envs, search_projection, config)
        self._questions = questions
        self._indices = []
        self._rng = random.Random(args.seed)
        self._batch_size = args.batch_size
        self._group_size = args.group_size
        self._preflight = args.preflight

    def reset(self, kwargs=None):
        rows = []
        for _ in range(self._batch_size):
            if not self._indices:
                self._indices = list(range(len(self._questions)))
                self._rng.shuffle(self._indices)
            index = self._indices.pop()
            row = self._questions[index].as_py()
            if not isinstance(row, dict) or not isinstance(row.get("question"), str) or not row["question"].strip():
                raise ValueError(f"Invalid env_kwargs.question at SEARCH_TRAIN_DATA row {index}")
            # The preprocessing script also accepts a list of golden answers.
            truth = row.get("ground_truth")
            target = truth.get("target") if isinstance(truth, dict) else truth
            if not target or not isinstance(target, (str, list)):
                raise ValueError(f"Invalid env_kwargs.ground_truth at SEARCH_TRAIN_DATA row {index}")
            row["ground_truth"] = {"target": target}
            rows.extend(row.copy() for _ in range(self._group_size))
        return super().reset(kwargs=rows)

    def step(self, text_actions):
        observations, rewards, dones, infos = super().step(text_actions)
        if self._preflight:
            # SkyRL returns HTTP failures as observations, even for a valid action.
            for anchor, info in zip(observations["anchor"], infos):
                if not info["postprocessed_action"].startswith("<search>"):
                    continue
                try:
                    result = json.loads(anchor.removeprefix("<information>").removesuffix("</information>"))
                except json.JSONDecodeError:
                    result = {}
                if not result.get("result", "").startswith("Doc 1: "):
                    raise RuntimeError("Search preflight returned no documents; check SEARCH_URL and the retriever")
        return observations, rewards, dones, infos


def make_search(args):
    path = os.environ.get("SEARCH_TRAIN_DATA")
    if not path:
        raise ValueError("Set SEARCH_TRAIN_DATA to a processed Search-R1 training parquet containing env_kwargs")
    if args.preflight and args.max_steps < 2:
        raise ValueError("Search preflight needs --max-steps >= 2 because the final turn does not call the retriever")
    questions = pq.read_table(Path(path).expanduser(), columns=["env_kwargs"])["env_kwargs"]
    if not len(questions):
        raise ValueError("SEARCH_TRAIN_DATA contains no questions")
    config = OmegaConf.create({
        "env": {
            "max_steps": args.max_steps,
            "history_length": args.history_length,
            "search": {
                "search_url": os.environ.get("SEARCH_URL") or "http://127.0.0.1:8000/retrieve",
                "topk": 3,
                "timeout": 60,
                "log_requests": False,
            },
        }
    })
    return _SingleSearch(args, questions, config)
