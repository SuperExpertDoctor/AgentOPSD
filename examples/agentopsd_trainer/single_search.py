"""Feed grouped Search-R1 questions to the single-GPU training loop."""

import json
import os
import random
import re
from pathlib import Path

import pyarrow.parquet as pq
from omegaconf import OmegaConf

from agent_system.environments.env_manager import SearchEnvironmentManager
from agent_system.environments.env_package.search import build_search_envs, search_projection


def _project_lines(actions):
    """Map Qwen's single-line actions to the native Search-R1 protocol."""
    commands = []
    for action in actions:
        text = action.strip()
        match = re.fullmatch(r"(search|answer):[ \t]*(.+)", text, re.IGNORECASE)
        if match:
            tag = match[1].lower()
            text = f"<{tag}>{match[2]}</{tag}>"
        commands.append(text)
    projected, valid = search_projection(commands)
    for i, command in enumerate(projected):
        # The native parser retains a fragment even for a mixed action.
        if not valid[i] or command in ("<search></search>", "<answer></answer>"):
            projected[i] = ""
            valid[i] = 0
    return projected, valid


def _document_text(anchor):
    """Decode the SkyRL tool response once, keeping the original anchor intact."""
    try:
        data = json.loads(anchor.removeprefix("<information>").removesuffix("</information>"))
    except json.JSONDecodeError:
        return ""
    result = data.get("result", "")
    return result if result.startswith("Doc 1: ") else ""


class _SingleSearch(SearchEnvironmentManager):
    def __init__(self, args, questions, config, *, is_train):
        envs = build_search_envs(
            seed=args.seed, env_num=args.batch_size, group_n=args.group_size, is_train=is_train, env_config=config.env
        )
        super().__init__(envs, _project_lines, config)
        self._questions = questions
        self._indices = []
        self._rng = random.Random(args.seed)
        self._batch_size = args.batch_size
        self._group_size = args.group_size
        self._require_docs = args.preflight or not is_train

    def _train_indices(self):
        for _ in range(self._batch_size):
            if not self._indices:
                self._indices = list(range(len(self._questions)))
                self._rng.shuffle(self._indices)
            yield self._indices.pop()

    def reset(self, kwargs=None):
        indices = self._train_indices() if self.envs.is_train else kwargs["indices"]
        rows = []
        for index in indices:
            row = self._questions[index].as_py()
            if not isinstance(row, dict) or not isinstance(row.get("question"), str) or not row["question"].strip():
                raise ValueError(f"Invalid env_kwargs.question at Search row {index}")
            # The preprocessing script also accepts a list of golden answers.
            truth = row.get("ground_truth")
            target = truth.get("target") if isinstance(truth, dict) else truth
            if not target or not isinstance(target, (str, list)):
                raise ValueError(f"Invalid env_kwargs.ground_truth at Search row {index}")
            row["ground_truth"] = {"target": target}
            rows.extend(row.copy() for _ in range(self._group_size))
        self._requests = 0
        self._doc_count = 0
        self._retrieved = set()
        self._correct = set()
        return super().reset(kwargs=rows)

    def build_text_obs(self, text_obs, init=False):
        prompts = []
        # A zero history budget still includes the current tool observation.
        window = max(1, self.config.env.history_length)
        for i, question in enumerate(self.tasks):
            history = self.memory[i]
            if not init and text_obs[i]:
                history[-1]["information"] = _document_text(text_obs[i])

            # Keep the question and current action instructions after the evidence.
            evidence = ""
            for record in history[-window:]:
                if record["information"]:
                    query = record["search"].removeprefix("<search>").removesuffix("</search>")
                    evidence += f"Search: {query}\nEvidence:\n{record['information']}\n\n"

            # SkyRL terminates before executing a tool on the final turn.
            can_search = len(history) + 1 < self.config.env.max_steps
            if can_search and not evidence:
                instruction = (
                    "Check Wikipedia before answering. Write a short search query using the names "
                    "and key facts in the question. Start your line with Search: followed by the keywords."
                )
            else:
                instruction = (
                    "Answer the question using the Wikipedia passages. Write Answer: followed by the "
                    "exact short answer from the text. For a yes/no question write Answer: yes or Answer: no."
                )
                if can_search:
                    instruction += " If you need more evidence, write Search: followed by a new query instead."
            prompts.append(
                f"{evidence}Question: {question}\n{instruction}\nReply in one line. No explanation or markup."
            )
        return prompts

    def step(self, text_actions):
        observations, rewards, dones, infos = super().step(text_actions)
        for i, info in enumerate(infos):
            if info["postprocessed_action"].startswith("<search>"):
                if not info["tool_calling"]:
                    info["is_action_valid"] = False
                    continue
                self._requests += 1
                if self.memory[i][-1]["information"]:
                    self._doc_count += 1
                    self._retrieved.add(i)
                    info["retrieved"] = True
                elif self._require_docs:
                    raise RuntimeError("Search returned no documents; check SEARCH_URL and the retriever")
            elif info["won"] and i in self._retrieved:
                self._correct.add(i)
        return observations, rewards, dones, infos

    def search_metrics(self):
        """Count tool calls per rollout and successful episodes over all slots."""
        return {
            "search_requests": self._requests,
            "searches_with_docs": self._doc_count,
            "retrieval_episode_rate": len(self._retrieved) / len(self.tasks),
            "retrieved_correct_rate": len(self._correct) / len(self.tasks),
        }


def make_search(args, *, questions=None):
    is_train = questions is None
    if is_train:
        path = os.environ.get("SEARCH_TRAIN_DATA")
        if not path:
            raise ValueError("Set SEARCH_TRAIN_DATA to a processed Search-R1 training parquet containing env_kwargs")
        questions = pq.read_table(Path(path).expanduser(), columns=["env_kwargs"])["env_kwargs"]
    if args.preflight and args.max_steps < 2:
        raise ValueError("Search preflight needs --max-steps >= 2 because the final turn does not call the retriever")
    if not len(questions):
        raise ValueError("Search dataset contains no questions")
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
    return _SingleSearch(args, questions, config, is_train=is_train)
