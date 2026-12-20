"""Paired greedy evaluation of a Qwen base model and one trained AgentOPSD adapter."""

import argparse
import hashlib
import json
import os
import random
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
import torch

from . import train_single_gpu as training
from .single_env import make_env


ALF_SPLITS = {"seen": "eval_in_distribution", "unseen": "eval_out_of_distribution"}


def search_cases(train_questions, test_rows):
    """Keep every test row and flag first occurrences absent from training."""
    def normalize(text):
        return " ".join(text.lower().split())

    seen = {normalize(text) for text in train_questions}
    cases = []
    for index, row in enumerate(test_rows):
        question = normalize(row["question"])
        cases.append(dict(id=index, group=row["data_source"], clean=question not in seen))
        seen.add(question)
    return cases


def webshop_cases(count, seed, draws):
    """Recover product-option positions before each seeded catalogue shuffle."""
    def order(value):
        ids = list(range(count))
        random.Random(value).shuffle(ids)
        return ids

    trained = set()
    for run_seed, batch_size, batches in draws:
        ids = order(run_seed)
        rng = random.Random(run_seed)
        for _ in range(batches):
            trained.update(ids[i] for i in rng.sample(range(500, count), batch_size))
    return [
        dict(id=i, group="test", clean=goal not in trained)
        for i, goal in enumerate(order(seed)[:500])
    ]


def webshop_draws(checkpoint):
    """Replay one draw per logged rollout, including any skipped optimizer steps."""
    draws = []
    while checkpoint:
        run = checkpoint.parent
        config = json.loads((run / "config.json").read_text())
        step = int(checkpoint.name.removeprefix("checkpoint-"))
        with (run / "metrics.jsonl").open() as log:
            batches = sum(json.loads(line)["step"] <= step for line in log if line.strip())
        draws.append((config["seed"], config["batch_size"], batches))
        parent = config.get("resume_from") or config.get("adapter")
        checkpoint = Path(parent) if parent else None
    return draws


def evaluation_split(args, split):
    if args.env == "search":
        import pyarrow.parquet as pq
        from .single_search import make_search

        train = pq.read_table(args.search_data / "train.parquet", columns=["env_kwargs.question"])
        test = pq.read_table(args.search_data / "test.parquet", columns=["env_kwargs"])["env_kwargs"]
        cases = search_cases(train.column(0).to_pylist(), test.to_pylist())
        random.Random(args.seed).shuffle(cases)
        env = make_search(args, questions=test)
    elif args.env == "webshop":
        env = make_env(args)
        goals = env.manager.envs.slots[0].server.goals
        cases = webshop_cases(len(goals), args.seed, webshop_draws(args.adapter))
    else:
        env = make_env(args, split=ALF_SPLITS[split])
        cases = []
        for i, path in enumerate(env.manager.envs.games):
            task = Path(path).parents[1].name.split("-")[0]
            game = "/".join(Path(path).parts[-3:])
            cases.append(dict(id=i, group=task, game=game, clean=True))
    return env, cases


def score_batch(args, env, model, tokenizer, indices):
    """Count only decisions made while the corresponding episode was active."""
    random.seed(args.seed + indices[0])
    np.random.seed(args.seed + indices[0])
    torch.manual_seed(args.seed + indices[0])
    turns, rewards = training.rollout(
        args, env, model, tokenizer, None, greedy=True, indices=indices
    )
    result = []
    for reward in rewards:
        score = reward / 10 if args.env == "alfworld" else reward
        if not 0 <= score <= 1:
            raise ValueError(f"Invalid native {args.env} score {score}")
        result.append(dict(score=score, steps=0, valid=0, admissible=0, searches=0))
    for turn in turns:
        row = result[turn.slot]
        row["steps"] += 1
        row["valid"] += int(turn.valid)
        row["admissible"] += int(turn.admissible)
        row["searches"] += int(turn.retrieved)
    return result


def pair_metrics(env, records):
    """Average scores per episode and action rates per active decision."""
    result = {"episodes": len(records)}
    for label in ("base", "final"):
        rows = [record[label] for record in records]
        decisions = sum(r["steps"] for r in rows)
        metrics = {
            "success_rate": fmean(r["score"] == 1 for r in rows),
            "mean_score": fmean(r["score"] for r in rows),
            "mean_steps": decisions / len(rows),
            "valid_action_rate": sum(r["valid"] for r in rows) / decisions,
        }
        if env == "alfworld":
            metrics["admissible_rate"] = sum(r["admissible"] for r in rows) / decisions
        elif env == "webshop":
            metrics["positive_purchase_rate"] = fmean(r["score"] > 0 for r in rows)
        else:
            metrics["exact_match"] = metrics["success_rate"]
            metrics["retrieval_rate"] = fmean(r["searches"] > 0 for r in rows)
            metrics["searches_with_docs"] = sum(r["searches"] for r in rows)
        result[label] = metrics

    # Paired differences preserve the association with task difficulty.
    delta = [r["final"]["score"] - r["base"]["score"] for r in records]
    paired = {
        "score_delta": fmean(delta),
        "success_delta": result["final"]["success_rate"] - result["base"]["success_rate"],
        "wins": sum(x > 0 for x in delta),
        "ties": sum(x == 0 for x in delta),
        "losses": sum(x < 0 for x in delta),
    }
    if len(delta) > 1:
        paired["score_delta_se"] = stdev(delta) / len(delta) ** 0.5
    result["paired"] = paired
    return result


def summarize(env, records):
    clean = [row for row in records if row["clean"]]
    groups = defaultdict(list)
    for row in records:
        groups[row["group"]].append(row)
    return {
        "all": pair_metrics(env, records),
        "clean": pair_metrics(env, clean) if clean else None,
        "groups": {name: pair_metrics(env, rows) for name, rows in sorted(groups.items())},
    }


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def log_metrics(writer, prefix, metrics, step):
    for label in ("base", "final", "paired"):
        for key, value in metrics[label].items():
            writer.add_scalar(f"{prefix}/{label}/{key}", value, step)


def evaluate(args, split, env, cases, model, tokenizer, writer):
    directory = args.output_dir / split
    batches = directory / "batches"
    batches.mkdir(parents=True, exist_ok=True)
    if args.limit:
        cases = cases[:args.limit]
    print(f"{split} cases={len(cases)} clean={sum(c['clean'] for c in cases)}", flush=True)
    records = []
    for start in range(0, len(cases), args.batch_size):
        batch = cases[start:start + args.batch_size]
        indices = [case["id"] for case in batch]
        path = batches / f"{start:06d}.json"
        if path.exists():
            paired = json.loads(path.read_text())
            if [{k: row[k] for k in case} for case, row in zip(batch, paired, strict=True)] != batch:
                raise ValueError(f"Different task order in {path}")
            records.extend(paired)
            continue

        print(f"{split} paired batch {start + 1}..{start + len(batch)}", flush=True)
        final = score_batch(args, env, model, tokenizer, indices)
        with model.disable_adapter():
            base = score_batch(args, env, model, tokenizer, indices)
        paired = [
            dict(case, base=before, final=after)
            for case, before, after in zip(batch, base, final, strict=True)
        ]
        write_json(path, paired)
        records.extend(paired)
        snapshot = pair_metrics(args.env, records)
        log_metrics(writer, split, snapshot, len(records))
        writer.flush()
        print(f"{split} {len(records)}/{len(cases)} {json.dumps(snapshot)}", flush=True)

    report = summarize(args.env, records)
    if report["clean"] and report["clean"]["episodes"] < len(records):
        log_metrics(writer, f"{split}/clean", report["clean"], len(records))
    if len(report["groups"]) > 1:
        for group, metrics in report["groups"].items():
            log_metrics(writer, f"{split}/groups/{group}", metrics, len(records))
    writer.flush()
    write_json(directory / "summary.json", report)
    print(f"COMPLETE {split} {json.dumps(report['all'])}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", required=True, choices=["alfworld", "webshop", "search"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tensorboard-dir", type=Path, required=True)
    parser.add_argument("--search-data", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Smoke test only, per split")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch size and limit must be positive")
    if args.env == "search" and not args.search_data:
        parser.error("Search requires --search-data")
    args.adapter = args.checkpoint.resolve(strict=True)
    config = json.loads((args.adapter.parent / "config.json").read_text())
    if config["env"] != args.env or not (args.adapter / "adapter_model.safetensors").is_file():
        parser.error("Checkpoint and task must match")
    args.model = Path(os.environ.get("MODEL_PATH", config["model"]))
    for key in ("max_steps", "max_prompt_length", "max_new_tokens", "history_length", "temperature"):
        setattr(args, key, config[key])
    args.group_size = 1
    args.rollout_batch_size = args.batch_size
    args.resume_from = args.wait_for_gpu_file = None
    args.preflight = False
    return args


def main():
    from torch.utils.tensorboard import SummaryWriter

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = json.loads(json.dumps(vars(args), default=str))
    adapter_file = args.adapter / "adapter_model.safetensors"
    settings["adapter_sha256"] = hashlib.sha256(adapter_file.read_bytes()).hexdigest()
    settings["decoding"] = "greedy"
    manifest = args.output_dir / "evaluation.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError("Evaluation configuration changed. Select a new output directory.")
    write_json(manifest, settings)
    print(json.dumps(settings), flush=True)
    splits = ALF_SPLITS if args.env == "alfworld" else ["test"]
    model = None
    for split in splits:
        env, cases = evaluation_split(args, split)
        with closing(env):
            if model is None:
                model, tokenizer = training.load_policy(args, training=False)
            with SummaryWriter(str(args.tensorboard_dir / split)) as writer:
                evaluate(args, split, env, cases, model, tokenizer, writer)


if __name__ == "__main__":
    main()
