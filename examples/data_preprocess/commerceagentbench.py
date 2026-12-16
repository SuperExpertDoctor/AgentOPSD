"""Check the selected official offline graders and optionally prepare Ray text slots."""

import argparse
import json
from pathlib import Path

from agent_system.environments.env_package.commerceagentbench import load_tasks


def write_slots(directory, train_size, val_size):
    import pyarrow as pa
    import pyarrow.parquet as parquet

    if min(train_size, val_size) <= 0:
        raise ValueError("Both dataset sizes must be positive")
    directory.mkdir(parents=True, exist_ok=True)
    # The manager samples tasks at reset. No private data enters the training set.
    for split, size in (("train", train_size), ("test", val_size)):
        rows = [{
            "data_source": "text",
            "prompt": [{"role": "user", "content": ""}],
            "ability": "agent",
            "extra_info": {"split": split, "index": index},
            "env_kwargs": {"slot": index},
        } for index in range(size)]
        parquet.write_table(pa.Table.from_pylist(rows), directory / f"{split}.parquet")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Upstream checkout, defaults to COMMERCEAGENTBENCH_ROOT")
    parser.add_argument("--task-ids", help="Comma-separated offline task IDs")
    parser.add_argument("--local-dir", type=Path, help="Write Ray train.parquet and test.parquet here")
    parser.add_argument("--train-size", type=int, default=16)
    parser.add_argument("--val-size", type=int, default=4)
    args = parser.parse_args()
    for task in load_tasks(args.root, args.task_ids):
        result = task.grade({})
        if result["won"] or result["checks_total"] <= 0:
            raise RuntimeError(f"Unexpected empty submission result for {task.task_id}")
        print(json.dumps({"task_id": task.task_id, "inputs": len(task.inputs), **result}))
    if args.local_dir:
        write_slots(args.local_dir.expanduser(), args.train_size, args.val_size)


if __name__ == "__main__":
    main()
