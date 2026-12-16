"""Prepare Ray rollout slots for the E-CommerceBench store simulator."""

import argparse
from pathlib import Path

from examples.data_preprocess.commerceagentbench import write_slots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path, required=True, help="Destination for train.parquet and test.parquet")
    parser.add_argument("--train-size", type=int, default=16)
    parser.add_argument("--val-size", type=int, default=4)
    args = parser.parse_args()
    write_slots(args.local_dir.expanduser(), args.train_size, args.val_size)


if __name__ == "__main__":
    main()
