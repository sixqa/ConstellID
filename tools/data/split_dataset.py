"""Split class directories into train and test partitions."""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


def split_dataset(root: Path, *, train_ratio: float, seed: int) -> None:
    if not root.is_dir():
        raise NotADirectoryError(root)
    train_dir = root / "train"
    test_dir = root / "test"
    train_dir.mkdir(exist_ok=True)
    test_dir.mkdir(exist_ok=True)

    class_dirs = sorted(
        path for path in root.iterdir() if path.is_dir() and path.name not in {"train", "test"}
    )
    random.Random(seed).shuffle(class_dirs)
    split_index = int(len(class_dirs) * train_ratio)
    for destination, paths in (
        (train_dir, class_dirs[:split_index]),
        (test_dir, class_dirs[split_index:]),
    ):
        for source in paths:
            target = destination / source.name
            if target.exists():
                raise FileExistsError(target)
            shutil.move(str(source), str(target))

    print(f"classes: {len(class_dirs)}")
    print(f"train: {split_index}")
    print(f"test: {len(class_dirs) - split_index}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.train_ratio < 1:
        parser.error("--train-ratio must be between 0 and 1")
    split_dataset(args.root, train_ratio=args.train_ratio, seed=args.seed)


if __name__ == "__main__":
    main()
