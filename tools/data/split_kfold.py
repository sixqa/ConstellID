"""Create reproducible K-fold image-dataset directory splits."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from sklearn.model_selection import KFold


def _copy_images(class_dirs: list[Path], destination: Path) -> int:
    count = 0
    for class_dir in class_dirs:
        target = destination / class_dir.name
        target.mkdir(parents=True, exist_ok=True)
        for image in class_dir.glob("*.jpg"):
            shutil.copy2(image, target / image.name)
            count += 1
    return count


def create_kfolds(root: Path, output: Path, *, folds: int, seed: int) -> None:
    source_dirs = [root / "train", root / "test"]
    if not all(path.is_dir() for path in source_dirs):
        raise FileNotFoundError("root must contain train/ and test/ directories")
    classes = sorted(
        class_dir for source in source_dirs for class_dir in source.iterdir() if class_dir.is_dir()
    )
    output.mkdir(parents=True, exist_ok=True)
    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (train_indices, test_indices) in enumerate(splitter.split(classes), start=1):
        train_dirs = [classes[index] for index in train_indices]
        test_dirs = [classes[index] for index in test_indices]
        train_count = _copy_images(train_dirs, output / f"train{fold}")
        test_count = _copy_images(test_dirs, output / f"test{fold}")
        print(f"fold {fold}: train={train_count}, test={test_count}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    create_kfolds(args.root, args.output, folds=args.folds, seed=args.seed)


if __name__ == "__main__":
    main()
