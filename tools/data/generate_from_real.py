"""Convert detected point files into the standardized HDF5 paper dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from constellid.data.io import load_point_file
from constellid.data.preprocessing import normalize_unit_radius, sample_fixed_points


def load_classes(
    root: Path,
    *,
    fixed_points: int,
    minimum_samples: int,
    seed: int,
) -> dict[str, list[np.ndarray]]:
    if not root.is_dir():
        raise FileNotFoundError(root)
    rng = np.random.default_rng(seed)
    classes: dict[str, list[np.ndarray]] = {}
    minimum_points = fixed_points - 10
    for class_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        samples = []
        for point_file in sorted(class_dir.glob("*.txt")):
            points = load_point_file(point_file)
            if len(points) < minimum_points:
                continue
            sampled = sample_fixed_points(points, fixed_points, rng=rng)
            samples.append(normalize_unit_radius(sampled).astype(np.float32))
        if len(samples) >= minimum_samples:
            classes[class_dir.name] = samples
    if not classes:
        raise ValueError("no valid identity classes were found")
    return classes


def write_split(
    classes: dict[str, list[np.ndarray]],
    train_output: Path,
    test_output: Path,
    *,
    test_ratio: float,
    seed: int,
) -> None:
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1")
    train_output.parent.mkdir(parents=True, exist_ok=True)
    test_output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with h5py.File(train_output, "w") as train_file, h5py.File(test_output, "w") as test_file:
        for class_name, samples in classes.items():
            order = rng.permutation(len(samples))
            test_count = max(1, int(round(len(samples) * test_ratio)))
            test_indices = set(order[:test_count].tolist())
            train_group = train_file.create_group(class_name)
            test_group = test_file.create_group(class_name)
            for index, sample in enumerate(samples):
                target = test_group if index in test_indices else train_group
                target.create_dataset(
                    f"sample_{index:03d}",
                    data=sample,
                    compression="gzip",
                    shuffle=True,
                )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--train-output", type=Path, required=True)
    parser.add_argument("--test-output", type=Path, required=True)
    parser.add_argument("--fixed-points", type=int, default=150)
    parser.add_argument("--minimum-samples", type=int, default=5)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    classes = load_classes(
        args.source,
        fixed_points=args.fixed_points,
        minimum_samples=args.minimum_samples,
        seed=args.seed,
    )
    write_split(
        classes,
        args.train_output,
        args.test_output,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    print(f"wrote {len(classes)} identity classes")


if __name__ == "__main__":
    main()
