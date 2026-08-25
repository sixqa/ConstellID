"""Generate the simulated point constellations described in the manuscript."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from constellid.data.preprocessing import normalize_unit_radius, sample_fixed_points


def baseline_constellation(
    point_count: int,
    *,
    margin: float,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a jittered regular grid in ``[margin, 1-margin]^2``."""

    grid_size = int(np.floor(np.sqrt(point_count)))
    if grid_size < 2:
        raise ValueError("point_count must produce at least a 2x2 grid")
    axis = np.linspace(margin, 1.0 - margin, grid_size)
    x, y = np.meshgrid(axis, axis)
    points = np.column_stack((x.ravel(), y.ravel()))
    jitter = sigma * (1.0 - 2.0 * margin)
    return points + rng.uniform(-jitter, jitter, size=points.shape)


def transform_constellation(
    points: np.ndarray,
    *,
    margin: float,
    dropout_ratio: float,
    noise_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply rotation, translation, dropout, noise, and micro-perturbation."""

    center = points.mean(axis=0)
    angle = np.deg2rad(rng.uniform(-10.0, 10.0))
    rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    transformed = (points - center) @ rotation.T + center
    transformed += rng.uniform(-0.15, 0.15, size=2)

    missing = int(len(transformed) * rng.uniform(0.0, dropout_ratio))
    if missing:
        keep = rng.choice(len(transformed), len(transformed) - missing, replace=False)
        transformed = transformed[keep]

    noise_count = int(len(points) * rng.uniform(0.0, noise_ratio))
    if noise_count:
        noise = rng.uniform(margin, 1.0 - margin, size=(noise_count, 2))
        transformed = np.concatenate((transformed, noise), axis=0)
    transformed += rng.uniform(-0.01, 0.01, size=transformed.shape)
    return transformed


def standardized_sample(
    points: np.ndarray,
    fixed_points: int,
    rng: np.random.Generator,
) -> np.ndarray:
    sampled = sample_fixed_points(points, fixed_points, rng=rng)
    return normalize_unit_radius(sampled).astype(np.float32)


def write_dataset(
    train_output: Path,
    test_output: Path,
    *,
    identities: int,
    replicates_min: int,
    replicates_max: int,
    test_ratio: float,
    base_points: int,
    fixed_points: int,
    margin: float,
    sigma: float,
    dropout_ratio: float,
    noise_ratio: float,
    seed: int,
) -> None:
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1")
    if replicates_min < 2 or replicates_max < replicates_min:
        raise ValueError("invalid replicate range")
    train_output.parent.mkdir(parents=True, exist_ok=True)
    test_output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with h5py.File(train_output, "w") as train_file, h5py.File(test_output, "w") as test_file:
        for identity in range(identities):
            class_name = f"synthetic_{identity:06d}"
            train_group = train_file.create_group(class_name)
            test_group = test_file.create_group(class_name)
            baseline = baseline_constellation(
                base_points,
                margin=margin,
                sigma=sigma,
                rng=rng,
            )
            replicate_count = int(rng.integers(replicates_min, replicates_max + 1))
            test_count = max(1, int(round(replicate_count * test_ratio)))
            for replicate in range(replicate_count):
                transformed = transform_constellation(
                    baseline,
                    margin=margin,
                    dropout_ratio=dropout_ratio,
                    noise_ratio=noise_ratio,
                    rng=rng,
                )
                sample = standardized_sample(transformed, fixed_points, rng)
                target = test_group if replicate < test_count else train_group
                target.create_dataset(
                    f"sample_{replicate:03d}",
                    data=sample,
                    compression="gzip",
                    shuffle=True,
                )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-output", type=Path, required=True)
    parser.add_argument("--test-output", type=Path, required=True)
    parser.add_argument("--identities", type=int, default=100_000)
    parser.add_argument("--replicates-min", type=int, default=10)
    parser.add_argument("--replicates-max", type=int, default=15)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--base-points", type=int, default=200)
    parser.add_argument("--fixed-points", type=int, default=150)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.068,
        help="0.068 for the main simulation; use 0.08 for operator ablation",
    )
    parser.add_argument("--dropout-ratio", type=float, default=0.07)
    parser.add_argument("--noise-ratio", type=float, default=0.07)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    write_dataset(**vars(args))


if __name__ == "__main__":
    main()
