"""Evaluate ConstellID under coordinate noise, missed spots, false spots, and point-count shifts."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from constellid.data.datasets import HDF5PointDataset
from constellid.data.preprocessing import normalize_unit_radius, sample_fixed_points
from constellid.training.checkpoint import load_backbone_checkpoint
from experiments.evaluation.metrics import (
    pair_scores,
    rank1_accuracy,
    stratified_folds,
    verification_summary,
)


@dataclass(frozen=True)
class Perturbation:
    kind: str
    level: float
    point_count: int


class PerturbedPointDataset(Dataset):
    def __init__(
        self,
        base: HDF5PointDataset,
        perturbation: Perturbation,
        *,
        seed: int,
    ) -> None:
        self.base = base
        self.perturbation = perturbation
        self.seed = seed

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        points, label = self.base[index]
        values = points.numpy()
        rng = np.random.default_rng(self.seed + index)
        kind = self.perturbation.kind
        level = self.perturbation.level

        if kind == "dropout" and level > 0:
            keep_count = max(12, int(round(len(values) * (1.0 - level))))
            keep_count = min(keep_count, len(values))
            values = values[rng.choice(len(values), keep_count, replace=False)]
        elif kind == "false_points" and level > 0:
            false_count = max(1, int(round(len(values) * level)))
            lower, upper = values.min(axis=0), values.max(axis=0)
            false_points = rng.uniform(lower, upper, size=(false_count, 2))
            values = np.concatenate((values, false_points), axis=0)

        values = sample_fixed_points(
            values,
            self.perturbation.point_count,
            rng=rng,
        )
        values = normalize_unit_radius(values).astype(np.float32)
        if kind == "coordinate_noise" and level > 0:
            values = values + rng.normal(0.0, level, size=values.shape).astype(np.float32)
            values = normalize_unit_radius(values).astype(np.float32)
        return torch.from_numpy(values), label


def extract_embeddings(
    model: torch.nn.Module,
    dataset: Dataset,
    *,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> np.ndarray:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    batches = []
    with torch.inference_mode():
        for points, _labels in loader:
            embeddings, _norms = model(points.to(device, non_blocking=True))
            batches.append(embeddings.cpu().numpy())
    return np.concatenate(batches)


def build_conditions(point_count: int) -> list[Perturbation]:
    conditions = [Perturbation("baseline", 0.0, point_count)]
    conditions.extend(
        Perturbation("coordinate_noise", level, point_count)
        for level in (0.005, 0.01, 0.02, 0.05, 0.10)
    )
    conditions.extend(
        Perturbation("dropout", level, point_count)
        for level in (0.05, 0.10, 0.20, 0.30)
    )
    conditions.extend(
        Perturbation("false_points", level, point_count)
        for level in (0.05, 0.10, 0.20, 0.30)
    )
    conditions.extend(
        Perturbation("point_count", float(count), count)
        for count in (60, 90, 120, 150, 180)
    )
    return conditions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/paper/robustness/raw_metrics.json"),
    )
    parser.add_argument("--point-count", type=int, default=120)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    base = HDF5PointDataset(
        args.data,
        fixed_points=None,
        normalization="none",
    )
    labels = np.asarray(base.labels)
    folds = stratified_folds(labels, seed=42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_backbone_checkpoint(args.checkpoint).to(device).eval()

    rows = []
    for condition in build_conditions(args.point_count):
        for seed in args.seeds:
            dataset = PerturbedPointDataset(base, condition, seed=seed)
            embeddings = extract_embeddings(
                model,
                dataset,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device=device,
            )
            rank1, _folds = rank1_accuracy(embeddings, labels, folds)
            genuine, impostor = pair_scores(embeddings, labels, seed=seed)
            verification = verification_summary(genuine, impostor)
            row = {
                "kind": condition.kind,
                "level": condition.level,
                "point_count": condition.point_count,
                "seed": seed,
                "rank1": rank1,
                "roc_auc": verification["roc_auc"],
                "eer": verification["eer"],
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    payload = {
        "checkpoint": str(args.checkpoint),
        "data": str(args.data),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
