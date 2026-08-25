"""Extract embeddings from the manuscript's longitudinal point-file cohort."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from constellid.data.io import load_point_file
from constellid.data.preprocessing import normalize_unit_radius, sample_fixed_points
from constellid.training.checkpoint import load_backbone_checkpoint

LONGITUDINAL_NAME = re.compile(
    r"^(?P<identity>\d+)_(?P<stage>\d+)_(?P<replicate>\d+)_points\.txt$"
)


class LongitudinalPointDataset(Dataset):
    """Read ``identity_stage_replicate_points.txt`` files deterministically."""

    def __init__(self, root: Path, *, fixed_points: int = 120, seed: int = 42):
        self.root = root
        self.fixed_points = fixed_points
        self.seed = seed
        self.records: list[tuple[Path, str, int, int]] = []
        for path in sorted(root.rglob("*_points.txt")):
            match = LONGITUDINAL_NAME.fullmatch(path.name)
            if match:
                self.records.append(
                    (
                        path,
                        match.group("identity"),
                        int(match.group("stage")),
                        int(match.group("replicate")),
                    )
                )
        if not self.records:
            raise ValueError(f"no longitudinal point files found under {root}")

        identities = sorted({record[1] for record in self.records}, key=int)
        self.identity_to_label = {
            identity: label for label, identity in enumerate(identities)
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, identity, _stage, _replicate = self.records[index]
        points = load_point_file(path)
        points = sample_fixed_points(
            points,
            self.fixed_points,
            rng=np.random.default_rng(self.seed + index),
        )
        # This dataset stores detector coordinates at integer precision.
        points = points.astype(np.int16).astype(np.float32)
        points = normalize_unit_radius(points)
        return (
            torch.as_tensor(points, dtype=torch.float32),
            torch.tensor(self.identity_to_label[identity], dtype=torch.int64),
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixed-points", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = LongitudinalPointDataset(
        args.data,
        fixed_points=args.fixed_points,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_backbone_checkpoint(args.checkpoint).to(device).eval()
    batches = []
    with torch.inference_mode():
        for points, _labels in loader:
            embeddings, _ = model(points.to(device, non_blocking=True))
            batches.append(embeddings.cpu().numpy())

    records = dataset.records
    arrays = {
        "embeddings": np.concatenate(batches),
        "labels": np.asarray(
            [dataset.identity_to_label[record[1]] for record in records],
            dtype=np.int64,
        ),
        "class_names": np.asarray([record[1] for record in records]),
        "sample_names": np.asarray([record[0].name for record in records]),
        "stages": np.asarray([record[2] for record in records], dtype=np.int64),
        "sessions": np.asarray([record[3] for record in records], dtype=np.int64),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    print(
        f"saved {len(dataset)} embeddings for "
        f"{len(dataset.identity_to_label)} identities to {args.output}"
    )


if __name__ == "__main__":
    main()
