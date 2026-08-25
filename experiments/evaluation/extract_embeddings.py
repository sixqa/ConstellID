"""Extract ConstellID embeddings from an HDF5 point-set dataset."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from constellid.data.datasets import HDF5PointDataset
from constellid.training.checkpoint import load_backbone_checkpoint


def read_metadata(
    path: Path,
    samples: list[tuple[str, str]],
    *,
    drop_missing: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Join optional ``class,sample,stage,family,fold`` metadata."""

    if not path:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = {(row["class"], row["sample"]): row for row in csv.DictReader(handle)}
    keep = np.asarray([sample in rows for sample in samples], dtype=bool)
    missing = [sample for sample, present in zip(samples, keep) if not present]
    if missing and not drop_missing:
        raise ValueError(f"metadata is missing {len(missing)} dataset samples")
    selected = [sample for sample, present in zip(samples, keep) if present]
    result = {}
    for field in ("stage", "family", "fold", "site", "session"):
        values = [rows[sample].get(field, "") for sample in selected]
        if any(value != "" for value in values):
            key = {
                "stage": "stages",
                "family": "families",
                "fold": "folds",
                "site": "sites",
                "session": "sessions",
            }[field]
            dtype = np.int64 if field == "fold" else str
            result[key] = np.asarray(values, dtype=dtype)
    return keep, result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument(
        "--drop-missing-metadata",
        action="store_true",
        help="keep only dataset samples represented in the metadata CSV",
    )
    parser.add_argument("--fixed-points", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = HDF5PointDataset(
        args.data,
        fixed_points=args.fixed_points,
        normalization="unit_radius",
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
    arrays = {
        "embeddings": np.concatenate(batches),
        "labels": np.asarray(dataset.labels, dtype=np.int64),
        "class_names": np.asarray([class_name for class_name, _sample in dataset.samples]),
        "sample_names": np.asarray([sample for _class, sample in dataset.samples]),
    }
    if args.metadata:
        keep, metadata = read_metadata(
            args.metadata,
            dataset.samples,
            drop_missing=args.drop_missing_metadata,
        )
        if args.drop_missing_metadata:
            arrays = {key: values[keep] for key, values in arrays.items()}
        arrays.update(metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    print(f"saved {len(arrays['embeddings'])} embeddings to {args.output}")


if __name__ == "__main__":
    main()
