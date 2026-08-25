"""Run the complete multi-seed operator and component-ablation matrix."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_VARIANTS = (
    "edgegatv2",
    "no_relative_key",
    "uniform_attention",
    "neighbor_value",
    "static_second_graph",
    "mean_pool",
    "edgeconv",
    "gatv2",
    "dgcnn",
    "pointnet",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--val-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/paper/ablations"))
    parser.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--pretrained-backbone", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    unknown = sorted(set(args.variants) - set(DEFAULT_VARIANTS))
    if unknown:
        raise ValueError(f"unknown variants: {', '.join(unknown)}")
    for variant in args.variants:
        for seed in args.seeds:
            command = [
                sys.executable,
                "-m",
                "experiments.ablations.train",
                "--variant",
                variant,
                "--train-data",
                str(args.train_data),
                "--val-data",
                str(args.val_data),
                "--output",
                str(args.output),
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--num-workers",
                str(args.num_workers),
                "--seed",
                str(seed),
            ]
            if args.pretrained_backbone is not None:
                command.extend(("--pretrained-backbone", str(args.pretrained_backbone)))
            print(" ".join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
