"""Run the simulated-pretraining versus training-from-scratch ablation."""

from __future__ import annotations

import argparse
from pathlib import Path

from constellid.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    OutputConfig,
    TrainingConfig,
)
from constellid.training.runner import run_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--val-data", type=Path, required=True)
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pretrained-backbone", type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/paper/pretraining"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.pretrained_backbone is not None and args.resume_checkpoint is not None:
        raise ValueError(
            "--pretrained-backbone and --resume-checkpoint are mutually exclusive"
        )
    condition = (
        args.resume_checkpoint.parents[2].name
        if args.resume_checkpoint is not None
        else ("pretrained" if args.pretrained_backbone else "scratch")
    )
    config = ExperimentConfig(
        data=DataConfig(
            train_path=args.train_data,
            val_path=args.val_data,
            fixed_points=120,
            normalization="unit_radius",
        ),
        model=ModelConfig(num_classes=args.num_classes),
        training=TrainingConfig(
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_epochs=args.epochs,
            seed=args.seed,
            pretrained_backbone=args.pretrained_backbone,
            resume_checkpoint=args.resume_checkpoint,
            early_stopping_patience=args.early_stopping_patience,
            evaluation_runs=5,
        ),
        output=OutputConfig(
            root=args.output,
            experiment_name=f"{condition}/seed_{args.seed}",
        ),
    )
    run_training(config)


if __name__ == "__main__":
    main()
