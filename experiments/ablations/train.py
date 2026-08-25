"""Train one Figure 6 operator variant with the shared AdaFace protocol."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from constellid.data.datasets import HDF5PointDataset
from constellid.evaluation.knn import CosineKNN, stratified_split
from constellid.models.heads import AdaFace
from experiments.ablations.operators import build_backbone
from experiments.common.training import (
    EarlyStopping,
    ExperimentModule,
    JsonLogger,
    ModelCheckpoint,
    NativeTrainer,
)


class OperatorExperiment(ExperimentModule):
    def __init__(
        self,
        *,
        variant: str,
        num_classes: int,
        embedding_dim: int = 128,
        evaluation_runs: int = 5,
    ) -> None:
        super().__init__()
        self.model = build_backbone(variant, embedding_dim=embedding_dim)
        self.adaface = AdaFace(
            embedding_size=embedding_dim,
            classnum=num_classes,
            m=0.30,
            h=0.333,
            s=42,
            t_alpha=0.3,
        )
        self.loss = nn.CrossEntropyLoss()
        self.evaluation_runs = evaluation_runs
        self._embeddings: list[torch.Tensor] = []
        self._labels: list[torch.Tensor] = []

    def forward(self, points: torch.Tensor):
        return self.model(points)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: min((epoch + 1) / 10, 1.0),
        )
        return [optimizer], [scheduler]

    def training_step(self, batch, _batch_index):
        points, labels = batch
        embeddings, norms = self.model(points)
        return self.loss(self.adaface(embeddings, norms, labels), labels)

    def validation_step(self, batch, _batch_index) -> None:
        points, labels = batch
        embeddings, _ = self.model(points)
        self._embeddings.append(embeddings)
        self._labels.append(labels)

    def on_validation_epoch_end(self) -> None:
        embeddings = torch.cat(self._embeddings)
        labels = torch.cat(self._labels)
        self._embeddings.clear()
        self._labels.clear()
        accuracies = []
        for run in range(self.evaluation_runs):
            train_x, test_x, train_y, test_y = stratified_split(
                embeddings,
                labels,
                random_seed=42 + run,
            )
            prediction = CosineKNN(k=1).fit(train_x, train_y).predict(test_x)
            accuracies.append((prediction == test_y).float().mean().item())
        self.log("val_accuracy", float(np.mean(accuracies)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=(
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
        ),
        required=True,
    )
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--val-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/paper/ablations"))
    parser.add_argument("--fixed-points", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument(
        "--pretrained-backbone",
        type=Path,
        help="Optional simulated-pretraining checkpoint; omit for the no-pretraining ablation.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    train_dataset = HDF5PointDataset(
        args.train_data,
        fixed_points=args.fixed_points,
        seed=args.seed,
    )
    validation_dataset = HDF5PointDataset(
        args.val_data,
        fixed_points=args.fixed_points,
        seed=42,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    model = OperatorExperiment(
        variant=args.variant,
        num_classes=len(train_dataset.class_names),
    )
    if args.pretrained_backbone is not None:
        checkpoint = torch.load(args.pretrained_backbone, map_location="cpu", weights_only=False)
        state = checkpoint.get("state_dict", checkpoint)
        backbone_state = {
            key.removeprefix("model."): value
            for key, value in state.items()
            if key.removeprefix("model.") in model.model.state_dict()
            and model.model.state_dict()[key.removeprefix("model.")].shape == value.shape
        }
        model.model.load_state_dict(backbone_state, strict=False)
    model.log(
        "trainable_parameters",
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
    )
    model.log(
        "backbone_parameters",
        sum(parameter.numel() for parameter in model.model.parameters() if parameter.requires_grad),
    )
    logger = JsonLogger(
        args.output,
        f"{args.variant}/seed_{args.seed}",
        resume_directory=(
            args.resume_checkpoint.parent if args.resume_checkpoint is not None else None
        ),
    )
    trainer = NativeTrainer(
        max_epochs=args.epochs,
        logger=logger,
        callbacks=[
            ModelCheckpoint(
                monitor="val_accuracy",
                mode="max",
                filename="best-{epoch}-{val_accuracy:.4f}",
                dirpath=logger.directory,
            ),
            EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=args.early_stopping_patience,
            ),
        ],
        precision="16-mixed",
        gradient_clip_val=0.5,
    )
    trainer.fit(
        model,
        train_loader,
        validation_loader,
        ckpt_path=args.resume_checkpoint,
    )


if __name__ == "__main__":
    main()
