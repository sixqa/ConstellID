"""ResNet-Embedder image baseline from the manuscript."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights, resnet50

from constellid.evaluation.knn import CosineKNN, stratified_split
from constellid.models.heads import AdaFace
from experiments.common.datasets import image_folder
from experiments.common.training import (
    EarlyStopping,
    ExperimentModule,
    JsonLogger,
    ModelCheckpoint,
    NativeTrainer,
)


class ResNetEmbedder(nn.Module):
    """ImageNet-pretrained ResNet-50 projected to a 128-D unit sphere."""

    def __init__(
        self,
        embedding_dim: int = 128,
        *,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.embedding = nn.Linear(backbone.fc.in_features, embedding_dim)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(images).flatten(1)
        embedding = self.embedding(features)
        norms = embedding.norm(p=2, dim=1, keepdim=True)
        return F.normalize(embedding, p=2, dim=1), norms


class ResNetEmbedderExperiment(ExperimentModule):
    """Native-PyTorch AdaFace training wrapper."""

    def __init__(
        self,
        num_classes: int = 668,
        embedding_dim: int = 128,
        *,
        pretrained: bool = True,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-2,
        evaluation_runs: int = 5,
    ) -> None:
        super().__init__()
        self.embedding_model = ResNetEmbedder(
            embedding_dim=embedding_dim,
            pretrained=pretrained,
        )
        self.adaface = AdaFace(
            embedding_size=embedding_dim,
            classnum=num_classes,
            m=0.30,
            h=0.333,
            s=42,
            t_alpha=0.3,
        )
        self.criterion = nn.CrossEntropyLoss()
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.evaluation_runs = evaluation_runs
        self._validation_embeddings: list[torch.Tensor] = []
        self._validation_labels: list[torch.Tensor] = []

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.embedding_model(images)

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

    def training_step(self, batch, _batch_index):
        images, labels = batch
        embeddings, norms = self.embedding_model(images)
        logits = self.adaface(embeddings, norms, labels)
        return self.criterion(logits, labels)

    def validation_step(self, batch, _batch_index) -> None:
        images, labels = batch
        embeddings, _ = self.embedding_model(images)
        self._validation_embeddings.append(embeddings)
        self._validation_labels.append(labels)

    def on_validation_epoch_end(self) -> None:
        embeddings = torch.cat(self._validation_embeddings)
        labels = torch.cat(self._validation_labels)
        self._validation_embeddings.clear()
        self._validation_labels.clear()
        accuracies = []
        for run in range(self.evaluation_runs):
            train_x, test_x, train_y, test_y = stratified_split(
                embeddings,
                labels,
                random_seed=42 + run,
            )
            predictions = CosineKNN(k=1).fit(train_x, train_y).predict(test_x)
            accuracies.append((predictions == test_y).float().mean().item())
        self.log("val_accuracy", float(np.mean(accuracies)))

    def predict_step(self, batch, _batch_index):
        images, labels = batch[:2]
        embeddings, _ = self.embedding_model(images)
        return embeddings, labels


# Public names used by image-embedding and Grad-CAM experiments.
CrayfishFace = ResNetEmbedder
LCrayfishFace = ResNetEmbedderExperiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--val-data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/paper/baselines/image_resnet"),
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=300)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    train_dataset = image_folder(args.train_data, "train")
    validation_dataset = image_folder(args.val_data, "test")
    model_kwargs = {"num_classes": len(train_dataset.classes)}
    model = (
        ResNetEmbedderExperiment.load_from_checkpoint(
            args.checkpoint,
            strict=False,
            pretrained=False,
            **model_kwargs,
        )
        if args.checkpoint
        else ResNetEmbedderExperiment(**model_kwargs)
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    logger = JsonLogger(args.output, name="resnet_embedder")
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
                patience=15,
                mode="max",
            ),
        ],
        precision="16-mixed",
    )
    trainer.fit(model, train_loader, validation_loader)


if __name__ == "__main__":
    main()
