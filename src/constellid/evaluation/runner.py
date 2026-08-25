"""Configuration-driven checkpoint evaluation."""

from __future__ import annotations

import json

import torch
from torch.utils.data import DataLoader

from constellid.config import EvaluationConfig
from constellid.data.datasets import HDF5PointDataset
from constellid.evaluation.knn import CosineKNN, stratified_split
from constellid.training.checkpoint import load_backbone_checkpoint


def run_evaluation(config: EvaluationConfig) -> dict[str, float | int]:
    """Evaluate a checkpoint with the standard cosine-KNN protocol."""

    dataset = HDF5PointDataset(
        config.data_path,
        fixed_points=config.fixed_points,
        normalization=config.normalization,
        seed=config.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
        persistent_workers=config.num_workers > 0,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_backbone_checkpoint(config.checkpoint, map_location="cpu").to(device).eval()
    embedding_batches: list[torch.Tensor] = []
    label_batches: list[torch.Tensor] = []
    with torch.inference_mode():
        for points, batch_labels in loader:
            batch_embeddings, _ = model(points.to(device, non_blocking=True))
            embedding_batches.append(batch_embeddings.cpu())
            label_batches.append(batch_labels)
    embeddings = torch.cat(embedding_batches)
    labels = torch.cat(label_batches)

    train_x, test_x, train_y, test_y = stratified_split(
        embeddings,
        labels,
        test_size=config.test_size,
        random_seed=config.seed,
    )
    predicted_labels = CosineKNN(k=config.k).fit(train_x, train_y).predict(test_x)
    result: dict[str, float | int] = {
        "accuracy": (predicted_labels == test_y).float().mean().item(),
        "samples": len(dataset),
        "train_samples": len(train_x),
        "test_samples": len(test_x),
        "classes": len(torch.unique(labels)),
    }
    print(json.dumps(result, indent=2))
    return result
