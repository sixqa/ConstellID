"""Torch-native cosine KNN and deterministic stratified splitting."""

from __future__ import annotations

import torch
from torch import Tensor


class CosineKNN:
    """Small cosine KNN used by the embedding validation pipeline."""

    def __init__(self, k: int = 3, batch_size: int = 512) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.k = k
        self.batch_size = batch_size
        self._features: Tensor | None = None
        self._labels: Tensor | None = None
        # Training aliases accepted by StableKNN subclasses.
        self.X_train: Tensor | None = None
        self.y_train: Tensor | None = None

    def fit(self, features: Tensor, labels: Tensor) -> CosineKNN:
        if features.ndim != 2:
            raise ValueError("features must have shape (N, D)")
        if labels.ndim != 1 or len(labels) != len(features):
            raise ValueError("labels must have shape (N,)")
        if len(features) < self.k:
            raise ValueError(f"k={self.k} exceeds training sample count {len(features)}")
        if labels.numel() and labels.min().item() < 0:
            raise ValueError("labels must be non-negative integers")

        self._features = features
        self._labels = labels.to(dtype=torch.int64)
        self.X_train = self._features
        self.y_train = self._labels
        return self

    def predict(self, features: Tensor) -> Tensor:
        if self._features is None or self._labels is None:
            raise RuntimeError("fit must be called before predict")
        if features.ndim != 2 or features.shape[1] != self._features.shape[1]:
            raise ValueError("query feature dimension does not match fitted features")

        predictions = [
            self._predict_batch(features[start : start + self.batch_size])
            for start in range(0, len(features), self.batch_size)
        ]
        if not predictions:
            return torch.empty(0, dtype=torch.int64, device=features.device)
        return torch.cat(predictions, dim=0)

    def _predict_batch(self, features: Tensor) -> Tensor:
        assert self._features is not None
        assert self._labels is not None

        similarities = torch.mm(features, self._features.T)
        indices = torch.topk(similarities, self.k, dim=1, largest=True).indices
        nearest_labels = self._labels[indices]
        class_count = int(self._labels.max().item()) + 1
        counts = torch.zeros(
            (len(nearest_labels), class_count),
            dtype=torch.float32,
            device=nearest_labels.device,
        )
        counts.scatter_add_(
            1,
            nearest_labels,
            torch.ones_like(nearest_labels, dtype=torch.float32),
        )
        return counts.argmax(dim=1)


def stratified_split(
    embeddings: Tensor,
    labels: Tensor,
    *,
    test_size: float = 0.2,
    shuffle: bool = True,
    random_seed: int | None = None,
    minimum_class_size: int = 4,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Split embeddings per class using the established return order."""

    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape (N, D)")
    if labels.ndim != 1 or len(labels) != len(embeddings):
        raise ValueError("labels must have shape (N,)")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    generator = None
    if random_seed is not None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(random_seed)

    train_indices: list[Tensor] = []
    test_indices: list[Tensor] = []
    for label in torch.unique(labels):
        class_indices = torch.nonzero(labels == label, as_tuple=True)[0]
        if len(class_indices) < minimum_class_size:
            continue

        if shuffle:
            permutation = torch.randperm(len(class_indices), generator=generator)
            permutation = permutation.to(class_indices.device)
            class_indices = class_indices[permutation]

        test_count = max(1, int(len(class_indices) * test_size))
        test_indices.append(class_indices[:test_count])
        train_indices.append(class_indices[test_count:])

    if not train_indices or not test_indices:
        raise ValueError("no class has enough samples for a stratified split")

    train_index = torch.cat(train_indices)
    test_index = torch.cat(test_indices)
    if shuffle:
        train_perm = torch.randperm(len(train_index), generator=generator).to(train_index.device)
        test_perm = torch.randperm(len(test_index), generator=generator).to(test_index.device)
        train_index = train_index[train_perm]
        test_index = test_index[test_perm]

    return (
        embeddings[train_index],
        embeddings[test_index],
        labels[train_index],
        labels[test_index],
    )


# Public alias used by experiment scripts.
KNN = CosineKNN
