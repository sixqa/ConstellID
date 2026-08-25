"""Native PyTorch training model for the primary ConstellID network."""

from __future__ import annotations

import torch
import torch.nn as nn

from constellid.models.edge_gat import PointSetEmbedding
from constellid.models.heads import AdaFace


class ConstellIDModel(nn.Module):
    """EdgeGAT backbone plus the AdaFace head used only during training."""

    def __init__(
        self,
        *,
        num_classes: int = 921,
        embedding_dim: int = 128,
        first_k: int = 9,
        second_k: int = 11,
    ) -> None:
        super().__init__()
        self.model = PointSetEmbedding(
            embedding_dim=embedding_dim,
            first_k=first_k,
            second_k=second_k,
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

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(points)

    def training_loss(self, points: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        embeddings, norms = self.model(points)
        logits = self.adaface(embeddings, norms, labels)
        return self.criterion(logits, labels)


__all__ = ["ConstellIDModel"]
