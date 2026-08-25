"""ConstellID backbones that differ only in their graph convolution operator."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_cluster import knn_graph
from torch_geometric.nn import EdgeConv, GATv2Conv

from constellid.models.edge_gat import (
    EdgeGATv2Conv,
    GlobalAttentionPool,
    PointSetEmbedding,
)


def _edge_mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(2 * input_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.LeakyReLU(0.2),
        nn.Linear(hidden_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.LeakyReLU(0.2),
        nn.Linear(hidden_dim, output_dim),
        nn.BatchNorm1d(output_dim),
        nn.LeakyReLU(0.2),
        nn.Dropout(0.2),
    )


class OperatorBackbone(nn.Module):
    """Shared two-layer encoder for EdgeGATv2, EdgeConv, and GATv2."""

    def __init__(
        self,
        operator: str,
        *,
        embedding_dim: int = 128,
        first_k: int = 9,
        second_k: int = 11,
    ) -> None:
        super().__init__()
        self.operator = operator
        self.first_k = first_k
        self.second_k = second_k
        if operator == "edgegatv2":
            self.conv1 = EdgeGATv2Conv(2, 128, 64)
            self.conv2 = EdgeGATv2Conv(64, 256, 128)
        elif operator == "edgeconv":
            self.conv1 = EdgeConv(_edge_mlp(2, 128, 64), aggr="add")
            self.conv2 = EdgeConv(_edge_mlp(64, 256, 128), aggr="add")
        elif operator == "gatv2":
            self.conv1 = GATv2Conv(2, 64, heads=4, concat=False)
            self.conv2 = GATv2Conv(64, 128, heads=4, concat=False)
        else:
            raise ValueError(f"unsupported two-layer operator: {operator}")
        self.fusion = nn.Sequential(
            nn.Linear(192, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
        )
        self.pool = GlobalAttentionPool(1024, 128)
        self.projection = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, embedding_dim),
        )

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, point_count, dimensions = points.shape
        if dimensions != 2:
            raise ValueError("operator ablation expects 2-D points")
        features = points.reshape(-1, 2)
        batch = torch.arange(batch_size, device=points.device).repeat_interleave(point_count)
        first_edges = knn_graph(features, self.first_k, batch)
        feature1 = self.conv1(features, first_edges)
        second_edges = knn_graph(feature1, self.second_k, batch)
        feature2 = self.conv2(feature1, second_edges)
        fused = self.fusion(torch.cat([feature1, feature2], dim=1))
        embedding = self.projection(self.pool(fused, index=batch))
        norms = embedding.norm(p=2, dim=1, keepdim=True)
        return F.normalize(embedding, p=2, dim=1), norms


class DGCNNBackbone(nn.Module):
    """Four-layer EdgeConv model denoted DGCNN* in the manuscript."""

    def __init__(
        self,
        *,
        embedding_dim: int = 128,
        k: tuple[int, int, int, int] = (9, 11, 11, 11),
    ) -> None:
        super().__init__()
        self.k = k
        channels = ((2, 64), (64, 64), (64, 64), (64, 128))
        hidden = (128, 128, 128, 256)
        self.layers = nn.ModuleList(
            EdgeConv(_edge_mlp(in_dim, hidden_dim, out_dim), aggr="add")
            for (in_dim, out_dim), hidden_dim in zip(channels, hidden)
        )
        self.fusion = nn.Sequential(
            nn.Linear(64 + 64 + 64 + 128, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
        )
        self.pool = GlobalAttentionPool(1024, 128)
        self.projection = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, embedding_dim),
        )

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, point_count, dimensions = points.shape
        if dimensions != 2:
            raise ValueError("DGCNN* expects 2-D points")
        feature = points.reshape(-1, 2)
        batch = torch.arange(batch_size, device=points.device).repeat_interleave(point_count)
        outputs = []
        for layer, neighbors in zip(self.layers, self.k):
            feature = layer(feature, knn_graph(feature, neighbors, batch))
            outputs.append(feature)
        embedding = self.projection(self.pool(self.fusion(torch.cat(outputs, dim=1)), index=batch))
        norms = embedding.norm(p=2, dim=1, keepdim=True)
        return F.normalize(embedding, p=2, dim=1), norms


class PointNetBackbone(nn.Module):
    """Permutation-invariant PointNet baseline with a 128-D embedding head."""

    def __init__(self, *, embedding_dim: int = 128) -> None:
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Linear(2, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),
        )
        self.projection = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(512, embedding_dim),
        )

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, point_count, dimensions = points.shape
        if dimensions != 2:
            raise ValueError("PointNet expects 2-D points")
        features = self.point_mlp(points.reshape(-1, dimensions))
        pooled = features.reshape(batch_size, point_count, -1).amax(dim=1)
        embedding = self.projection(pooled)
        norms = embedding.norm(p=2, dim=1, keepdim=True)
        return F.normalize(embedding, p=2, dim=1), norms


BackboneFactory = Callable[[], nn.Module]


def build_backbone(variant: str, *, embedding_dim: int = 128) -> nn.Module:
    """Build an operator baseline or one controlled EdgeGATv2 component ablation."""

    if variant == "edgegatv2":
        return PointSetEmbedding(embedding_dim=embedding_dim)
    component_options = {
        "no_relative_key": {"relative_key": False},
        "uniform_attention": {"dynamic_attention": False},
        "neighbor_value": {"edge_value": False},
        "static_second_graph": {"dynamic_second_graph": False},
        "mean_pool": {"attention_pool": False},
    }
    if variant in component_options:
        return PointSetEmbedding(
            embedding_dim=embedding_dim,
            **component_options[variant],
        )
    if variant in {"edgeconv", "gatv2"}:
        return OperatorBackbone(variant, embedding_dim=embedding_dim)
    if variant == "dgcnn":
        return DGCNNBackbone(embedding_dim=embedding_dim)
    if variant == "pointnet":
        return PointNetBackbone(embedding_dim=embedding_dim)
    raise ValueError(f"unknown ablation variant: {variant}")


__all__ = [
    "DGCNNBackbone",
    "OperatorBackbone",
    "PointNetBackbone",
    "build_backbone",
]
