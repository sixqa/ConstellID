"""Edge-aware graph attention backbone used by ConstellID."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_cluster import knn_graph
from torch_geometric.nn import MessagePassing
from torch_geometric.nn.aggr import Aggregation, MeanAggregation
from torch_geometric.utils import scatter, softmax


class EdgeGATv2Conv(MessagePassing):
    """Multi-head graph attention augmented with relative edge features."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        heads: int = 4,
        *,
        relative_key: bool = True,
        dynamic_attention: bool = True,
        edge_value: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.heads = heads
        self.relative_key = relative_key
        self.dynamic_attention = dynamic_attention
        self.edge_value = edge_value

        self.lin_k = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_channels, heads * out_channels),
        )
        self.lin_q = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_channels, heads * out_channels),
        )
        self.mlp = nn.Sequential(
            nn.Linear((2 if edge_value else 1) * in_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_channels, heads * out_channels),
            nn.BatchNorm1d(heads * out_channels),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
        )
        self.out_proj = nn.Linear(heads * out_channels, out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        query = self.lin_q(x)
        alpha = self.edge_updater(edge_index, x=x, query=query)
        output = self.propagate(edge_index, x=x, alpha=alpha)
        return self.out_proj(output.flatten(1))

    def edge_update(
        self,
        x_i: torch.Tensor,
        x_j: torch.Tensor,
        query_i: torch.Tensor,
        index: torch.Tensor,
        dim_size: int,
    ) -> torch.Tensor:
        if not self.dynamic_attention:
            uniform_logits = x_i.new_zeros((len(x_i), self.heads))
            return softmax(uniform_logits, index, num_nodes=dim_size)
        query = query_i.view(-1, self.heads, self.out_channels)
        key_input = x_j - x_i if self.relative_key else x_j
        key = self.lin_k(key_input).view(-1, self.heads, self.out_channels)
        alpha = (query * key).sum(dim=-1) / math.sqrt(self.out_channels)
        return softmax(alpha, index, num_nodes=dim_size)

    def message(
        self,
        x_i: torch.Tensor,
        x_j: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        value_input = (
            torch.cat([x_i, x_j - x_i], dim=-1)
            if self.edge_value
            else x_j
        )
        outputs = self.mlp(value_input)
        outputs = outputs.view(-1, self.heads, self.out_channels)
        return outputs * alpha.view(-1, self.heads, 1)

    def aggregate(
        self,
        inputs: torch.Tensor,
        index: torch.Tensor,
        dim_size: int,
    ) -> torch.Tensor:
        return scatter(inputs, index, dim=0, dim_size=dim_size, reduce="sum")


class GlobalAttentionPool(Aggregation):
    """Learn a normalized attention weight for every graph node."""

    def __init__(self, in_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.gate_nn = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_channels, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        index: torch.Tensor | None = None,
        ptr: torch.Tensor | None = None,
        dim_size: int | None = None,
        dim: int = 0,
    ) -> torch.Tensor:
        gate = softmax(self.gate_nn(x), index, ptr, dim_size, dim)
        gate = F.dropout(gate, p=0.1, training=self.training)
        return self.reduce(gate * x, index, ptr, dim_size, dim)


class PointSetEmbedding(nn.Module):
    """Convert a batch of 2D point constellations into normalized embeddings."""

    def __init__(
        self,
        input_dim: int = 2,
        embedding_dim: int = 128,
        first_k: int = 9,
        second_k: int = 11,
        *,
        relative_key: bool = True,
        dynamic_attention: bool = True,
        edge_value: bool = True,
        dynamic_second_graph: bool = True,
        attention_pool: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.first_k = first_k
        self.second_k = second_k
        self.dynamic_second_graph = dynamic_second_graph

        operator_options = {
            "relative_key": relative_key,
            "dynamic_attention": dynamic_attention,
            "edge_value": edge_value,
        }
        self.conv1 = EdgeGATv2Conv(input_dim, 128, 64, **operator_options)
        self.conv2 = EdgeGATv2Conv(64, 256, 128, **operator_options)
        self.fusion = nn.Sequential(
            nn.Linear(64 + 128, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
        )
        self.global_att_pool = (
            GlobalAttentionPool(1024, 128) if attention_pool else MeanAggregation()
        )
        self.fc_embedding = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, embedding_dim),
        )
        self.init_weights()

    def init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3 or x.shape[-1] != self.input_dim:
            raise ValueError(
                f"expected input shape (batch, points, {self.input_dim}), got {tuple(x.shape)}"
            )

        batch_size, point_count, _ = x.shape
        positions = x.reshape(-1, self.input_dim)
        batch = torch.arange(batch_size, device=x.device).repeat_interleave(point_count)

        edge_index = knn_graph(positions, self.first_k, batch)
        feature1 = self.conv1(positions, edge_index)
        second_graph_input = feature1 if self.dynamic_second_graph else positions
        edge_index2 = knn_graph(second_graph_input, self.second_k, batch)
        feature2 = self.conv2(feature1, edge_index2)

        output = self.fusion(torch.cat([feature1, feature2], dim=1))
        pooled = self.global_att_pool(x=output, index=batch)
        embedding = self.fc_embedding(pooled)
        norms = torch.norm(embedding, 2, -1, keepdim=True)
        normalized = embedding / norms.clamp_min(torch.finfo(embedding.dtype).eps)
        return normalized, norms

    def freeze_backbone(self) -> None:
        """Compatibility hook retained for existing checkpoints and scripts."""
