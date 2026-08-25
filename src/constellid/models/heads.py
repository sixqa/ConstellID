"""Metric-learning classification heads."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.nn import Module, Parameter


def l2_norm(inputs: torch.Tensor, axis: int = 1) -> torch.Tensor:
    return torch.div(inputs, torch.norm(inputs, 2, axis, True))


class AdaFace(Module):
    """Adaptive angular-margin head used by the primary training pipeline."""

    def __init__(
        self,
        embedding_size: int = 512,
        classnum: int = 70722,
        m: float = 0.4,
        h: float = 0.333,
        s: float = 64.0,
        t_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.classnum = classnum
        self.kernel = Parameter(torch.empty(embedding_size, classnum))
        self.kernel.data.uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5)
        self.m = m
        self.eps = 1e-3
        self.h = h
        self.s = s
        self.t_alpha = t_alpha
        self.register_buffer("t", torch.zeros(1))
        self.register_buffer("batch_mean", torch.ones(1) * 20)
        self.register_buffer("batch_std", torch.ones(1) * 100)

    def forward(
        self,
        embeddings: torch.Tensor,
        norms: torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        kernel_norm = l2_norm(self.kernel, axis=0)
        cosine = torch.mm(embeddings, kernel_norm)
        cosine = cosine.clamp(-1 + self.eps, 1 - self.eps)

        safe_norms = torch.clip(norms, min=0.001, max=100).clone().detach()
        with torch.no_grad():
            mean = safe_norms.mean().detach()
            std = safe_norms.std().detach()
            self.batch_mean = mean * self.t_alpha + (1 - self.t_alpha) * self.batch_mean
            self.batch_std = std * self.t_alpha + (1 - self.t_alpha) * self.batch_std

        margin_scaler = (safe_norms - self.batch_mean) / (self.batch_std + self.eps)
        margin_scaler = torch.clip(margin_scaler * self.h, -1, 1)

        angular_margin = torch.zeros_like(cosine)
        angular_margin.scatter_(1, label.reshape(-1, 1), 1.0)
        angular_margin *= self.m * margin_scaler * -1
        theta = cosine.acos()
        cosine = torch.clip(
            theta + angular_margin,
            min=self.eps,
            max=math.pi - self.eps,
        ).cos()

        additive_margin = torch.zeros_like(cosine)
        additive_margin.scatter_(1, label.reshape(-1, 1), 1.0)
        additive_margin *= self.m + (self.m * margin_scaler)
        return (cosine - additive_margin) * self.s


class CosFace(nn.Module):
    def __init__(
        self,
        embedding_size: int = 512,
        classnum: int = 51332,
        s: float = 64.0,
        m: float = 0.4,
    ) -> None:
        super().__init__()
        self.classnum = classnum
        self.kernel = Parameter(torch.empty(embedding_size, classnum))
        self.kernel.data.uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5)
        self.m = m
        self.s = s
        self.eps = 1e-4

    def forward(
        self,
        embeddings: torch.Tensor,
        norms: torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        del norms
        cosine = torch.mm(embeddings, l2_norm(self.kernel, axis=0))
        cosine = cosine.clamp(-1 + self.eps, 1 - self.eps)
        margin = torch.zeros_like(cosine)
        margin.scatter_(1, label.reshape(-1, 1), self.m)
        return (cosine - margin) * self.s


class ArcFace(Module):
    def __init__(
        self,
        embedding_size: int = 512,
        classnum: int = 51332,
        s: float = 64.0,
        m: float = 0.5,
    ) -> None:
        super().__init__()
        self.classnum = classnum
        self.kernel = Parameter(torch.empty(embedding_size, classnum))
        self.kernel.data.uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5)
        self.m = m
        self.s = s
        self.eps = 1e-4

    def forward(
        self,
        embeddings: torch.Tensor,
        norms: torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        del norms
        cosine = torch.mm(embeddings, l2_norm(self.kernel, axis=0))
        cosine = cosine.clamp(-1 + self.eps, 1 - self.eps)
        margin = torch.zeros_like(cosine)
        margin.scatter_(1, label.reshape(-1, 1), self.m)
        theta = cosine.acos()
        return torch.clip(theta + margin, min=self.eps, max=math.pi - self.eps).cos() * self.s


def build_head(
    head_type: str,
    embedding_size: int,
    class_num: int,
    m: float,
    t_alpha: float,
    h: float,
    s: float,
) -> Module:
    head_types = {
        "adaface": lambda: AdaFace(embedding_size, class_num, m, h, s, t_alpha),
        "arcface": lambda: ArcFace(embedding_size, class_num, s, m),
        "cosface": lambda: CosFace(embedding_size, class_num, s, m),
    }
    try:
        return head_types[head_type]()
    except KeyError as error:
        raise ValueError(f"unknown head type: {head_type}") from error


__all__ = ["AdaFace", "ArcFace", "CosFace", "build_head", "l2_norm"]
