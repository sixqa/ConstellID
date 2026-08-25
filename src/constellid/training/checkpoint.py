"""Explicit native checkpoint I/O with read compatibility for old runs."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from constellid.models.edge_gat import PointSetEmbedding
from constellid.training.model import ConstellIDModel


def _torch_load(path: str | Path, map_location: str | torch.device = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _backbone_state(checkpoint: Any) -> Mapping[str, torch.Tensor]:
    if not isinstance(checkpoint, Mapping):
        raise ValueError("checkpoint must be a mapping")

    native = checkpoint.get("model")
    if isinstance(native, Mapping):
        return native

    state_dict = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state_dict, Mapping):
        raise ValueError("checkpoint does not contain a state dictionary")
    backbone = {
        key.removeprefix("model."): value
        for key, value in state_dict.items()
        if isinstance(key, str) and key.startswith("model.")
    }
    if not backbone:
        raise ValueError("checkpoint does not contain model.* backbone weights")
    return backbone


def load_backbone_checkpoint(
    checkpoint_path: str | Path,
    *,
    embedding_dim: int = 128,
    first_k: int = 9,
    second_k: int = 11,
    map_location: str | torch.device = "cpu",
) -> PointSetEmbedding:
    """Load only the backbone; classifier-head keys are deliberately ignored."""

    checkpoint = _torch_load(checkpoint_path, map_location)
    model_config = checkpoint.get("model_config", {}) if isinstance(checkpoint, Mapping) else {}
    backbone = PointSetEmbedding(
        embedding_dim=int(model_config.get("embedding_dim", embedding_dim)),
        first_k=int(model_config.get("first_k", first_k)),
        second_k=int(model_config.get("second_k", second_k)),
    )
    backbone.load_state_dict(_backbone_state(checkpoint), strict=True)
    return backbone


def save_training_checkpoint(
    path: str | Path,
    *,
    training_model: ConstellIDModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_accuracy: float,
    model_config: Mapping[str, Any],
    training_config: Mapping[str, Any],
) -> None:
    """Save one complete, resumable native PyTorch training state."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model": training_model.model.state_dict(),
            "head": training_model.adaface.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_accuracy": best_accuracy,
            "model_config": dict(model_config),
            "training_config": dict(training_config),
        },
        destination,
    )


def resume_training_checkpoint(
    path: str | Path,
    *,
    training_model: ConstellIDModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    map_location: str | torch.device = "cpu",
) -> tuple[int, float]:
    """Restore a native checkpoint and return ``(next_epoch, best_accuracy)``."""

    checkpoint = _torch_load(path, map_location)
    required = {"model", "head", "optimizer", "scheduler", "epoch"}
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(
            "full resume requires a native checkpoint; missing: " + ", ".join(sorted(missing))
        )
    training_model.model.load_state_dict(checkpoint["model"], strict=True)
    training_model.adaface.load_state_dict(checkpoint["head"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    return int(checkpoint["epoch"]) + 1, float(checkpoint.get("best_accuracy", 0.0))


__all__ = [
    "load_backbone_checkpoint",
    "resume_training_checkpoint",
    "save_training_checkpoint",
]
