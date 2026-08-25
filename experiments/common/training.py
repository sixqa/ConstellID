"""Small native-PyTorch runner shared by the paper comparison experiments.

It supplies checkpointing, early stopping, mixed precision and JSONL metrics
without introducing Lightning or TensorBoard.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def _load(path: str | Path, map_location: str | torch.device = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _move_to_device(value: Any, device: torch.device) -> Any:
    if hasattr(value, "to"):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    return value


class ExperimentModule(nn.Module):
    """Base class providing metric logging and old-checkpoint loading."""

    def __init__(self) -> None:
        super().__init__()
        self._logged_metrics: dict[str, float] = {}

    def log(self, name: str, value: Any, **_: Any) -> None:
        if isinstance(value, torch.Tensor):
            value = value.detach().float().mean().item()
        self._logged_metrics[name] = float(value)

    def save_hyperparameters(self, *_: Any, **__: Any) -> None:
        """Kept as a no-op for old baseline constructors."""

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        strict: bool = True,
        map_location: str | torch.device = "cpu",
        **model_kwargs: Any,
    ) -> ExperimentModule:
        model = cls(**model_kwargs)
        checkpoint = _load(checkpoint_path, map_location)
        state = checkpoint.get("state_dict", checkpoint)
        if strict:
            model.load_state_dict(state, strict=True)
        else:
            current = model.state_dict()
            compatible = {
                key: value
                for key, value in state.items()
                if key in current and current[key].shape == value.shape
            }
            model.load_state_dict(compatible, strict=False)
        return model


class JsonLogger:
    """Append epoch metrics to a normal JSON Lines file."""

    def __init__(
        self,
        save_dir: str | Path,
        name: str,
        *,
        resume_directory: str | Path | None = None,
    ) -> None:
        self.save_dir = str(save_dir)
        self.name = name
        self.version = int(time.time())
        self.directory = (
            Path(resume_directory)
            if resume_directory is not None
            else Path(save_dir) / name / f"version_{self.version}"
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "metrics.jsonl"

    def write(self, metrics: dict[str, float | int]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics) + "\n")


@dataclass
class ModelCheckpoint:
    monitor: str = "val_accuracy"
    mode: str = "max"
    save_top_k: int = 1
    filename: str = "best-{epoch}"
    dirpath: str | Path = "outputs/training/checkpoints"
    save_last: bool = True
    verbose: bool = False

    def __post_init__(self) -> None:
        self.best: float | None = None
        Path(self.dirpath).mkdir(parents=True, exist_ok=True)

    def update(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        epoch: int,
        metrics: dict[str, float],
    ) -> None:
        value = metrics.get(self.monitor)
        improved = value is not None and (
            self.best is None
            or (self.mode == "max" and value > self.best)
            or (self.mode == "min" and value < self.best)
        )
        state = {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "metrics": metrics,
        }
        if self.save_last:
            torch.save(state, Path(self.dirpath) / "last.pt")
        if improved and self.save_top_k:
            self.best = value
            filename = self.filename.format(epoch=epoch, **metrics)
            torch.save(state, Path(self.dirpath) / f"{filename}.pt")
            if self.verbose:
                print(f"saved checkpoint: {filename}.pt")


@dataclass
class EarlyStopping:
    monitor: str = "val_accuracy"
    patience: int = 10
    mode: str = "max"
    verbose: bool = False

    def __post_init__(self) -> None:
        self.best: float | None = None
        self.stale_epochs = 0

    def update(self, metrics: dict[str, float]) -> bool:
        value = metrics.get(self.monitor)
        if value is None:
            return False
        improved = (
            self.best is None
            or (self.mode == "max" and value > self.best)
            or (self.mode == "min" and value < self.best)
        )
        if improved:
            self.best = value
            self.stale_epochs = 0
        else:
            self.stale_epochs += 1
        should_stop = self.stale_epochs >= self.patience
        if should_stop and self.verbose:
            print(f"early stopping: {self.monitor} did not improve")
        return should_stop


class NativeTrainer:
    """Execute the simple hook-based baseline experiments with native PyTorch."""

    def __init__(
        self,
        *,
        max_epochs: int = 1,
        logger: JsonLogger | bool | None = None,
        callbacks: list[Any] | None = None,
        precision: str = "32",
        accumulate_grad_batches: int = 1,
        gradient_clip_val: float = 0.0,
        **_: Any,
    ) -> None:
        self.max_epochs = max_epochs
        self.logger = logger if isinstance(logger, JsonLogger) else None
        self.callbacks = callbacks or []
        self.precision = precision
        self.accumulate_grad_batches = max(1, accumulate_grad_batches)
        self.gradient_clip_val = gradient_clip_val

    @staticmethod
    def _optimizer_and_scheduler(model: ExperimentModule):
        configured = model.configure_optimizers()
        scheduler = None
        if isinstance(configured, torch.optim.Optimizer):
            return configured, scheduler
        if isinstance(configured, (tuple, list)) and len(configured) == 2:
            optimizers, schedulers = configured
            optimizer = optimizers[0] if isinstance(optimizers, (tuple, list)) else optimizers
            scheduler = schedulers[0] if isinstance(schedulers, (tuple, list)) else schedulers
            return optimizer, scheduler
        if isinstance(configured, (tuple, list)) and configured:
            return configured[0], scheduler
        raise TypeError("configure_optimizers() returned an unsupported value")

    def fit(
        self,
        model: ExperimentModule,
        train_loader,
        val_loader,
        ckpt_path: str | Path | None = None,
    ) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        start_epoch = 0
        checkpoint = None
        if ckpt_path is not None:
            checkpoint = _load(ckpt_path, device)
            model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=False)
        optimizer, scheduler = self._optimizer_and_scheduler(model)
        if checkpoint is not None:
            if "optimizer" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer"])
            if scheduler is not None:
                scheduler_state = checkpoint.get("scheduler")
                if scheduler_state is not None:
                    scheduler.load_state_dict(scheduler_state)
                else:
                    scheduler.last_epoch = int(checkpoint.get("epoch", -1))
            start_epoch = int(checkpoint.get("epoch", -1)) + 1

        historical_metrics = []
        if self.logger is not None and self.logger.path.is_file():
            historical_metrics = [
                json.loads(line)
                for line in self.logger.path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        values = [
            float(record["val_accuracy"])
            for record in historical_metrics
            if "val_accuracy" in record
        ]
        if values:
            best = values[0]
            last_improvement = 0
            for index, value in enumerate(values[1:], start=1):
                if value > best:
                    best = value
                    last_improvement = index
            stale_epochs = len(values) - 1 - last_improvement
            for callback in self.callbacks:
                if isinstance(callback, ModelCheckpoint):
                    callback.best = best
                elif isinstance(callback, EarlyStopping):
                    callback.best = best
                    callback.stale_epochs = stale_epochs
            if any(
                isinstance(callback, EarlyStopping)
                and callback.stale_epochs >= callback.patience
                for callback in self.callbacks
            ):
                print(
                    f"checkpoint already satisfies early stopping at epoch "
                    f"{start_epoch - 1}"
                )
                return
        use_amp = self.precision == "16-mixed" and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        for epoch in range(start_epoch, self.max_epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses: list[float] = []
            for batch_index, batch in enumerate(train_loader):
                batch = _move_to_device(batch, device)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    loss = model.training_step(batch, batch_index)
                    scaled_loss = loss / self.accumulate_grad_batches
                scaler.scale(scaled_loss).backward()
                boundary = (batch_index + 1) % self.accumulate_grad_batches == 0
                if boundary or batch_index + 1 == len(train_loader):
                    if self.gradient_clip_val > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            self.gradient_clip_val,
                        )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                losses.append(loss.detach().item())

            model.eval()
            with torch.inference_mode():
                for batch_index, batch in enumerate(val_loader):
                    model.validation_step(_move_to_device(batch, device), batch_index)
                model.on_validation_epoch_end()
            if scheduler is not None:
                scheduler.step()

            metrics = dict(model._logged_metrics)
            metrics["epoch"] = epoch
            metrics["train_loss"] = sum(losses) / max(len(losses), 1)
            print(json.dumps(metrics))
            if self.logger is not None:
                self.logger.write(metrics)
            for callback in self.callbacks:
                if isinstance(callback, ModelCheckpoint):
                    callback.update(
                        model,
                        optimizer,
                        scheduler,
                        epoch,
                        model._logged_metrics,
                    )
            if any(
                callback.update(model._logged_metrics)
                for callback in self.callbacks
                if isinstance(callback, EarlyStopping)
            ):
                break

    @torch.inference_mode()
    def predict(self, model: ExperimentModule, dataloader, ckpt_path=None):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        if ckpt_path is not None:
            checkpoint = _load(ckpt_path, device)
            model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=False)
        return [
            model.predict_step(_move_to_device(batch, device), batch_index)
            for batch_index, batch in enumerate(dataloader)
        ]


__all__ = [
    "EarlyStopping",
    "ExperimentModule",
    "JsonLogger",
    "ModelCheckpoint",
    "NativeTrainer",
]
