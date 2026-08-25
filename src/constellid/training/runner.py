"""Native PyTorch training loop for the primary ConstellID model."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

import numpy as np
import torch
from torch.utils.data import DataLoader

from constellid.config import ExperimentConfig
from constellid.data.datasets import HDF5PointDataset
from constellid.evaluation.knn import CosineKNN, stratified_split
from constellid.training.checkpoint import (
    load_backbone_checkpoint,
    resume_training_checkpoint,
    save_training_checkpoint,
)
from constellid.training.model import ConstellIDModel


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


@torch.inference_mode()
def _validation_accuracy(
    model: ConstellIDModel,
    loader: DataLoader,
    *,
    device: torch.device,
    seed: int,
    runs: int,
) -> tuple[float, float]:
    model.eval()
    embeddings: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for points, batch_labels in loader:
        batch_embeddings, _ = model(points.to(device, non_blocking=True))
        embeddings.append(batch_embeddings.cpu())
        labels.append(batch_labels.cpu())

    all_embeddings = torch.cat(embeddings)
    all_labels = torch.cat(labels)
    generator = np.random.default_rng(seed)
    accuracies: list[float] = []
    for split_seed in generator.integers(0, 2**31 - 1, runs):
        train_x, test_x, train_y, test_y = stratified_split(
            all_embeddings,
            all_labels,
            random_seed=int(split_seed),
        )
        predictions = CosineKNN(k=3).fit(train_x, train_y).predict(test_x)
        accuracies.append((predictions == test_y).float().mean().item())
    return float(np.mean(accuracies)), float(np.std(accuracies))


def run_training(config: ExperimentConfig) -> None:
    """Train, validate and checkpoint without a framework wrapper."""

    _seed_everything(config.training.seed)
    device = _select_device(config.training.device)
    output_dir = Path(config.output.root) / config.output.experiment_name
    checkpoint_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = HDF5PointDataset(
        config.data.train_path,
        fixed_points=config.data.fixed_points,
        normalization=config.data.normalization,
        seed=config.training.seed,
    )
    val_dataset = HDF5PointDataset(
        config.data.val_path,
        fixed_points=config.data.fixed_points,
        normalization=config.data.normalization,
        seed=config.training.seed,
    )
    if len(train_dataset.class_names) != config.model.num_classes:
        raise ValueError(
            "model.num_classes must match the training HDF5 groups: "
            f"configured {config.model.num_classes}, found {len(train_dataset.class_names)}"
        )
    loader_options = {
        "batch_size": config.training.batch_size,
        "num_workers": config.training.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": config.training.num_workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    model = ConstellIDModel(
        num_classes=config.model.num_classes,
        embedding_dim=config.model.embedding_dim,
        first_k=config.model.first_k,
        second_k=config.model.second_k,
    ).to(device)
    if (
        config.training.pretrained_backbone is not None
        and config.training.resume_checkpoint is not None
    ):
        raise ValueError("pretrained_backbone and resume_checkpoint are mutually exclusive")
    if config.training.pretrained_backbone is not None:
        pretrained = load_backbone_checkpoint(
            config.training.pretrained_backbone,
            map_location=device,
        )
        model.model.load_state_dict(pretrained.state_dict(), strict=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: min((epoch + 1) / config.training.warmup_epochs, 1.0),
    )

    start_epoch = 0
    best_accuracy = 0.0
    if config.training.resume_checkpoint is not None:
        start_epoch, best_accuracy = resume_training_checkpoint(
            config.training.resume_checkpoint,
            training_model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            map_location=device,
        )

    mixed_precision = config.training.precision == "16-mixed" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision)
    epochs_without_improvement = 0
    metrics_path = output_dir / "metrics.jsonl"
    if config.training.resume_checkpoint is not None and metrics_path.is_file():
        records = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        values = [
            float(record["val_accuracy"])
            for record in records
            if "val_accuracy" in record
        ]
        if values:
            historical_best = values[0]
            last_improvement = 0
            for index, value in enumerate(values[1:], start=1):
                if value > historical_best:
                    historical_best = value
                    last_improvement = index
            best_accuracy = max(best_accuracy, historical_best)
            epochs_without_improvement = len(values) - 1 - last_improvement
        if epochs_without_improvement >= config.training.early_stopping_patience:
            print(
                f"checkpoint already satisfies early stopping at epoch "
                f"{start_epoch - 1}"
            )
            train_dataset.close()
            val_dataset.close()
            return
    model_config = asdict(config.model)
    training_config = asdict(config.training)
    for checkpoint_field in ("pretrained_backbone", "resume_checkpoint"):
        value = getattr(config.training, checkpoint_field)
        training_config[checkpoint_field] = str(value) if value is not None else None

    metrics_file: TextIO
    with metrics_path.open("a", encoding="utf-8") as metrics_file:
        for epoch in range(start_epoch, config.training.max_epochs):
            model.train()
            running_loss = 0.0
            for points, labels in train_loader:
                points = points.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=mixed_precision,
                ):
                    loss = model.training_loss(points, labels)
                scaler.scale(loss).backward()
                if config.training.gradient_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        config.training.gradient_clip_norm,
                    )
                scaler.step(optimizer)
                scaler.update()
                running_loss += loss.detach().item()

            scheduler.step()
            mean_loss = running_loss / max(len(train_loader), 1)
            val_accuracy, val_std = _validation_accuracy(
                model,
                val_loader,
                device=device,
                seed=config.training.seed,
                runs=config.training.evaluation_runs,
            )
            improved = val_accuracy > best_accuracy
            if improved:
                best_accuracy = val_accuracy
                epochs_without_improvement = 0
                save_training_checkpoint(
                    checkpoint_dir / "best.pt",
                    training_model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    best_accuracy=best_accuracy,
                    model_config=model_config,
                    training_config=training_config,
                )
            else:
                epochs_without_improvement += 1

            save_training_checkpoint(
                checkpoint_dir / "last.pt",
                training_model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_accuracy=best_accuracy,
                model_config=model_config,
                training_config=training_config,
            )
            summary = {
                "epoch": epoch,
                "train_loss": mean_loss,
                "val_accuracy": val_accuracy,
                "val_accuracy_std": val_std,
                "best_accuracy": best_accuracy,
                "learning_rate": scheduler.get_last_lr()[0],
            }
            serialized = json.dumps(summary)
            metrics_file.write(serialized + "\n")
            metrics_file.flush()
            print(serialized)
            if epochs_without_improvement >= config.training.early_stopping_patience:
                print(f"early stopping after epoch {epoch}")
                break
    train_dataset.close()
    val_dataset.close()


__all__ = ["run_training"]
