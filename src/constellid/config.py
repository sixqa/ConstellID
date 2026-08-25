"""Typed configuration loaded from TOML files."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, TypeVar

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

T = TypeVar("T")


@dataclass(frozen=True)
class DataConfig:
    train_path: Path
    val_path: Path
    fixed_points: int = 120
    normalization: str = "unit_radius"


@dataclass(frozen=True)
class ModelConfig:
    num_classes: int = 921
    embedding_dim: int = 128
    first_k: int = 9
    second_k: int = 11


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 256
    num_workers: int = 8
    max_epochs: int = 300
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    warmup_epochs: int = 10
    early_stopping_patience: int = 60
    precision: str = "16-mixed"
    seed: int = 42
    device: str = "auto"
    gradient_clip_norm: float = 0.5
    evaluation_runs: int = 6
    pretrained_backbone: Path | None = None
    resume_checkpoint: Path | None = None


@dataclass(frozen=True)
class OutputConfig:
    root: Path = Path("outputs")
    experiment_name: str = "edge_gat"


@dataclass(frozen=True)
class ExperimentConfig:
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    output: OutputConfig


@dataclass(frozen=True)
class EvaluationConfig:
    checkpoint: Path
    data_path: Path
    fixed_points: int = 120
    normalization: str = "unit_radius"
    batch_size: int = 256
    num_workers: int = 4
    k: int = 3
    test_size: float = 0.2
    seed: int = 42


@dataclass(frozen=True)
class DetectionConfig:
    model_path: Path = Path(".local/models/point_detector/end2end.onnx")
    device: str = "cpu"
    score_threshold: float = 0.4
    iou_threshold: float = 0.08
    minimum_image_dimension: int = 3072
    slice_height: int = 800
    slice_width: int = 1330
    overlap_ratio: float = 0.2
    include_full_image: bool = True
    slice_batch_size: int = 4
    edge_margin_ratio: float = 0.0
    center_distance_threshold: float = 0.5
    maximum_detections: int = 0


def _construct(config_type: type[T], values: dict[str, Any]) -> T:
    known_fields = {field.name for field in fields(config_type)}
    unknown = set(values) - known_fields
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"unknown {config_type.__name__} fields: {names}")
    return config_type(**values)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a training experiment configuration."""

    config_path = Path(path)
    with config_path.open("rb") as config_file:
        raw = tomllib.load(config_file)

    data_values = dict(raw.get("data", {}))
    if "train_path" not in data_values or "val_path" not in data_values:
        raise ValueError("[data] must define train_path and val_path")
    data_values["train_path"] = Path(data_values["train_path"])
    data_values["val_path"] = Path(data_values["val_path"])

    output_values = dict(raw.get("output", {}))
    if "root" in output_values:
        output_values["root"] = Path(output_values["root"])

    training_values = dict(raw.get("training", {}))
    for checkpoint_field in ("pretrained_backbone", "resume_checkpoint"):
        if training_values.get(checkpoint_field) is not None:
            training_values[checkpoint_field] = Path(training_values[checkpoint_field])

    return ExperimentConfig(
        data=_construct(DataConfig, data_values),
        model=_construct(ModelConfig, dict(raw.get("model", {}))),
        training=_construct(TrainingConfig, training_values),
        output=_construct(OutputConfig, output_values),
    )


def load_evaluation_config(path: str | Path) -> EvaluationConfig:
    """Load and validate an embedding evaluation configuration."""

    config_path = Path(path)
    with config_path.open("rb") as config_file:
        raw = tomllib.load(config_file)
    values = dict(raw.get("evaluation", {}))
    for required in ("checkpoint", "data_path"):
        if required not in values:
            raise ValueError(f"[evaluation] must define {required}")
        values[required] = Path(values[required])
    return _construct(EvaluationConfig, values)


def load_detection_config(path: str | Path) -> DetectionConfig:
    """Load point-detector runtime configuration."""

    config_path = Path(path)
    with config_path.open("rb") as config_file:
        raw = tomllib.load(config_file)
    values = dict(raw.get("detection", {}))
    if "model_path" in values:
        values["model_path"] = Path(values["model_path"])
    return _construct(DetectionConfig, values)
