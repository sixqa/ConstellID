from pathlib import Path

import pytest

from constellid.config import (
    load_detection_config,
    load_evaluation_config,
    load_experiment_config,
)


def test_load_training_config() -> None:
    config = load_experiment_config("configs/train.toml")

    assert config.data.train_path == Path(".local/data/train_test_dataset/train_fam.h5")
    assert config.model.embedding_dim == 128
    assert config.training.seed == 42


def test_config_rejects_unknown_fields(tmp_path: Path) -> None:
    config_path = tmp_path / "invalid.toml"
    config_path.write_text(
        '[data]\ntrain_path = "train.h5"\nval_path = "val.h5"\nunknown = true\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown"):
        load_experiment_config(config_path)


def test_load_evaluation_config() -> None:
    config = load_evaluation_config("configs/evaluate.toml")

    assert config.checkpoint == Path(
        ".local/models/checkpoints/primary/constellid_fold_1.ckpt"
    )
    assert config.k == 3


def test_load_detection_config() -> None:
    config = load_detection_config("configs/detect.toml")

    assert config.model_path == Path(".local/models/point_detector/end2end.onnx")
    assert config.score_threshold == 0.4
    assert config.iou_threshold == 0.08
    assert config.slice_width == 1330
    assert config.overlap_ratio == 0.2
    assert config.center_distance_threshold == 0.5


def test_load_baseline_detection_config() -> None:
    config = load_detection_config("configs/detect_baseline.toml")

    assert config.score_threshold == 0.3
    assert config.iou_threshold == 0.1
    assert config.slice_batch_size == 1
    assert config.center_distance_threshold == 0.0
