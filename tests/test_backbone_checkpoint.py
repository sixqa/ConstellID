import pytest

pytest.importorskip("torch_geometric")
pytest.importorskip("torch_cluster")

import torch

from constellid.training.checkpoint import load_backbone_checkpoint
from constellid.training.model import ConstellIDModel


def test_backbone_loader_ignores_old_classifier_head(tmp_path) -> None:
    source = ConstellIDModel(num_classes=3)
    checkpoint_path = tmp_path / "pretrained.ckpt"
    state_dict = {
        key.replace("adaface.", "adaface_."): value for key, value in source.state_dict().items()
    }
    torch.save({"state_dict": state_dict}, checkpoint_path)

    loaded = load_backbone_checkpoint(checkpoint_path)

    for key, value in source.model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)
