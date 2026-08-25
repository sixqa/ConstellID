"""Runtime dependency and project-layout diagnostics."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def collect_diagnostics(project_root: str | Path = ".") -> dict[str, object]:
    root = Path(project_root).resolve()
    modules = [
        "torch",
        "h5py",
        "torch_geometric",
        "torch_cluster",
        "onnx",
        "onnxruntime",
        "cv2",
    ]
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "project_root": str(root),
        "dependencies": {
            module: importlib.util.find_spec(module) is not None for module in modules
        },
        "paths": {
            "train_config": (root / "configs" / "train.toml").is_file(),
            "train_dataset": (
                root / ".local" / "data" / "train_test_dataset" / "train_fam.h5"
            ).is_file(),
            "validation_dataset": (
                root / ".local" / "data" / "train_test_dataset" / "test_fam.h5"
            ).is_file(),
        },
    }


def print_diagnostics(project_root: str | Path = ".") -> None:
    print(json.dumps(collect_diagnostics(project_root), indent=2))
