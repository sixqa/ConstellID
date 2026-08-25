"""HDF5-backed datasets for point-constellation training."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from constellid.data.preprocessing import (
    normalize_unit_radius,
    normalize_zscore,
    sample_fixed_points,
)

Normalization = Literal["unit_radius", "zscore", "none"]


class HDF5PointDataset(Dataset):
    """Read the ``class/sample -> (N, 2)`` HDF5 layout used by ConstellID."""

    def __init__(
        self,
        path: str | Path,
        *,
        fixed_points: int | None = 120,
        normalization: Normalization = "unit_radius",
        dtype: torch.dtype = torch.float32,
        seed: int | None = None,
    ) -> None:
        self.path = Path(path)
        self.fixed_points = fixed_points
        self.normalization = normalization
        self.dtype = dtype
        self.seed = seed
        self._handle: h5py.File | None = None

        if normalization not in {"unit_radius", "zscore", "none"}:
            raise ValueError(f"unknown normalization: {normalization}")
        if not self.path.is_file():
            raise FileNotFoundError(self.path)

        self.samples: list[tuple[str, str]] = []
        self.labels: list[int] = []
        with h5py.File(self.path, "r") as handle:
            self.class_names = sorted(handle.keys())
            for label, class_name in enumerate(self.class_names):
                for sample_name in handle[class_name].keys():
                    self.samples.append((class_name, sample_name))
                    self.labels.append(label)

    def __len__(self) -> int:
        return len(self.samples)

    def _open(self) -> h5py.File:
        if self._handle is None:
            self._handle = h5py.File(self.path, "r")
        return self._handle

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        class_name, sample_name = self.samples[index]
        points = np.asarray(self._open()[class_name][sample_name][()], dtype=np.float32)

        if self.fixed_points is not None:
            item_seed = None if self.seed is None else self.seed + index
            points = sample_fixed_points(
                points,
                self.fixed_points,
                rng=np.random.default_rng(item_seed),
            )
        if self.normalization == "unit_radius":
            points = normalize_unit_radius(points)
        elif self.normalization == "zscore":
            points = normalize_zscore(points)

        return torch.as_tensor(points, dtype=self.dtype), torch.tensor(
            self.labels[index], dtype=torch.int64
        )

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __del__(self) -> None:
        self.close()
