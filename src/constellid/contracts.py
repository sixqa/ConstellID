"""Data contracts shared by detection and point-set modeling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class DetectionResult:
    """Detected feature boxes and their center-point constellation."""

    boxes: NDArray[np.float32]
    points: NDArray[np.float32]
    source: Path | None = None

    def __post_init__(self) -> None:
        if self.boxes.ndim != 2 or self.boxes.shape[1] != 5:
            raise ValueError(f"boxes must have shape (N, 5), got {self.boxes.shape}")
        if self.points.ndim != 2 or self.points.shape[1] != 2:
            raise ValueError(f"points must have shape (N, 2), got {self.points.shape}")
        if len(self.boxes) != len(self.points):
            raise ValueError("boxes and points must contain the same number of detections")
