"""Point-constellation interchange readers and writers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def load_point_file(path: str | Path) -> NDArray[np.float32]:
    """Load two-column points with or without a single text header row."""

    path = Path(path)
    try:
        points = np.loadtxt(path, dtype=np.float32)
    except ValueError:
        points = np.loadtxt(path, dtype=np.float32, skiprows=1)

    points = np.asarray(points, dtype=np.float32)
    if points.ndim == 1 and points.shape[0] == 2:
        points = points.reshape(1, 2)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points):
        raise ValueError(f"{path} must contain at least one row of x/y coordinates")
    if not np.isfinite(points).all():
        raise ValueError(f"{path} contains non-finite coordinates")
    return points


def save_point_file(
    path: str | Path,
    points,
    *,
    include_header: bool = False,
) -> None:
    """Write the stable two-column point format."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "x y" if include_header else ""
    np.savetxt(path, np.asarray(points), fmt="%.6f", header=header, comments="")
