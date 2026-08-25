"""Shared preprocessing for two-dimensional point constellations."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _as_points(points: ArrayLike) -> NDArray[np.floating]:
    array = np.asarray(points)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {array.shape}")
    if array.shape[0] == 0:
        raise ValueError("points must contain at least one point")
    if not np.issubdtype(array.dtype, np.floating):
        array = array.astype(np.float32)
    return array


def sample_fixed_points(
    points: ArrayLike,
    count: int,
    *,
    rng: np.random.Generator | None = None,
) -> NDArray[np.floating]:
    """Return exactly ``count`` points using the manuscript protocol.

    Short inputs retain every original point and sample only the missing points
    with replacement. Long inputs use dynamic rectangular sampling to suppress
    peripheral detector noise.
    """

    array = _as_points(points)
    if count <= 0:
        raise ValueError("count must be positive")

    generator = rng if rng is not None else np.random.default_rng()
    if len(array) < count:
        extra = generator.choice(len(array), count - len(array), replace=True)
        return np.concatenate((array, array[extra]), axis=0)

    return dynamic_rectangular_sample(array, count, rng=generator)


def dynamic_rectangular_sample(
    points: ArrayLike,
    count: int,
    *,
    width_ratio: float = 4.0,
    height_ratio: float = 3.0,
    center_jitter: float = 0.0,
    rng: np.random.Generator | None = None,
) -> NDArray[np.floating]:
    """Select the smallest center-aligned 4:3 rectangle containing ``count`` points."""

    array = _as_points(points)
    if count <= 0:
        raise ValueError("count must be positive")
    if len(array) < count:
        raise ValueError(f"cannot sample {count} points from {len(array)}")
    if width_ratio <= 0 or height_ratio <= 0:
        raise ValueError("rectangle ratios must be positive")
    if center_jitter < 0:
        raise ValueError("center_jitter must be non-negative")

    generator = rng if rng is not None else np.random.default_rng()
    center = array.mean(axis=0)
    if center_jitter:
        center = center + generator.uniform(-center_jitter, center_jitter, size=2)
    absolute_offsets = np.abs(array - center)
    required_scale = np.maximum(
        2 * absolute_offsets[:, 0] / width_ratio,
        2 * absolute_offsets[:, 1] / height_ratio,
    )
    boundary_scale = np.partition(required_scale, count - 1)[count - 1]
    tolerance = np.finfo(np.float32).eps * 8
    candidates = np.flatnonzero(required_scale <= boundary_scale + tolerance)
    selected = generator.choice(candidates, count, replace=False)
    return array[selected]


def normalize_zscore(
    points: ArrayLike,
    *,
    epsilon: float = 1e-8,
) -> NDArray[np.floating]:
    """Normalize every coordinate dimension to zero mean and unit variance."""

    array = _as_points(points)
    return (array - array.mean(axis=0)) / (array.std(axis=0) + epsilon)


def normalize_unit_radius(
    points: ArrayLike,
    *,
    epsilon: float = 1e-8,
) -> NDArray[np.floating]:
    """Center points and scale the farthest point to unit radius."""

    array = _as_points(points)
    centered = array - array.mean(axis=0)
    radius = np.sqrt(np.sum(centered**2, axis=1)).max()
    scale = radius if radius > epsilon else 1.0
    return centered / scale
