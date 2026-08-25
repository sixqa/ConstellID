import numpy as np
import pytest

from constellid.data.preprocessing import (
    dynamic_rectangular_sample,
    normalize_unit_radius,
    normalize_zscore,
    sample_fixed_points,
)


def test_sample_fixed_points_is_reproducible() -> None:
    points = np.arange(10, dtype=np.float32).reshape(5, 2)

    first = sample_fixed_points(points, 8, rng=np.random.default_rng(42))
    second = sample_fixed_points(points, 8, rng=np.random.default_rng(42))

    assert first.shape == (8, 2)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[:5], points)


def test_dynamic_rectangular_sample_prefers_core_points() -> None:
    core = np.asarray([[x, y] for x in range(5) for y in range(5)], dtype=np.float32)
    outliers = np.asarray([[100, 100], [-100, -100]], dtype=np.float32)
    sampled = dynamic_rectangular_sample(
        np.concatenate([core, outliers]),
        20,
        center_jitter=0,
        rng=np.random.default_rng(42),
    )
    assert np.max(np.abs(sampled)) < 100


def test_zscore_normalization() -> None:
    points = np.array([[1.0, 3.0], [2.0, 6.0], [3.0, 9.0]], dtype=np.float32)

    normalized = normalize_zscore(points)

    np.testing.assert_allclose(normalized.mean(axis=0), 0.0, atol=1e-6)
    np.testing.assert_allclose(normalized.std(axis=0), 1.0, atol=1e-6)


def test_unit_radius_normalization_handles_degenerate_cloud() -> None:
    points = np.ones((4, 2), dtype=np.float32)

    normalized = normalize_unit_radius(points)

    np.testing.assert_array_equal(normalized, np.zeros_like(points))


def test_preprocessing_rejects_invalid_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        normalize_zscore(np.ones((3, 3), dtype=np.float32))
