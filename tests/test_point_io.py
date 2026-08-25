from pathlib import Path

import numpy as np

from constellid.data.io import load_point_file, save_point_file


def test_load_point_file_accepts_header(tmp_path: Path) -> None:
    path = tmp_path / "points.txt"
    path.write_text("x y\n1 2\n3 4\n", encoding="utf-8")

    np.testing.assert_array_equal(load_point_file(path), [[1, 2], [3, 4]])


def test_point_file_roundtrip_without_header(tmp_path: Path) -> None:
    path = tmp_path / "points.txt"
    points = np.array([[1.25, 2.5], [3.75, 4.0]], dtype=np.float32)

    save_point_file(path, points)

    np.testing.assert_allclose(load_point_file(path), points)
