from pathlib import Path

import h5py
import numpy as np

from constellid.data.datasets import HDF5PointDataset


def _write_dataset(path: Path) -> None:
    with h5py.File(path, "w") as handle:
        first = handle.create_group("animal_001")
        first.create_dataset("sample_a", data=np.array([[0, 0], [1, 0], [0, 1]]))
        second = handle.create_group("animal_002")
        second.create_dataset("sample_b", data=np.array([[2, 2], [3, 2], [2, 3]]))


def test_hdf5_dataset_has_stable_labels_and_shapes(tmp_path: Path) -> None:
    path = tmp_path / "points.h5"
    _write_dataset(path)

    dataset = HDF5PointDataset(path, fixed_points=5, seed=10)
    points, label = dataset[0]

    assert len(dataset) == 2
    assert points.shape == (5, 2)
    assert label.item() == 0
    assert dataset.class_names == ["animal_001", "animal_002"]
