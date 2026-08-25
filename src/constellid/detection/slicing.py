"""Deterministic overlapping image slicing without color conversion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def get_slice_bboxes(
    image_height: int,
    image_width: int,
    slice_height: int | None = None,
    slice_width: int | None = None,
    auto_slice_resolution: bool = True,
    overlap_height_ratio: float = 0.2,
    overlap_width_ratio: float = 0.2,
) -> list[list[int]]:
    """Return unique ``[x1, y1, x2, y2]`` windows covering an image."""

    if image_height <= 0 or image_width <= 0:
        raise ValueError("image dimensions must be positive")
    if not 0 <= overlap_height_ratio < 1 or not 0 <= overlap_width_ratio < 1:
        raise ValueError("overlap ratios must be in [0, 1)")

    if slice_height is None or slice_width is None:
        if not auto_slice_resolution:
            raise ValueError("slice dimensions are required when auto slicing is disabled")
        slice_height = max(1, image_height // 2)
        slice_width = max(1, image_width // 2)
    if slice_height <= 0 or slice_width <= 0:
        raise ValueError("slice dimensions must be positive")

    slice_height = min(slice_height, image_height)
    slice_width = min(slice_width, image_width)
    y_step = max(1, slice_height - int(overlap_height_ratio * slice_height))
    x_step = max(1, slice_width - int(overlap_width_ratio * slice_width))

    y_starts = list(range(0, max(1, image_height - slice_height + 1), y_step))
    x_starts = list(range(0, max(1, image_width - slice_width + 1), x_step))
    final_y = image_height - slice_height
    final_x = image_width - slice_width
    if y_starts[-1] != final_y:
        y_starts.append(final_y)
    if x_starts[-1] != final_x:
        x_starts.append(final_x)

    return [[x, y, x + slice_width, y + slice_height] for y in y_starts for x in x_starts]


@dataclass(frozen=True)
class SlicedImage:
    image: NDArray[np.generic]
    starting_pixel: list[int]


class SliceImageResult:
    def __init__(self, original_image_size: list[int]) -> None:
        self.original_image_height = original_image_size[0]
        self.original_image_width = original_image_size[1]
        self._sliced_image_list: list[SlicedImage] = []

    def add_sliced_image(self, sliced_image: SlicedImage) -> None:
        self._sliced_image_list.append(sliced_image)

    @property
    def images(self) -> list[NDArray[np.generic]]:
        return [item.image for item in self._sliced_image_list]

    @property
    def starting_pixels(self) -> list[list[int]]:
        return [item.starting_pixel for item in self._sliced_image_list]


def _load_image(image) -> NDArray[np.generic]:
    if isinstance(image, np.ndarray):
        if image.ndim not in (2, 3):
            raise ValueError(f"image must have 2 or 3 dimensions, got {image.shape}")
        return image
    if isinstance(image, (str, Path)):
        import cv2

        loaded = cv2.imread(str(image))
        if loaded is None:
            raise ValueError(f"unable to read image: {image}")
        return loaded

    try:
        from PIL import Image
    except ModuleNotFoundError as error:
        raise TypeError("PIL input requires Pillow") from error
    if isinstance(image, Image.Image):
        return np.asarray(image)
    raise TypeError(f"unsupported image type: {type(image).__name__}")


def slice_image(
    image,
    slice_height: int | None = None,
    slice_width: int | None = None,
    overlap_height_ratio: float = 0.2,
    overlap_width_ratio: float = 0.2,
    auto_slice_resolution: bool = True,
) -> SliceImageResult:
    """Slice an image while preserving the input array's channel order."""

    array = _load_image(image)
    height, width = array.shape[:2]
    boxes = get_slice_bboxes(
        height,
        width,
        slice_height,
        slice_width,
        auto_slice_resolution,
        overlap_height_ratio,
        overlap_width_ratio,
    )
    result = SliceImageResult([height, width])
    for x1, y1, x2, y2 in boxes:
        result.add_sliced_image(SlicedImage(array[y1:y2, x1:x2], [x1, y1]))
    return result


__all__ = ["SliceImageResult", "SlicedImage", "get_slice_bboxes", "slice_image"]
