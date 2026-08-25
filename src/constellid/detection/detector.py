"""Point-feature detection using portable ONNX Runtime inference."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from constellid.contracts import DetectionResult
from constellid.detection.slicing import slice_image


class DetectorBackend(Protocol):
    def __call__(self, image: NDArray[np.generic]): ...


class OnnxDetectorBackend:
    """Run the exported detector with the original MMDetection image contract."""

    input_size = (640, 640)
    mean = np.asarray([103.53, 116.28, 123.675], dtype=np.float32)
    std = np.asarray([57.375, 57.12, 58.395], dtype=np.float32)

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        session=None,
    ) -> None:
        self.model_path = Path(model_path)
        if session is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(self.model_path)
            try:
                import onnxruntime as ort
            except ModuleNotFoundError as error:
                raise RuntimeError(
                    "point detection requires onnxruntime; install the deployment extra"
                ) from error

            normalized_device = device.lower()
            available = ort.get_available_providers()
            if normalized_device in {"cuda", "gpu"}:
                if "CUDAExecutionProvider" not in available:
                    raise RuntimeError(
                        "CUDAExecutionProvider is unavailable; use device='cpu' "
                        "or install onnxruntime-gpu"
                    )
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            elif normalized_device == "cpu":
                providers = ["CPUExecutionProvider"]
            else:
                raise ValueError("device must be 'cpu', 'cuda', or 'gpu'")
            session = ort.InferenceSession(str(self.model_path), providers=providers)

        self.session = session
        inputs = session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f"detector ONNX must have one input, found {len(inputs)}")
        self.input_name = inputs[0].name
        self.output_names = [output.name for output in session.get_outputs()]
        if "dets" not in self.output_names or "labels" not in self.output_names:
            raise ValueError(
                f"detector ONNX must expose 'dets' and 'labels' outputs, found {self.output_names}"
            )

    def preprocess(
        self,
        image: NDArray[np.generic],
    ) -> tuple[NDArray[np.float32], float]:
        """Resize with preserved aspect ratio, bottom-right pad, and normalize BGR."""

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"expected BGR image with shape (H, W, 3), got {image.shape}")
        import cv2

        height, width = image.shape[:2]
        target_height, target_width = self.input_size
        scale = min(target_width / width, target_height / height)
        resized_width = max(1, int(width * scale + 0.5))
        resized_height = max(1, int(height * scale + 0.5))
        resized = cv2.resize(
            image,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR,
        )
        padded = np.full(
            (target_height, target_width, 3),
            114,
            dtype=np.float32,
        )
        padded[:resized_height, :resized_width] = resized
        normalized = (padded - self.mean) / self.std
        tensor = np.transpose(normalized, (2, 0, 1))[None]
        return np.ascontiguousarray(tensor, dtype=np.float32), scale

    def __call__(
        self,
        image: NDArray[np.generic],
    ) -> tuple[NDArray[np.float32], NDArray[np.int64], None]:
        return self.predict_batch([image])[0]

    def predict_batch(
        self,
        images: list[NDArray[np.generic]],
    ) -> list[tuple[NDArray[np.float32], NDArray[np.int64], None]]:
        """Run equally shaped slices in one ONNX call when the model supports batching."""

        if not images:
            return []
        prepared = [self.preprocess(image) for image in images]
        tensor = np.concatenate([item[0] for item in prepared], axis=0)
        values = self.session.run(self.output_names, {self.input_name: tensor})
        outputs = dict(zip(self.output_names, values))
        detections = np.asarray(outputs["dets"])
        labels = np.asarray(outputs["labels"])
        if detections.ndim == 2:
            detections = detections[None]
        if labels.ndim == 1:
            labels = labels[None]
        if detections.ndim != 3 or detections.shape[0] != len(images):
            raise ValueError(f"unexpected dets output shape: {detections.shape}")
        if labels.ndim != 2 or labels.shape[:2] != detections.shape[:2]:
            raise ValueError(f"unexpected labels output shape: {labels.shape}")

        results = []
        for image, (_, scale), image_detections, image_labels in zip(
            images,
            prepared,
            detections,
            labels,
        ):
            parsed = image_detections[:, :5].astype(np.float32, copy=True)
            parsed[:, :4] /= scale
            height, width = image.shape[:2]
            parsed[:, [0, 2]] = np.clip(parsed[:, [0, 2]], 0, width)
            parsed[:, [1, 3]] = np.clip(parsed[:, [1, 3]], 0, height)
            valid = (
                np.isfinite(parsed).all(axis=1)
                & (parsed[:, 4] > 0)
                & (parsed[:, 2] > parsed[:, 0])
                & (parsed[:, 3] > parsed[:, 1])
            )
            results.append(
                (
                    parsed[valid],
                    image_labels[valid].astype(np.int64, copy=False),
                    None,
                )
            )
        return results


def non_maximum_suppression(
    boxes: NDArray[np.floating],
    scores: NDArray[np.floating],
    iou_threshold: float = 0.5,
    *,
    center_distance_threshold: float = 0.0,
    maximum_detections: int = 0,
) -> list[int]:
    """Point-aware NMS returning original indices in descending score order.

    In addition to IoU, duplicate point detections can be suppressed when their
    center distance is smaller than a fraction of their mean box diagonal.
    """

    boxes = np.asarray(boxes)
    scores = np.asarray(scores)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"boxes must have shape (N, 4), got {boxes.shape}")
    if scores.ndim != 1 or len(scores) != len(boxes):
        raise ValueError("scores must have shape (N,)")
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be in [0, 1]")
    if center_distance_threshold < 0:
        raise ValueError("center_distance_threshold must be non-negative")
    if maximum_detections < 0:
        raise ValueError("maximum_detections must be non-negative")

    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if maximum_detections and len(keep) >= maximum_detections:
            break
        remaining = order[1:]
        if not remaining.size:
            break

        x1 = np.maximum(boxes[current, 0], boxes[remaining, 0])
        y1 = np.maximum(boxes[current, 1], boxes[remaining, 1])
        x2 = np.minimum(boxes[current, 2], boxes[remaining, 2])
        y2 = np.minimum(boxes[current, 3], boxes[remaining, 3])
        intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        current_area = max(
            0.0,
            (boxes[current, 2] - boxes[current, 0]) * (boxes[current, 3] - boxes[current, 1]),
        )
        remaining_area = np.maximum(
            0.0,
            (boxes[remaining, 2] - boxes[remaining, 0])
            * (boxes[remaining, 3] - boxes[remaining, 1]),
        )
        union = current_area + remaining_area - intersection
        iou = np.divide(
            intersection,
            union,
            out=np.zeros_like(intersection, dtype=np.float64),
            where=union > 0,
        )
        duplicate = iou > iou_threshold
        if center_distance_threshold > 0:
            current_center = (boxes[current, :2] + boxes[current, 2:]) / 2
            remaining_centers = (boxes[remaining, :2] + boxes[remaining, 2:]) / 2
            distance = np.linalg.norm(remaining_centers - current_center, axis=1)
            current_diagonal = np.linalg.norm(boxes[current, 2:] - boxes[current, :2])
            remaining_diagonal = np.linalg.norm(
                boxes[remaining, 2:] - boxes[remaining, :2],
                axis=1,
            )
            scale = (current_diagonal + remaining_diagonal) / 2
            duplicate |= distance <= center_distance_threshold * scale
        order = remaining[~duplicate]
    return keep


def _filter_internal_slice_edges(
    boxes: NDArray[np.floating],
    *,
    offset_x: int,
    offset_y: int,
    slice_width: int,
    slice_height: int,
    image_width: int,
    image_height: int,
    margin_ratio: float,
) -> NDArray[np.bool_]:
    """Reject centers near artificial slice edges while retaining image boundaries."""

    if not 0 <= margin_ratio < 0.5:
        raise ValueError("edge margin ratio must be in [0, 0.5)")
    if not len(boxes) or margin_ratio == 0:
        return np.ones(len(boxes), dtype=bool)
    centers = (boxes[:, :2] + boxes[:, 2:4]) / 2
    margin_x = slice_width * margin_ratio
    margin_y = slice_height * margin_ratio
    keep = np.ones(len(boxes), dtype=bool)
    if offset_x > 0:
        keep &= centers[:, 0] >= margin_x
    if offset_x + slice_width < image_width:
        keep &= centers[:, 0] <= slice_width - margin_x
    if offset_y > 0:
        keep &= centers[:, 1] >= margin_y
    if offset_y + slice_height < image_height:
        keep &= centers[:, 1] <= slice_height - margin_y
    return keep


def _predict_slices(
    detector: DetectorBackend,
    images: list[NDArray[np.generic]],
    batch_size: int,
):
    if batch_size <= 0:
        raise ValueError("slice_batch_size must be positive")
    batched_predict = getattr(detector, "predict_batch", None)
    if batch_size == 1 or batched_predict is None:
        return [detector(image) for image in images]
    results = []
    for start in range(0, len(images), batch_size):
        results.extend(batched_predict(images[start : start + batch_size]))
    return results


def slice_detection(
    image: NDArray[np.generic],
    detector: DetectorBackend,
    *,
    slice_height: int = 800,
    slice_width: int = 1330,
    overlap_ratio: float = 0.2,
    score_threshold: float = 0.4,
    include_full_image: bool = True,
    slice_batch_size: int = 4,
    edge_margin_ratio: float = 0.0,
) -> NDArray[np.float32]:
    """Run a backend over overlapping slices and map boxes to image coordinates."""

    sliced = slice_image(
        image,
        slice_height=slice_height,
        slice_width=slice_width,
        overlap_height_ratio=overlap_ratio,
        overlap_width_ratio=overlap_ratio,
    )
    if not 0 <= score_threshold <= 1:
        raise ValueError("score_threshold must be in [0, 1]")
    image_height, image_width = image.shape[:2]
    detections: list[NDArray[np.float32]] = []
    predictions = _predict_slices(detector, sliced.images, slice_batch_size)
    for slice_array, (offset_x, offset_y), prediction in zip(
        sliced.images,
        sliced.starting_pixels,
        predictions,
    ):
        boxes = np.asarray(prediction[0])
        keep = boxes[:, 4] > score_threshold
        keep &= _filter_internal_slice_edges(
            boxes,
            offset_x=offset_x,
            offset_y=offset_y,
            slice_width=slice_array.shape[1],
            slice_height=slice_array.shape[0],
            image_width=image_width,
            image_height=image_height,
            margin_ratio=edge_margin_ratio,
        )
        selected = boxes[keep].astype(np.float32, copy=True)
        if len(selected):
            selected[:, [0, 2]] += offset_x
            selected[:, [1, 3]] += offset_y
            detections.append(selected)

    if include_full_image:
        boxes, _, _ = detector(image)
        selected = np.asarray(boxes)[np.asarray(boxes)[:, 4] > score_threshold]
        if len(selected):
            detections.append(selected.astype(np.float32, copy=False))
    if not detections:
        return np.empty((0, 5), dtype=np.float32)
    return np.concatenate(detections, axis=0)


def postprocess_detections(
    detections: NDArray[np.floating],
    *,
    score_threshold: float,
    iou_threshold: float,
    center_distance_threshold: float = 0.0,
    maximum_detections: int = 0,
) -> NDArray[np.float32]:
    """Apply the tunable outer confidence filter and cross-slice suppression."""

    detections = np.asarray(detections)
    if detections.ndim != 2 or detections.shape[1] != 5:
        raise ValueError(f"detections must have shape (N, 5), got {detections.shape}")
    if not 0 <= score_threshold <= 1:
        raise ValueError("score_threshold must be in [0, 1]")
    selected = detections[detections[:, 4] > score_threshold]
    if not len(selected):
        return np.empty((0, 5), dtype=np.float32)
    keep = non_maximum_suppression(
        selected[:, :4],
        selected[:, 4],
        iou_threshold,
        center_distance_threshold=center_distance_threshold,
        maximum_detections=maximum_detections,
    )
    return selected[keep].astype(np.float32, copy=False)


def boxes_to_points(boxes: NDArray[np.floating]) -> NDArray[np.float32]:
    boxes = np.asarray(boxes)
    if boxes.ndim != 2 or boxes.shape[1] != 5:
        raise ValueError(f"boxes must have shape (N, 5), got {boxes.shape}")
    if not len(boxes):
        return np.empty((0, 2), dtype=np.float32)
    return np.column_stack(
        ((boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2)
    ).astype(np.float32)


class PointDetector:
    """Detect the micro-morphological points used by ConstellID."""

    def __init__(
        self,
        model_path: str | Path = ".local/models/point_detector/end2end.onnx",
        *,
        device: str = "cpu",
        score_threshold: float = 0.4,
        iou_threshold: float = 0.08,
        minimum_image_dimension: int = 3072,
        slice_height: int = 800,
        slice_width: int = 1330,
        overlap_ratio: float = 0.2,
        include_full_image: bool = True,
        slice_batch_size: int = 4,
        edge_margin_ratio: float = 0.0,
        center_distance_threshold: float = 0.5,
        maximum_detections: int = 0,
        backend: DetectorBackend | None = None,
    ) -> None:
        if not 0 <= score_threshold <= 1:
            raise ValueError("score_threshold must be in [0, 1]")
        if not 0 <= iou_threshold <= 1:
            raise ValueError("iou_threshold must be in [0, 1]")
        if minimum_image_dimension < 0:
            raise ValueError("minimum_image_dimension must be non-negative")
        if slice_height <= 0 or slice_width <= 0:
            raise ValueError("slice dimensions must be positive")
        if not 0 <= overlap_ratio < 1:
            raise ValueError("overlap_ratio must be in [0, 1)")
        if slice_batch_size <= 0:
            raise ValueError("slice_batch_size must be positive")
        if not 0 <= edge_margin_ratio < 0.5:
            raise ValueError("edge_margin_ratio must be in [0, 0.5)")
        if center_distance_threshold < 0:
            raise ValueError("center_distance_threshold must be non-negative")
        if maximum_detections < 0:
            raise ValueError("maximum_detections must be non-negative")
        if backend is None:
            backend = OnnxDetectorBackend(model_path, device=device)
        self.backend = backend
        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold
        self.minimum_image_dimension = minimum_image_dimension
        self.slice_height = slice_height
        self.slice_width = slice_width
        self.overlap_ratio = overlap_ratio
        self.include_full_image = include_full_image
        self.slice_batch_size = slice_batch_size
        self.edge_margin_ratio = edge_margin_ratio
        self.center_distance_threshold = center_distance_threshold
        self.maximum_detections = maximum_detections

    def _upscale_image(self, image: NDArray[np.generic]) -> tuple[NDArray[np.generic], float]:
        height, width = image.shape[:2]
        minimum_dimension = min(height, width)
        if minimum_dimension >= self.minimum_image_dimension:
            return image, 1.0

        import cv2

        scale = self.minimum_image_dimension / minimum_dimension
        resized = cv2.resize(
            image,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_LANCZOS4,
        )
        return resized, scale

    @staticmethod
    def _load_image(image) -> tuple[NDArray[np.generic], Path | None]:
        import cv2

        source = Path(image) if isinstance(image, (str, Path)) else None
        if source is not None:
            loaded = cv2.imread(str(source))
            if loaded is None:
                raise ValueError(f"unable to read image: {source}")
            image = loaded
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a path or numpy array")
        return image, source

    def collect_candidates(self, image) -> NDArray[np.float32]:
        """Collect low-threshold slice and full-image candidates in source coordinates."""

        image, _ = self._load_image(image)
        resized, scale = self._upscale_image(image)
        boxes = slice_detection(
            resized,
            self.backend,
            slice_height=self.slice_height,
            slice_width=self.slice_width,
            overlap_ratio=self.overlap_ratio,
            score_threshold=0.0,
            include_full_image=self.include_full_image,
            slice_batch_size=self.slice_batch_size,
            edge_margin_ratio=self.edge_margin_ratio,
        )
        if len(boxes):
            boxes[:, :4] /= scale
        return boxes.astype(np.float32, copy=False)

    def detect_result(self, image) -> DetectionResult:
        loaded, source = self._load_image(image)
        boxes = postprocess_detections(
            self.collect_candidates(loaded),
            score_threshold=self.score_threshold,
            iou_threshold=self.iou_threshold,
            center_distance_threshold=self.center_distance_threshold,
            maximum_detections=self.maximum_detections,
        )
        return DetectionResult(boxes=boxes, points=boxes_to_points(boxes), source=source)

    def detect(self, image) -> NDArray[np.float32]:
        """Compatibility API returning only bounding boxes."""

        return self.detect_result(image).boxes

    def bbox_to_points(self, boxes) -> NDArray[np.float32]:
        return boxes_to_points(np.asarray(boxes))


# Backwards-compatible function name.
fast_nms = non_maximum_suppression
