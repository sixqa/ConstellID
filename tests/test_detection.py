import numpy as np

from constellid.detection.detector import (
    OnnxDetectorBackend,
    PointDetector,
    boxes_to_points,
    non_maximum_suppression,
    postprocess_detections,
    slice_detection,
)
from constellid.detection.slicing import get_slice_bboxes, slice_image


def test_slice_boxes_cover_edges_without_duplicates() -> None:
    boxes = get_slice_bboxes(
        100,
        160,
        slice_height=60,
        slice_width=80,
        overlap_height_ratio=0.25,
        overlap_width_ratio=0.25,
    )

    assert len(boxes) == len({tuple(box) for box in boxes})
    assert [0, 0, 80, 60] in boxes
    assert [80, 40, 160, 100] in boxes


def test_slice_image_preserves_channel_order() -> None:
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[..., 0] = 17

    sliced = slice_image(image, slice_height=2, slice_width=2)

    assert all(np.all(part[..., 0] == 17) for part in sliced.images)
    assert all(np.all(part[..., 2] == 0) for part in sliced.images)


def test_nms_returns_original_score_order_indices() -> None:
    boxes = np.array(
        [[0, 0, 10, 10], [1, 1, 11, 11], [30, 30, 40, 40]],
        dtype=np.float32,
    )
    scores = np.array([0.8, 0.9, 0.7], dtype=np.float32)

    kept = non_maximum_suppression(boxes, scores, iou_threshold=0.5)

    assert kept == [1, 2]


def test_point_aware_nms_suppresses_low_iou_duplicate_centers() -> None:
    boxes = np.array(
        [[0, 0, 10, 10], [8, 0, 18, 10], [40, 40, 50, 50]],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)

    kept = non_maximum_suppression(
        boxes,
        scores,
        iou_threshold=0.5,
        center_distance_threshold=0.6,
    )

    assert kept == [0, 2]


def test_postprocess_filters_scores_and_limits_output() -> None:
    detections = np.array(
        [[0, 0, 10, 10, 0.9], [20, 20, 30, 30, 0.8], [40, 40, 50, 50, 0.2]],
        dtype=np.float32,
    )

    output = postprocess_detections(
        detections,
        score_threshold=0.3,
        iou_threshold=0.1,
        maximum_detections=1,
    )

    np.testing.assert_array_equal(output, detections[:1])


def test_boxes_to_points() -> None:
    boxes = np.array([[0, 2, 10, 6, 0.9]], dtype=np.float32)
    np.testing.assert_array_equal(boxes_to_points(boxes), [[5, 4]])


class _FakeBackend:
    def __call__(self, image):
        height, width = image.shape[:2]
        boxes = np.array([[0, 0, width, height, 0.9]], dtype=np.float32)
        return boxes, np.array([0]), None


class _BoundaryBackend:
    def __call__(self, image):
        height, width = image.shape[:2]
        boxes = np.array(
            [
                [width - 6, 10, width, 20, 0.9],
                [width / 2 - 5, 10, width / 2 + 5, 20, 0.8],
            ],
            dtype=np.float32,
        )
        return boxes, np.array([0, 0]), None


def test_slice_detection_discards_only_internal_edge_candidates() -> None:
    detections = slice_detection(
        np.zeros((60, 140, 3), dtype=np.uint8),
        _BoundaryBackend(),
        slice_height=60,
        slice_width=80,
        overlap_ratio=0.25,
        include_full_image=False,
        edge_margin_ratio=0.1,
    )

    assert len(detections) == 3


class _TensorSpec:
    def __init__(self, name):
        self.name = name


class _FakeOnnxSession:
    def __init__(self):
        self.feed = None

    def get_inputs(self):
        return [_TensorSpec("input")]

    def get_outputs(self):
        return [_TensorSpec("dets"), _TensorSpec("labels")]

    def run(self, output_names, feed):
        self.feed = feed
        assert output_names == ["dets", "labels"]
        batch_size = feed["input"].shape[0]
        return [
            np.tile(
                np.array(
                    [[[10, 20, 30, 40, 0.8], [0, 0, 0, 0, 0.0]]],
                    dtype=np.float32,
                ),
                (batch_size, 1, 1),
            ),
            np.tile(np.array([[0, 0]], dtype=np.int64), (batch_size, 1)),
        ]


def test_onnx_backend_preprocesses_and_parses_outputs() -> None:
    session = _FakeOnnxSession()
    backend = OnnxDetectorBackend("unused.onnx", session=session)

    boxes, labels, masks = backend(np.zeros((160, 320, 3), dtype=np.uint8))

    assert session.feed["input"].shape == (1, 3, 640, 640)
    assert session.feed["input"].dtype == np.float32
    np.testing.assert_allclose(boxes, [[5, 10, 15, 20, 0.8]])
    np.testing.assert_array_equal(labels, [0])
    assert masks is None


def test_onnx_backend_batches_slices() -> None:
    session = _FakeOnnxSession()
    backend = OnnxDetectorBackend("unused.onnx", session=session)

    results = backend.predict_batch(
        [
            np.zeros((160, 320, 3), dtype=np.uint8),
            np.zeros((320, 160, 3), dtype=np.uint8),
        ]
    )

    assert session.feed["input"].shape == (2, 3, 640, 640)
    assert len(results) == 2
    np.testing.assert_allclose(results[0][0], [[5, 10, 15, 20, 0.8]])
    np.testing.assert_allclose(results[1][0], [[5, 10, 15, 20, 0.8]])


def test_detector_supports_injected_backend() -> None:
    detector = PointDetector(
        backend=_FakeBackend(),
        minimum_image_dimension=8,
        iou_threshold=0.1,
    )

    result = detector.detect_result(np.zeros((8, 8, 3), dtype=np.uint8))

    assert result.boxes.shape == (1, 5)
    np.testing.assert_array_equal(result.points, [[4, 4]])
