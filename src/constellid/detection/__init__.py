"""Image detection adapters."""

from constellid.detection.detector import (
    OnnxDetectorBackend,
    PointDetector,
    non_maximum_suppression,
    postprocess_detections,
)

__all__ = [
    "OnnxDetectorBackend",
    "PointDetector",
    "non_maximum_suppression",
    "postprocess_detections",
]
