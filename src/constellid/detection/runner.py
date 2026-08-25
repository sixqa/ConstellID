"""File-oriented point-detection workflow."""

from __future__ import annotations

import json
from pathlib import Path

from constellid.config import DetectionConfig
from constellid.data.io import save_point_file
from constellid.detection.detector import PointDetector


def run_detection(
    config: DetectionConfig,
    image_path: str | Path,
    output_dir: str | Path,
) -> dict[str, object]:
    """Detect feature points and write a stable interchange representation."""

    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = PointDetector(
        config.model_path,
        device=config.device,
        score_threshold=config.score_threshold,
        iou_threshold=config.iou_threshold,
        minimum_image_dimension=config.minimum_image_dimension,
        slice_height=config.slice_height,
        slice_width=config.slice_width,
        overlap_ratio=config.overlap_ratio,
        include_full_image=config.include_full_image,
        slice_batch_size=config.slice_batch_size,
        edge_margin_ratio=config.edge_margin_ratio,
        center_distance_threshold=config.center_distance_threshold,
        maximum_detections=config.maximum_detections,
    )
    result = detector.detect_result(image_path)
    points_path = output_dir / f"{image_path.stem}.points.txt"
    detections_path = output_dir / f"{image_path.stem}.detections.json"
    save_point_file(points_path, result.points)
    payload = {
        "source": str(image_path),
        "point_count": len(result.points),
        "points_file": str(points_path),
        "detections": [
            {
                "box": [float(value) for value in box[:4]],
                "score": float(box[4]),
            }
            for box in result.boxes
        ],
    }
    detections_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
