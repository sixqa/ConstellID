"""Tune slicing and cross-slice suppression on a COCO validation set."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from constellid.detection.detector import PointDetector, postprocess_detections


@dataclass(frozen=True)
class ImageRecord:
    image_id: int
    path: Path
    ground_truth: np.ndarray


@dataclass(frozen=True)
class SearchResult:
    slice_width: int
    slice_height: int
    overlap_ratio: float
    minimum_image_dimension: int
    score_threshold: float
    iou_threshold: float
    center_distance_threshold: float
    precision: float
    recall: float
    f1: float
    ap50: float
    count_mae: float
    center_error: float
    true_positives: int
    false_positives: int
    false_negatives: int


def _float_list(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def _int_list(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def _slice_sizes(value: str) -> list[tuple[int, int]]:
    sizes = []
    for item in value.split(","):
        width, height = item.lower().split("x", maxsplit=1)
        sizes.append((int(width), int(height)))
    return sizes


def load_coco(annotation: Path, images_dir: Path, limit: int = 0) -> list[ImageRecord]:
    payload = json.loads(annotation.read_text(encoding="utf-8"))
    ground_truth: dict[int, list[list[float]]] = {}
    for item in payload["annotations"]:
        x, y, width, height = item["bbox"]
        ground_truth.setdefault(int(item["image_id"]), []).append([x, y, x + width, y + height])
    records = []
    for item in payload["images"]:
        image_id = int(item["id"])
        path = images_dir / item["file_name"]
        if not path.is_file():
            raise FileNotFoundError(path)
        records.append(
            ImageRecord(
                image_id,
                path,
                np.asarray(ground_truth.get(image_id, []), dtype=np.float32).reshape(-1, 4),
            )
        )
    return records[:limit] if limit else records


def box_iou_matrix(boxes: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
    if not len(boxes) or not len(ground_truth):
        return np.zeros((len(boxes), len(ground_truth)), dtype=np.float64)
    top_left = np.maximum(boxes[:, None, :2], ground_truth[None, :, :2])
    bottom_right = np.minimum(boxes[:, None, 2:4], ground_truth[None, :, 2:4])
    intersection = np.prod(np.maximum(0.0, bottom_right - top_left), axis=2)
    box_area = np.prod(np.maximum(0.0, boxes[:, 2:4] - boxes[:, :2]), axis=1)
    truth_area = np.prod(
        np.maximum(0.0, ground_truth[:, 2:4] - ground_truth[:, :2]),
        axis=1,
    )
    union = box_area[:, None] + truth_area[None, :] - intersection
    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0,
    )


def evaluate(
    predictions: list[np.ndarray],
    records: list[ImageRecord],
    *,
    match_iou: float = 0.5,
) -> dict[str, float | int]:
    decisions: list[tuple[float, bool]] = []
    center_errors = []
    false_negatives = 0
    count_errors = []
    for boxes, record in zip(predictions, records):
        order = np.argsort(-boxes[:, 4], kind="stable") if len(boxes) else np.asarray([], int)
        boxes = boxes[order]
        ious = box_iou_matrix(boxes[:, :4], record.ground_truth)
        matched: set[int] = set()
        for prediction_index, box in enumerate(boxes):
            available = [index for index in range(len(record.ground_truth)) if index not in matched]
            if not available:
                decisions.append((float(box[4]), False))
                continue
            available_ious = ious[prediction_index, available]
            best_position = int(np.argmax(available_ious))
            truth_index = available[best_position]
            is_match = available_ious[best_position] >= match_iou
            decisions.append((float(box[4]), bool(is_match)))
            if is_match:
                matched.add(truth_index)
                prediction_center = (box[:2] + box[2:4]) / 2
                truth = record.ground_truth[truth_index]
                truth_center = (truth[:2] + truth[2:4]) / 2
                center_errors.append(float(np.linalg.norm(prediction_center - truth_center)))
        false_negatives += len(record.ground_truth) - len(matched)
        count_errors.append(abs(len(boxes) - len(record.ground_truth)))

    decisions.sort(key=lambda item: item[0], reverse=True)
    true_flags = np.asarray([item[1] for item in decisions], dtype=np.float64)
    false_flags = 1.0 - true_flags
    cumulative_true = np.cumsum(true_flags)
    cumulative_false = np.cumsum(false_flags)
    total_truth = sum(len(record.ground_truth) for record in records)
    precision_curve = np.divide(
        cumulative_true,
        cumulative_true + cumulative_false,
        out=np.zeros_like(cumulative_true),
        where=(cumulative_true + cumulative_false) > 0,
    )
    recall_curve = cumulative_true / max(total_truth, 1)
    recall_points = np.linspace(0, 1, 101)
    interpolated = [
        precision_curve[recall_curve >= recall].max() if np.any(recall_curve >= recall) else 0.0
        for recall in recall_points
    ]
    true_positives = int(true_flags.sum())
    false_positives = int(false_flags.sum())
    precision = true_positives / max(true_positives + false_positives, 1)
    recall = true_positives / max(total_truth, 1)
    f1 = 2 * precision * recall / max(precision + recall, np.finfo(float).eps)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ap50": float(np.mean(interpolated)),
        "count_mae": float(np.mean(count_errors)),
        "center_error": float(np.mean(center_errors)) if center_errors else float("inf"),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def collect_candidates(
    records: list[ImageRecord],
    *,
    model: Path,
    device: str,
    slice_width: int,
    slice_height: int,
    overlap_ratio: float,
    minimum_image_dimension: int,
    slice_batch_size: int,
    include_full_image: bool,
) -> list[np.ndarray]:
    detector = PointDetector(
        model,
        device=device,
        minimum_image_dimension=minimum_image_dimension,
        slice_width=slice_width,
        slice_height=slice_height,
        overlap_ratio=overlap_ratio,
        slice_batch_size=slice_batch_size,
        include_full_image=include_full_image,
    )
    candidates = []
    for index, record in enumerate(records, start=1):
        boxes = detector.collect_candidates(record.path)
        candidates.append(boxes)
        print(f"[{index}/{len(records)}] {record.path.name}: {len(boxes)} candidates")
    return candidates


def save_results(results: list[SearchResult], output: Path, objective: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    field_names = list(asdict(results[0]))
    with (output / "grid.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)
    best = max(results, key=lambda result: getattr(result, objective))
    (output / "best.json").write_text(
        json.dumps(asdict(best), indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"objective": objective, "best": asdict(best)}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(".local/models/point_detector/end2end.onnx"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/paper/detection/tuning"),
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--slice-sizes", default="1330x800")
    parser.add_argument("--overlaps", default="0.1,0.2,0.3")
    parser.add_argument("--minimum-dimensions", default="3072")
    parser.add_argument("--score-thresholds", default="0.1,0.2,0.3,0.4,0.5")
    parser.add_argument("--iou-thresholds", default="0.05,0.1,0.2,0.4,0.65")
    parser.add_argument("--center-thresholds", default="0,0.25,0.5")
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--slice-batch-size", type=int, default=4)
    parser.add_argument("--without-full-image", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--objective", choices=("f1", "ap50", "recall"), default="f1")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    records = load_coco(args.annotations, args.images, args.limit)
    results = []
    for slice_width, slice_height in _slice_sizes(args.slice_sizes):
        for overlap in _float_list(args.overlaps):
            for minimum_dimension in _int_list(args.minimum_dimensions):
                candidates = collect_candidates(
                    records,
                    model=args.model,
                    device=args.device,
                    slice_width=slice_width,
                    slice_height=slice_height,
                    overlap_ratio=overlap,
                    minimum_image_dimension=minimum_dimension,
                    slice_batch_size=args.slice_batch_size,
                    include_full_image=not args.without_full_image,
                )
                for score in _float_list(args.score_thresholds):
                    for nms_iou in _float_list(args.iou_thresholds):
                        for center_threshold in _float_list(args.center_thresholds):
                            predictions = [
                                postprocess_detections(
                                    boxes,
                                    score_threshold=score,
                                    iou_threshold=nms_iou,
                                    center_distance_threshold=center_threshold,
                                )
                                for boxes in candidates
                            ]
                            metrics = evaluate(
                                predictions,
                                records,
                                match_iou=args.match_iou,
                            )
                            results.append(
                                SearchResult(
                                    slice_width,
                                    slice_height,
                                    overlap,
                                    minimum_dimension,
                                    score,
                                    nms_iou,
                                    center_threshold,
                                    **metrics,
                                )
                            )
    save_results(results, args.output, args.objective)


if __name__ == "__main__":
    main()
