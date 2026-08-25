"""Measure how detector slicing/NMS choices affect final identity recognition."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from constellid.data.preprocessing import normalize_unit_radius, sample_fixed_points
from constellid.detection.detector import (
    PointDetector,
    boxes_to_points,
    postprocess_detections,
)
from constellid.training.checkpoint import load_backbone_checkpoint
from experiments.evaluation.metrics import (
    pair_scores,
    rank1_accuracy,
    stratified_folds,
    verification_summary,
)
from tools.detection.tune_pipeline import ImageRecord, evaluate


def load_labelme_boxes(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    boxes = []
    for shape in payload.get("shapes", []):
        points = np.asarray(shape["points"], dtype=np.float32)
        lower, upper = points.min(axis=0), points.max(axis=0)
        boxes.append([lower[0], lower[1], upper[0], upper[1]])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def identity_from_name(path: Path, pattern: re.Pattern[str]) -> str:
    match = pattern.search(path.stem)
    if match is None:
        raise ValueError(f"cannot parse identity from {path.name}")
    return match.group(1)


def candidate_cache_path(cache: Path, variant: str, image: Path) -> Path:
    return cache / variant / f"{image.stem}.npy"


def collect_with_cache(
    detector: PointDetector,
    image: Path,
    *,
    cache: Path,
    variant: str,
) -> np.ndarray:
    destination = candidate_cache_path(cache, variant, image)
    if destination.is_file():
        return np.load(destination)
    boxes = detector.collect_candidates(image)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, boxes)
    return boxes


def embed_points(
    model: torch.nn.Module,
    point_sets: list[np.ndarray],
    *,
    point_count: int,
    device: torch.device,
) -> np.ndarray:
    prepared = []
    for index, points in enumerate(point_sets):
        selected = sample_fixed_points(
            points,
            point_count,
            rng=np.random.default_rng(42 + index),
        )
        prepared.append(normalize_unit_radius(selected))
    tensor = torch.as_tensor(np.stack(prepared), dtype=torch.float32, device=device)
    with torch.inference_mode():
        embeddings, _norms = model(tensor)
    return embeddings.cpu().numpy()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--detector",
        type=Path,
        default=Path(".local/models/point_detector/end2end.onnx"),
    )
    parser.add_argument("--identity-regex", default=r"^([^-_]+)")
    parser.add_argument("--point-count", type=int, default=120)
    parser.add_argument("--cache", type=Path, default=Path(".local/cache/detection_linkage"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/paper/detection/identity_linkage_metrics.json"),
    )
    parser.add_argument("--limit", type=int, default=0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    images = sorted(
        path
        for path in args.images.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        and path.with_suffix(".json").is_file()
    )
    if args.limit:
        images = images[: args.limit]
    pattern = re.compile(args.identity_regex)
    identities = [identity_from_name(path, pattern) for path in images]
    identity_names = sorted(set(identities))
    identity_to_label = {name: index for index, name in enumerate(identity_names)}
    labels = np.asarray([identity_to_label[name] for name in identities])
    minimum_samples = min(np.bincount(labels))
    if minimum_samples < 2:
        raise ValueError("every identity requires at least two annotated images")
    folds = stratified_folds(labels, n_splits=min(5, minimum_samples), seed=42)

    ground_truth = [load_labelme_boxes(path.with_suffix(".json")) for path in images]
    records = [
        ImageRecord(index, path, boxes)
        for index, (path, boxes) in enumerate(zip(images, ground_truth))
    ]
    sliced_detector = PointDetector(
        args.detector,
        device="cpu",
        minimum_image_dimension=3072,
        slice_height=800,
        slice_width=1330,
        overlap_ratio=0.2,
        include_full_image=True,
        slice_batch_size=4,
    )
    full_image_detector = PointDetector(
        args.detector,
        device="cpu",
        minimum_image_dimension=3072,
        slice_height=100000,
        slice_width=100000,
        overlap_ratio=0.0,
        include_full_image=False,
        slice_batch_size=1,
    )
    sliced_candidates = [
        collect_with_cache(
            sliced_detector,
            image,
            cache=args.cache,
            variant="sliced",
        )
        for image in images
    ]
    full_candidates = [
        collect_with_cache(
            full_image_detector,
            image,
            cache=args.cache,
            variant="full_image",
        )
        for image in images
    ]
    variants = {
        "ground_truth": [
            np.column_stack((boxes, np.ones(len(boxes), dtype=np.float32)))
            for boxes in ground_truth
        ],
        "full_image": [
            postprocess_detections(
                boxes,
                score_threshold=0.4,
                iou_threshold=0.08,
                center_distance_threshold=0.5,
            )
            for boxes in full_candidates
        ],
        "baseline_slicing_nms": [
            postprocess_detections(
                boxes,
                score_threshold=0.3,
                iou_threshold=0.1,
                center_distance_threshold=0.0,
            )
            for boxes in sliced_candidates
        ],
        "selected_slicing_nms": [
            postprocess_detections(
                boxes,
                score_threshold=0.4,
                iou_threshold=0.08,
                center_distance_threshold=0.5,
            )
            for boxes in sliced_candidates
        ],
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_backbone_checkpoint(args.checkpoint).to(device).eval()
    results = {}
    for name, predictions in variants.items():
        valid = np.asarray([len(boxes) > 0 for boxes in predictions])
        point_sets = [boxes_to_points(boxes) for boxes in predictions if len(boxes)]
        embeddings = embed_points(
            model,
            point_sets,
            point_count=args.point_count,
            device=device,
        )
        valid_labels = labels[valid]
        valid_folds = folds[valid]
        rank1, by_fold = rank1_accuracy(embeddings, valid_labels, valid_folds)
        genuine, impostor = pair_scores(embeddings, valid_labels, seed=42)
        result = {
            "images": int(valid.sum()),
            "failed_images": int((~valid).sum()),
            "mean_point_count": float(
                np.mean([len(boxes) for boxes in predictions])
            ),
            "rank1": rank1,
            "rank1_by_fold": by_fold,
            **verification_summary(genuine, impostor),
        }
        if name != "ground_truth":
            result["detection"] = evaluate(predictions, records)
        results[name] = result
        print(json.dumps({name: result}), flush=True)

    payload = {
        "images": str(args.images),
        "checkpoint": str(args.checkpoint),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
