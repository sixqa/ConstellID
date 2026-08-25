# Sliced detector optimization

The detector has two post-processing stages:

1. the exported model's per-image candidate filtering and NMS;
2. outer filtering and cross-slice duplicate suppression.

The tuning tool optimizes the second stage and the slicing geometry on a
held-out COCO validation set. It runs ONNX once per slicing configuration, then
evaluates all confidence/NMS combinations from the cached in-memory candidates.

## Validation experiment

Data:

- annotations:
  `.local/data/detector_training/train_data_F1/dataset/val.json`
- 15 validation images;
- 2,674 annotated spots;
- matching criterion: IoU >= 0.5.

Slicing comparison:

| Slice size | Precision | Recall | F1 | Count MAE |
|---|---:|---:|---:|---:|
| 1000 x 667 | 0.8547 | 0.9304 | 0.8910 | 16.2 |
| 1330 x 800 | 0.8873 | 0.9274 | **0.9069** | 9.8 |
| 1600 x 960 | 0.9151 | 0.8863 | 0.9005 | **7.2** |

The original 1330 x 800 window remains the best F1 choice. Overlap ratios
0.1, 0.2, and 0.3 produced F1 values 0.9052, 0.9068, and 0.9048,
respectively, so the original 0.2 overlap also remains appropriate.

Outer post-processing:

| Configuration | Precision | Recall | F1 | AP50 | Count MAE |
|---|---:|---:|---:|---:|---:|
| Baseline: score 0.30, IoU 0.10 | 0.7487 | **0.9637** | 0.8427 | **0.9358** | 51.2 |
| Selected: score 0.40, IoU 0.08, center 0.50 | **0.8873** | 0.9274 | **0.9069** | 0.9022 | **9.8** |

The selected configuration sacrifices 3.63 percentage points of recall but
reduces false detections and point-count error substantially. This is preferable
for constellation modeling, where numerous peripheral or duplicate detections
distort point topology. The baseline configuration is stored in
`configs/detect_baseline.toml`.

## Point-aware suppression

Cross-slice duplicates can have similar centers but low IoU because a box is
truncated or regressed differently in neighboring slices. The selected NMS
therefore suppresses a lower-scoring box when either:

- its IoU exceeds the configured threshold; or
- center distance is at most `center_distance_threshold` times the mean box
  diagonal.

Setting `center_distance_threshold = 0` restores IoU-only NMS.

## Reproduce the search

```powershell
python -m tools.detection.tune_pipeline `
  --annotations .local/data/detector_training/train_data_F1/dataset/val.json `
  --images .local/data/detector_training/train_data_F1 `
  --slice-sizes "1000x667,1330x800,1600x960" `
  --overlaps "0.1,0.2,0.3" `
  --score-thresholds "0.2,0.3,0.4,0.5" `
  --iou-thresholds "0.05,0.1,0.2,0.4" `
  --center-thresholds "0,0.5" `
  --slice-batch-size 4 `
  --output outputs/paper/detection/tuning
```

The tool writes every combination to `grid.csv` and the selected configuration
to `best.json`. Final identity-level Rank-1/EER validation should still be
performed before freezing paper results.
