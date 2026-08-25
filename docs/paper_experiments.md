# Paper implementation

This document maps each manuscript experiment to its implementation,
configuration, and result directory.

## Model and data pipeline

| Component | Implementation |
|---|---|
| RTMDet-SOSD sliced detection and cross-slice NMS | `src/constellid/detection/` |
| Dynamic rectangular sampling and normalization | `src/constellid/data/preprocessing.py` |
| Simulated point-set generation | `tools/data/generate_synthetic.py` |
| ConstellID and EdgeGATv2Conv | `src/constellid/models/edge_gat.py` |
| AdaFace training objective | `src/constellid/models/heads.py` |
| Native PyTorch training | `src/constellid/training/` |
| ONNX export and inference | `src/constellid/inference/` |

The model input is a unit-radius-normalized point set with shape `(120, 2)`.
The output is a 128-dimensional L2-normalized embedding.

## Experiments

| Experiment | Command or module | Result directory |
|---|---|---|
| Fivefold training | `constellid train --config configs/paper/finetune_fold_*.toml` | `outputs/paper/training/` |
| Operator and component ablation | `experiments.ablations` | `outputs/paper/ablations/` |
| Simulation pretraining comparison | `experiments.ablations.pretraining` | `outputs/paper/pretraining/` |
| Rank-1 and verification | `experiments.evaluation.identification` | `outputs/paper/real_data/` |
| Longitudinal verification | `experiments.evaluation.identification --protocol longitudinal` | `outputs/paper/longitudinal/` |
| Family verification | `experiments.evaluation.identification --protocol family` | `outputs/paper/family/` |
| Detection-to-identification linkage | `experiments.evaluation.detection_to_identification` | `outputs/paper/detection/` |
| Point-set robustness | `experiments.evaluation.robustness` | `outputs/paper/robustness/` |
| Runtime and memory | `experiments.evaluation.benchmark` | `outputs/paper/efficiency/` |
| Metric-learning Grad-CAM | `experiments.evaluation.xai` | `outputs/paper/xai/` |
| ROC and DET figures | `experiments.figures.roc_det.plot_multi_det` | `outputs/paper/figures/` |

## Experimental parameters

- Main simulated pretraining uses coordinate jitter `sigma = 0.068`.
- The 1,000-identity operator experiment uses `sigma = 0.08`.
- The detector exports candidates with score threshold `0.001` and per-slice
  NMS IoU `0.65`.
- Cross-slice post-processing uses score threshold `0.40`, IoU threshold
  `0.08`, and normalized center-distance threshold `0.50`.
- The detector validation set contains 15 images and 2,674 annotated spots.
- Verification metrics use all eligible pairs. Confidence intervals are
  resampled by identity.

## Result naming

Each result directory uses descriptive names:

- `results_manifest.json` — result files, protocols, datasets, and checkpoint;
- `embeddings.npz` — embeddings and sample metadata;
- `identification_metrics.json` or `verification_metrics.json` — primary
  metrics;
- `raw_metrics.json` — individual robustness runs;
- `summary.json` and `summary.csv` — aggregated robustness results;
- `cpu_benchmark.json` and `gpu_benchmark.json` — efficiency measurements.

Temporary runs and smoke-test outputs are not paper results and do not belong
under `outputs/paper/`.
