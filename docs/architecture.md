# ConstellID Architecture

## Runtime pipeline

1. The detector converts a cephalothorax image into two-dimensional feature
   points.
2. Data preprocessing samples a fixed-size constellation and normalizes its
   geometry.
3. The EdgeGAT backbone builds dynamic KNN graphs and produces a normalized
   embedding.
4. Evaluation uses cosine KNN and verification metrics.
5. A validated checkpoint is exported to ONNX for deployment experiments.

## Package boundaries

| Package | Responsibility |
| --- | --- |
| `constellid.data` | HDF5 access, point sampling, normalization, augmentation |
| `constellid.models` | Pure PyTorch model components and metric-learning heads |
| `constellid.training` | Native PyTorch model, checkpoint I/O and training loop |
| `constellid.evaluation` | KNN, verification metrics and evaluation runners |
| `constellid.inference` | Checkpoint loading, embedding and model export |
| `constellid.detection` | OpenCV preprocessing, ONNX Runtime inference, slicing and NMS |

## Stable contracts

- `DetectionResult`: `(N, 5)` boxes and matching `(N, 2)` center points.
- Point preprocessing: fixed-size `(120, 2)` unit-radius normalized array.
- Embedding: L2-normalized `(1, 128)` vector.

Models must not contain filesystem paths or instantiate datasets. Dataset
modules must not import training modules. Optional deployment and detection
dependencies are imported only by their respective commands.

The detector reads a single portable `end2end.onnx` file. Host-side NumPy NMS
merges overlapping detections across image slices; no detector-framework
runtime or generated deployment bundle is required.

## Asset boundaries

- `configs/` contains reviewable experiment parameters.
- `artifacts/` is for generated checkpoints and export intermediates.
- `outputs/paper/` contains paper metrics, embeddings and generated figures,
  grouped by experiment.
- `outputs/inference/` contains model inference results.
- `.local/` contains ignored datasets, detector bundles, local exports and
  caches. It must not be imported by the production package.

## Checkpoint policy

Native checkpoints store the backbone, AdaFace head, optimizer, scheduler,
epoch and configuration as separate fields. Complete resume accepts only this
explicit format. Transfer learning and export use `load_backbone_checkpoint`,
which reads the native `model` field or `model.*` backbone keys from a
pretraining checkpoint. Classifier-head keys are ignored, and `adaface_.*`
parameters remain separate from the current classifier head.

Training metrics are append-only JSON Lines. Training has no external
framework or dashboard-logging dependency.
