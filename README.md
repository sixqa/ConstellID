# ConstellID: Individual Recognition of Crayfish Across Molting Cycles

![Paper Status](https://img.shields.io/badge/Paper-Under%20Review-blue)

## 📌 Overview

ConstellID is a novel biometric identification system designed specifically for crustaceans that overcomes the fundamental challenge of phenotypic reset during molting cycles. Our approach leverages micro-morphological features on the cephalothorax of *Procambarus clarkii* (red swamp crayfish) and a specialized graph neural network architecture to achieve robust individual recognition across multiple molting events.

## 🔬 Research Background

Traditional biometric methods fail for crustaceans due to complete phenotypic reset during periodic molting. Unlike mammals with stable identifiers (fingerprints, iris patterns), crustaceans lack scientifically validated stable biological markers, severely limiting long-term behavioral studies, genetic breeding programs, and population dynamics research. Our work bridges this critical methodological gap.

## 🧠 Technical Approach

Our framework consists of two key components:

1. **Feature Detection**: An enhanced RTMDet-SOSD model precisely locates biological feature points on the cephalothorax region, including spot distribution patterns and micro-protrusions.

2. **Feature Embedding**: The ConstellID network, built with our novel **EdgeGATv2Conv** operator, transforms detected points into highly discriminative embeddings by:
   - Combining local geometric modeling with dynamic attention mechanisms
   - Effectively capturing both micro-structural details and macro spatial configurations
   - Maintaining robustness against missing points and acquisition variations

![System Architecture](docs/assets/DSC_4736.JPG)

## 📊 Key Results

- Fivefold real-data Rank-1: **98.81% ± 0.40%**
- Fivefold verification: ROC-AUC **0.9870**, EER **5.54%**
- Longitudinal cross-stage Rank-1: **91.67%**
- Longitudinal verification: ROC-AUC **0.9338**, EER **13.20%**
- Family verification ROC-AUC: **0.9784** within families and **0.9826**
  across families

![Performance Visualization](docs/assets/prefel.png)

## 📁 Repository Contents

| Component | Status |
|-----------|--------|
| Source code | ✅ Released |
| Pre-trained weights | Kept outside Git under `.local/` |
| Research datasets | Kept outside Git under `.local/` |

## Development

ConstellID uses a standard `src/` package layout. Create or activate a Python
3.10+ environment, then install the project:

```shell
python -m pip install -e .
```

Training additionally requires the PyTorch Geometric extensions matching the
installed PyTorch/CUDA build. After those binary dependencies are available,
install the training extra with:

```shell
python -m pip install -e ".[train]"
```

Paper experiments and offline dataset tools have separate extras:

```shell
python -m pip install -e ".[research,tools]"
```

Image detection uses OpenCV and ONNX Runtime:

```shell
python -m pip install -e ".[image,deployment]"
```

Training uses native PyTorch. Checkpoints are written to
`outputs/<experiment>/checkpoints/{best,last}.pt`, and epoch metrics are stored
as JSON Lines in `outputs/<experiment>/metrics.jsonl`.

The primary workflows are configuration-driven:

```shell
python -m constellid.cli train --config configs/train.toml
python -m constellid.cli evaluate --config configs/evaluate.toml
python -m constellid.cli detect --config configs/detect.toml --input image.jpg --output outputs/inference/detection
python -m constellid.cli export --checkpoint path/to/model.pt --output artifacts/models/edgegat_onnx
```

The project workflow is:

```text
image → biological point detection → point-set dataset
      → EdgeGAT training/evaluation → ONNX export → paper experiments
```

Run the architecture safety net with:

```shell
python -m pytest -q
```

See [the architecture guide](docs/architecture.md) for module and asset
boundaries. Detection thresholds, validation protocol, and the reproducible
grid-search command are documented in
[the detection tuning guide](docs/detection_tuning.md).

### Source layout

```text
src/constellid/       detector, data, model, training and evaluation code
configs/              reproducible TOML workflow configuration
scripts/              checkpoint verification, calibration and ONNX export
experiments/          baselines, ablations, statistical analysis and paper figures
tools/                offline dataset generation and batch point detection
tests/                architecture and regression tests
.local/               local datasets, detector models, weights and caches
```

Vector-database and online-search implementations are intentionally excluded;
this repository ends at validated model export and research experiments.

### Local assets

Large datasets and weights are outside Git and use these paths:

```text
.local/data/                      single root for every local dataset
  train_test_dataset/             HDF5 training and validation sets
  detector_training/              detector-training assets
  real_points/                    detected point sets and splits
  paper_cohorts/                  fixed longitudinal and family cohorts
  source_archives/                immutable original archives
  dataset_lite/                   compact distributable datasets
.local/models/point_detector/     portable `end2end.onnx` detector
.local/models/exports/            local model exports
```

### Model artifacts

Training checkpoints and ONNX exports are local or release assets rather than
Git blobs. Paper metrics are organized by experiment under `outputs/paper/`.

## 📚 Citation

If you find our work valuable for your research, please consider citing our paper once published:

The manuscript is under review; its final citation will be added after
publication.

## 🤝 Contact

For research inquiries or collaboration opportunities, please contact:
- **Primary Contact**: [Cheng-long Zhang] ([cheng-long.zhang@outlook.com](mailto:cheng-long.zhang@outlook.com))

---

*This repository is maintained by the Computational Biology Lab at SDAU-AC. All rights reserved.*
