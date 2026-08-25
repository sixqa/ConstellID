# Paper experiments

This directory contains the experiments reported in the manuscript. The
paper-to-code mapping, parameters, and result locations are defined in
`docs/paper_experiments.md`.

## Scope

| Manuscript experiment | Code |
|---|---|
| ConstellID training | `constellid train --config configs/paper/*.toml` |
| Simulated point sets | `tools/data/generate_synthetic.py` |
| Real point-set construction | `tools/data/generate_from_real.py` |
| ResNet-Embedder | `baselines/image_resnet.py` |
| EdgeGATv2 / EdgeConv / GATv2 / DGCNN* | `ablations/` |
| Rank-1, ROC-AUC, EER, FAR/FRR/TAR | `evaluation/` |
| Cross-molt descriptive effect size and identity-cluster bootstrap | `evaluation/identification.py --protocol longitudinal` |
| Full-sibling identity-cluster bootstrap analysis | `evaluation/identification.py --protocol family` |
| Adapted metric-learning Grad-CAM | `evaluation/xai.py` |
| Figure 4a DET panel | `figures/roc_det/plot_multi_det.py` |

## Reproduction flow

All commands run from the repository root.

```powershell
# 1. Generate the 100,000-identity simulation used for pretraining.
python -m tools.data.generate_synthetic `
  --train-output .local/data/train_test_dataset/train_simulation.h5 `
  --test-output .local/data/train_test_dataset/test_simulation.h5

# 2. Pretrain and then fine-tune the five real-data folds.
constellid train --config configs/paper/pretrain_simulated.toml
constellid train --config configs/paper/finetune_fold_1.toml

# 3. Extract a portable embedding table.
python -m experiments.evaluation.extract_embeddings `
  --checkpoint .local/models/checkpoints/primary/constellid_fold_1.ckpt `
  --data .local/data/train_test_dataset/test_1.h5 `
  --output outputs/paper/real_data/fold_1/embeddings.npz

# 4. Compute the manuscript metrics.
python -m experiments.evaluation.identification `
  --input outputs/paper/real_data/fold_1/embeddings.npz `
  --protocol cross-validation `
  --output outputs/paper/real_data/fold_1/identification_metrics.json

# 5. Rebuild Figure 4a from its saved fold scores.
python -m experiments.figures.roc_det.plot_multi_det
```

The optional metadata CSV accepted by `extract_embeddings.py` has the columns
`class,sample,stage,family,fold`. `stage` is required for cross-molt analysis;
`family` is required for the genetic-background experiment. Use the literal
family value `unrelated` for the unrelated-individual test cohort.

The main 100,000-identity simulation uses jitter `0.068`. The 1,000-identity
operator experiment uses jitter `0.08`; pass it through `--sigma`.
