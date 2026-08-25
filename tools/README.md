# Dataset and detector tools

Only tools required by the manuscript pipeline remain here:

- `data/generate_synthetic.py` — grid initialization plus the geometric
  simulation protocol.
- `data/generate_from_real.py` — point-count filtering, dynamic rectangular
  sampling, unit-radius normalization, and HDF5 construction.
- `data/split_kfold.py` — fivefold real-data partitioning.
- `data/image_augmentation.py` — detector-training augmentation.
- `data/index_datasets.py` — build and query the unified local dataset index.
- `detection/batch_process.py` — ONNX spot detection over image directories.
- `detection/tune_pipeline.py` — COCO validation search for slice geometry,
  confidence filtering, IoU NMS, and point-aware center suppression.

Run tools as modules from the repository root:

```powershell
python -m tools.detection.batch_process --help
python -m tools.data.generate_synthetic --help
python -m tools.data.generate_from_real --help
python -m tools.data.index_datasets build
```

Tools may read and write large datasets but must not be imported by production
model code.
