# Model scripts

- `verify_model.py` — inspect checkpoint structure and run a backbone forward
  pass.
- `export_onnx.py` — export one end-to-end point-embedding ONNX model.
- `shell/export_onnx.sh` — WSL convenience wrapper.

Every accepted ONNX export must pass ONNX checker and PyTorch-versus-ORT
numerical comparison. The exported model contains unit-radius normalization,
both KNN graph constructions, the EdgeGAT backbone, and embedding normalization.
