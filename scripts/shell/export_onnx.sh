#!/usr/bin/env bash
set -euo pipefail

python -m scripts.export_onnx "$@"
