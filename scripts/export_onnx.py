"""Export the primary checkpoint as one end-to-end ONNX model."""

from __future__ import annotations

import argparse
import json

from constellid.inference.export import export_embedding_onnx
from constellid.training.checkpoint import load_backbone_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="artifacts/models/edgegat_onnx")
    parser.add_argument("--num-points", type=int, default=120)
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()

    model = load_backbone_checkpoint(
        args.checkpoint,
        map_location="cpu",
    )
    manifest = export_embedding_onnx(
        model,
        args.output,
        num_points=args.num_points,
        opset=args.opset,
        checkpoint_path=args.checkpoint,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
