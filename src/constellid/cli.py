"""ConstellID command-line interface."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from constellid.config import (
    load_detection_config,
    load_evaluation_config,
    load_experiment_config,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="constellid")
    subcommands = parser.add_subparsers(dest="command", required=True)

    train = subcommands.add_parser("train", help="train the primary EdgeGAT model")
    train.add_argument("--config", required=True, help="path to a TOML experiment config")

    evaluate = subcommands.add_parser("evaluate", help="evaluate an embedding checkpoint")
    evaluate.add_argument("--config", required=True, help="path to a TOML evaluation config")

    detect = subcommands.add_parser("detect", help="detect feature points in an image")
    detect.add_argument("--config", required=True, help="path to a TOML detector config")
    detect.add_argument("--input", required=True, help="input image")
    detect.add_argument("--output", required=True, help="output directory")

    export = subcommands.add_parser("export", help="export one end-to-end ONNX model")
    export.add_argument("--checkpoint", required=True, help="PyTorch checkpoint")
    export.add_argument(
        "--output",
        default="artifacts/models/edgegat_onnx",
        help="output directory",
    )

    subcommands.add_parser("doctor", help="inspect runtime dependencies and project paths")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        from constellid.training.runner import run_training

        run_training(load_experiment_config(args.config))
        return 0
    if args.command == "evaluate":
        from constellid.evaluation.runner import run_evaluation

        run_evaluation(load_evaluation_config(args.config))
        return 0
    if args.command == "doctor":
        from constellid.doctor import print_diagnostics

        print_diagnostics()
        return 0
    if args.command == "detect":
        from constellid.detection.runner import run_detection

        run_detection(
            load_detection_config(args.config),
            args.input,
            args.output,
        )
        return 0
    if args.command == "export":
        from constellid.inference.export import export_embedding_onnx
        from constellid.training.checkpoint import load_backbone_checkpoint

        model = load_backbone_checkpoint(args.checkpoint, map_location="cpu")
        manifest = export_embedding_onnx(
            model,
            args.output,
            checkpoint_path=args.checkpoint,
        )
        print(json.dumps(manifest, indent=2))
        return 0
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
