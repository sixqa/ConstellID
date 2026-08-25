"""Inspect a checkpoint and verify the primary backbone forward contract."""

from __future__ import annotations

import argparse

import torch

from constellid.training.checkpoint import load_backbone_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-points", type=int, default=120)
    args = parser.parse_args()

    model = load_backbone_checkpoint(
        args.checkpoint,
        map_location="cpu",
    ).eval()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "model" in checkpoint:
        backbone_keys = list(checkpoint["model"])
    else:
        state_dict = checkpoint.get("state_dict", checkpoint)
        backbone_keys = [key for key in state_dict if key.startswith("model.")]

    points = torch.randn(2, args.num_points, 2)
    with torch.no_grad():
        embeddings, norms = model(points)

    print(f"backbone parameters: {len(backbone_keys)}")
    print(f"input shape: {tuple(points.shape)}")
    print(f"embedding shape: {tuple(embeddings.shape)}")
    print(f"norm shape: {tuple(norms.shape)}")
    print(f"finite: {bool(torch.isfinite(embeddings).all())}")


if __name__ == "__main__":
    main()
