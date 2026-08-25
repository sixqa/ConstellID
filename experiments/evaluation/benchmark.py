"""Benchmark parameter count, latency, throughput, and peak memory for point-set models."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.ablations.operators import build_backbone


def benchmark_variant(
    variant: str,
    *,
    batch_size: int,
    point_count: int,
    warmup: int,
    iterations: int,
    device: torch.device,
) -> dict:
    model = build_backbone(variant).to(device).eval()
    points = torch.randn(batch_size, point_count, 2, device=device)
    with torch.inference_mode():
        for _ in range(warmup):
            model(points)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        for _ in range(iterations):
            model(points)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    milliseconds = 1000.0 * elapsed / iterations
    return {
        "variant": variant,
        "device": str(device),
        "batch_size": batch_size,
        "point_count": point_count,
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "latency_ms_per_batch": milliseconds,
        "latency_ms_per_sample": milliseconds / batch_size,
        "throughput_samples_per_second": batch_size * iterations / elapsed,
        "peak_memory_mib": (
            torch.cuda.max_memory_allocated() / 1024**2
            if device.type == "cuda"
            else None
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["edgegatv2", "edgeconv", "gatv2", "dgcnn", "pointnet"],
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--point-count", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/paper/efficiency/benchmark.json"),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    device_name = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    device = torch.device(device_name)
    rows = [
        benchmark_variant(
            variant,
            batch_size=args.batch_size,
            point_count=args.point_count,
            warmup=args.warmup,
            iterations=args.iterations,
            device=device,
        )
        for variant in args.variants
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
