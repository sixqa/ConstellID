"""Audit and summarize completed multi-seed ablation logs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

EXPECTED_SEEDS = {42, 43, 44, 45, 46}
COMPONENT_VARIANTS = (
    "edgegatv2",
    "no_relative_key",
    "uniform_attention",
    "neighbor_value",
    "static_second_graph",
    "mean_pool",
)
BASELINE_VARIANTS = (
    "edgegatv2",
    "edgeconv",
    "gatv2",
    "dgcnn",
    "pointnet",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/paper/ablations/runs"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/paper/ablations/summary"),
    )
    return parser


def read_records(path: Path) -> list[dict]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"empty metrics file: {path}")
    return records


def finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def audit_run(path: Path) -> dict:
    records = read_records(path)
    variant = path.parents[1].name
    seed = int(path.parent.name.removeprefix("seed_"))
    metric_records = [
        record
        for record in records
        if "epoch" in record and "val_accuracy" in record
    ]
    epochs = [int(record["epoch"]) for record in metric_records]
    nonfinite_records = sum(
        not finite_number(record.get(key))
        for record in metric_records
        for key in ("val_accuracy", "train_loss")
    )
    valid_metrics = [
        record
        for record in metric_records
        if finite_number(record.get("val_accuracy"))
    ]
    if not valid_metrics:
        raise ValueError(f"no finite validation metric: {path}")
    best = max(valid_metrics, key=lambda record: float(record["val_accuracy"]))
    parameter_records = [
        record
        for record in records
        if "trainable_parameters" in record and "backbone_parameters" in record
    ]
    if not parameter_records:
        raise ValueError(f"missing parameter counts: {path}")
    trainable = {int(record["trainable_parameters"]) for record in parameter_records}
    backbone = {int(record["backbone_parameters"]) for record in parameter_records}
    issues = []
    if len(epochs) != len(set(epochs)):
        issues.append("duplicate_epoch")
    if epochs != sorted(epochs):
        issues.append("non_monotonic_epoch")
    if nonfinite_records:
        issues.append("nonfinite_metric")
    if len(trainable) != 1 or len(backbone) != 1:
        issues.append("inconsistent_parameter_count")
    return {
        "variant": variant,
        "seed": seed,
        "metrics_path": path.as_posix(),
        "records": len(records),
        "epochs": len(epochs),
        "last_epoch": max(epochs),
        "best_epoch": int(best["epoch"]),
        "best_accuracy": float(best["val_accuracy"]),
        "final_accuracy": float(valid_metrics[-1]["val_accuracy"]),
        "trainable_parameters": min(trainable),
        "backbone_parameters": min(backbone),
        "issues": issues,
        "valid": not issues,
    }


def summarize_variant(variant: str, runs: list[dict], reference: dict[int, float]) -> dict:
    ordered = sorted(runs, key=lambda item: item["seed"])
    values = np.asarray([item["best_accuracy"] for item in ordered], dtype=float)
    paired_deltas = [
        item["best_accuracy"] - reference[item["seed"]]
        for item in ordered
        if item["seed"] in reference
    ]
    return {
        "variant": variant,
        "runs": len(ordered),
        "seeds": [item["seed"] for item in ordered],
        "accuracies": values.tolist(),
        "accuracy_mean": float(values.mean()),
        "accuracy_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "accuracy_median": float(np.median(values)),
        "accuracy_min": float(values.min()),
        "accuracy_max": float(values.max()),
        "accuracy_range": float(values.max() - values.min()),
        "delta_vs_edgegatv2_mean": (
            float(np.mean(paired_deltas)) if paired_deltas else None
        ),
        "delta_vs_edgegatv2_by_seed": paired_deltas,
        "trainable_parameters": ordered[0]["trainable_parameters"],
        "backbone_parameters": ordered[0]["backbone_parameters"],
        "structurally_valid": all(item["valid"] for item in ordered),
        "high_seed_variance": bool(values.max() - values.min() >= 0.10),
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def main() -> None:
    args = build_parser().parse_args()
    paths = sorted(args.input.glob("*/seed_*/metrics.jsonl"))
    if not paths:
        raise ValueError(f"no metrics found under {args.input}")
    audits = [audit_run(path) for path in paths]

    grouped: dict[str, list[dict]] = {}
    for run in audits:
        grouped.setdefault(run["variant"], []).append(run)
    missing_seeds = {
        variant: sorted(EXPECTED_SEEDS - {run["seed"] for run in runs})
        for variant, runs in grouped.items()
        if {run["seed"] for run in runs} != EXPECTED_SEEDS
    }
    duplicate_seeds = {
        variant: sorted(
            seed
            for seed in EXPECTED_SEEDS
            if sum(run["seed"] == seed for run in runs) > 1
        )
        for variant, runs in grouped.items()
        if len({run["seed"] for run in runs}) != len(runs)
    }

    reference = {
        run["seed"]: run["best_accuracy"]
        for run in grouped.get("edgegatv2", [])
    }
    summaries = [
        summarize_variant(variant, runs, reference)
        for variant, runs in sorted(grouped.items())
    ]
    by_variant = {row["variant"]: row for row in summaries}
    component_rows = [by_variant[name] for name in COMPONENT_VARIANTS if name in by_variant]
    baseline_rows = [by_variant[name] for name in BASELINE_VARIANTS if name in by_variant]

    args.output.mkdir(parents=True, exist_ok=True)
    audit_payload = {
        "input": str(args.input),
        "run_count": len(audits),
        "variant_count": len(grouped),
        "expected_seeds": sorted(EXPECTED_SEEDS),
        "missing_seeds": missing_seeds,
        "duplicate_seeds": duplicate_seeds,
        "invalid_runs": [
            {
                "variant": run["variant"],
                "seed": run["seed"],
                "issues": run["issues"],
            }
            for run in audits
            if not run["valid"]
        ],
        "runs": audits,
    }
    (args.output / "run_audit.json").write_text(
        json.dumps(audit_payload, indent=2),
        encoding="utf-8",
    )
    (args.output / "summary.json").write_text(
        json.dumps(summaries, indent=2),
        encoding="utf-8",
    )

    run_fields = [
        "variant",
        "seed",
        "epochs",
        "last_epoch",
        "best_epoch",
        "best_accuracy",
        "final_accuracy",
        "trainable_parameters",
        "backbone_parameters",
        "valid",
    ]
    summary_fields = [
        "variant",
        "runs",
        "accuracy_mean",
        "accuracy_std",
        "accuracy_median",
        "accuracy_min",
        "accuracy_max",
        "accuracy_range",
        "delta_vs_edgegatv2_mean",
        "trainable_parameters",
        "backbone_parameters",
        "structurally_valid",
        "high_seed_variance",
    ]
    write_csv(args.output / "all_runs.csv", audits, run_fields)
    write_csv(args.output / "component_ablation.csv", component_rows, summary_fields)
    write_csv(args.output / "architecture_baselines.csv", baseline_rows, summary_fields)
    print(json.dumps(audit_payload | {"summary": summaries}, indent=2))


if __name__ == "__main__":
    main()
