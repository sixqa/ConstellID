"""Aggregate repeated robustness runs into mean and standard deviation tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    grouped: dict[tuple[str, float, int], list[dict]] = {}
    for row in payload["rows"]:
        key = (row["kind"], float(row["level"]), int(row["point_count"]))
        grouped.setdefault(key, []).append(row)
    summary = []
    for (kind, level, point_count), rows in sorted(grouped.items()):
        output = {
            "kind": kind,
            "level": level,
            "point_count": point_count,
            "runs": len(rows),
        }
        for metric in ("rank1", "roc_auc", "eer"):
            values = np.asarray([row[metric] for row in rows], dtype=float)
            output[f"{metric}_mean"] = float(values.mean())
            output[f"{metric}_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else 0.0
            )
        summary.append(output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
