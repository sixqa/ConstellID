"""Rebuild the fivefold DET panel in Figure 4a from saved pair scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from experiments.evaluation.metrics import (
    roc_auc,
    verification_curve,
    verification_summary,
)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    }
)

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]


def probit(values):
    return norm.ppf(np.clip(values, 1e-6, 1 - 1e-6))


def load_folds(input_dir: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    folds = []
    for index in range(1, 6):
        path = input_dir / f"roc_fold_{index}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        folds.append(
            (
                np.asarray(payload["genuine_scores"], dtype=np.float64),
                np.asarray(payload["impostor_scores"], dtype=np.float64),
            )
        )
    return folds


def plot(folds, output: Path) -> dict[str, float]:
    figure, axis = plt.subplots(figsize=(2.8, 2.8))
    for index, (genuine, impostor) in enumerate(folds):
        curve = verification_curve(genuine, impostor)
        summary = verification_summary(genuine, impostor)
        valid = (curve.far > 0.003) & (curve.frr > 0.003)
        axis.plot(
            probit(curve.far[valid]),
            probit(curve.frr[valid]),
            color=PALETTE[index],
            linewidth=1.2,
            alpha=0.5,
            label=f"Fold {index + 1} (EER {summary['eer'] * 100:.1f}%)",
        )

    pooled_genuine = np.concatenate([genuine for genuine, _ in folds])
    pooled_impostor = np.concatenate([impostor for _, impostor in folds])
    pooled_curve = verification_curve(pooled_genuine, pooled_impostor)
    summary = verification_summary(pooled_genuine, pooled_impostor)
    valid = (pooled_curve.far > 0.003) & (pooled_curve.frr > 0.003)
    axis.plot(
        probit(pooled_curve.far[valid]),
        probit(pooled_curve.frr[valid]),
        color="#333333",
        linewidth=1.6,
        label=f"Pooled (EER {summary['eer'] * 100:.1f}%)",
        zorder=5,
    )

    x_ticks = np.asarray([0.005, 0.02, 0.05, 0.10, 0.20, 0.50, 0.80, 0.95, 0.99])
    y_ticks = np.asarray([0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50])
    axis.set_xlim(probit(0.005), probit(0.99))
    axis.set_ylim(probit(0.005), probit(0.50))
    axis.set_xticks(probit(x_ticks), [f"{value * 100:g}%" for value in x_ticks])
    axis.set_yticks(probit(y_ticks), [f"{value * 100:g}%" for value in y_ticks])
    axis.set_xlabel("False Accept Rate (FAR)")
    axis.set_ylabel("False Reject Rate (FRR)")
    axis.set_title("DET Curve (Low-Error Region)", fontweight="bold")
    axis.grid(True, linestyle="--", linewidth=0.3, alpha=0.3)
    axis.legend(loc="upper right", fontsize=6.5)
    figure.tight_layout(pad=0.6)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix, options in (
        (".svg", {}),
        (".pdf", {}),
        (".png", {"dpi": 300}),
        (".tiff", {"dpi": 600}),
    ):
        figure.savefig(output.with_suffix(suffix), bbox_inches="tight", **options)
    plt.close(figure)
    summary["roc_auc"] = roc_auc(pooled_genuine, pooled_impostor)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/paper/figures/figure4a_det"),
    )
    args = parser.parse_args()
    summary = plot(load_folds(args.input_dir), args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
