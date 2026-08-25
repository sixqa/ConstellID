"""Run the identification protocols stated in the paper from an embedding table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.evaluation.metrics import (
    bootstrap_verification_by_identity,
    cohens_d,
    cross_stage_rank1_accuracy,
    pair_scores,
    rank1_accuracy,
    stratified_folds,
    verification_summary,
)


def load_table(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        table = {name: archive[name] for name in archive.files}
    missing = {"embeddings", "labels"} - table.keys()
    if missing:
        raise ValueError(f"{path} is missing arrays: {', '.join(sorted(missing))}")
    return table


def evaluate_cross_validation(table: dict[str, np.ndarray], seed: int) -> dict:
    folds = table.get("folds")
    if folds is None:
        folds = stratified_folds(table["labels"], seed=seed)
    mean_accuracy, fold_accuracies = rank1_accuracy(
        table["embeddings"],
        table["labels"],
        folds,
    )
    genuine, impostor = pair_scores(
        table["embeddings"],
        table["labels"],
        seed=seed,
    )
    return {
        "protocol": "fivefold_cross_validation",
        "rank1_mean": mean_accuracy,
        "rank1_std": float(np.std(fold_accuracies)),
        "rank1_by_fold": fold_accuracies,
        "verification": verification_summary(genuine, impostor),
    }


def evaluate_longitudinal(
    table: dict[str, np.ndarray],
    seed: int,
    bootstrap: int,
) -> dict:
    if "stages" not in table:
        raise ValueError("longitudinal protocol requires the 'stages' array")
    grouped: dict[tuple[int, str], list[int]] = {}
    for index, (label, stage) in enumerate(zip(table["labels"], table["stages"])):
        grouped.setdefault((int(label), str(stage)), []).append(index)
    keys = sorted(grouped)
    session_embeddings = np.stack(
        [table["embeddings"][grouped[key]].mean(axis=0) for key in keys]
    )
    session_labels = np.asarray([key[0] for key in keys], dtype=np.int64)
    session_stages = np.asarray([key[1] for key in keys])
    genuine, impostor = pair_scores(
        session_embeddings,
        session_labels,
        stages=session_stages,
        genuine_cross_stage_only=True,
        seed=seed,
    )
    summary = verification_summary(genuine, impostor)
    summary.update(
        {
            "genuine_mean": float(np.mean(genuine)),
            "impostor_mean": float(np.mean(impostor)),
            "cohens_d_descriptive": cohens_d(genuine, impostor),
            "cross_stage_rank1": cross_stage_rank1_accuracy(
                session_embeddings,
                session_labels,
                session_stages,
            ),
            "raw_image_count": int(len(table["embeddings"])),
            "session_embedding_count": int(len(session_embeddings)),
        }
    )
    summary.update(
        bootstrap_verification_by_identity(
            session_embeddings,
            session_labels,
            stages=session_stages,
            genuine_cross_stage_only=True,
            iterations=bootstrap,
            seed=seed,
        )
    )
    return {"protocol": "longitudinal_cross_molt", "verification": summary}


def evaluate_family(
    table: dict[str, np.ndarray],
    seed: int,
    bootstrap: int,
) -> dict:
    if "families" not in table:
        raise ValueError("family protocol requires the 'families' array")
    families = table["families"]
    unrelated_name = "unrelated"
    scenarios: dict[str, tuple[np.ndarray, str]] = {
        "within_family": (
            families != unrelated_name,
            "same_family",
        ),
        "cross_family": (
            families != unrelated_name,
            "cross_family",
        ),
    }
    if np.any(families == unrelated_name):
        scenarios["unrelated"] = (families == unrelated_name, "any")
    results = {}
    for name, (mask, relation) in scenarios.items():
        if mask.sum() < 2:
            raise ValueError(f"scenario {name!r} has fewer than two samples")
        genuine, impostor = pair_scores(
            table["embeddings"][mask],
            table["labels"][mask],
            families=families[mask],
            impostor_relation=relation,
            seed=seed,
        )
        summary = verification_summary(genuine, impostor)
        summary.update(
            bootstrap_verification_by_identity(
                table["embeddings"][mask],
                table["labels"][mask],
                families=families[mask],
                impostor_relation=relation,
                iterations=bootstrap,
                seed=seed,
            )
        )
        results[name] = summary
    return {"protocol": "genetic_background", "scenarios": results}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="embedding .npz table")
    parser.add_argument(
        "--protocol",
        choices=("cross-validation", "longitudinal", "family"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    table = load_table(args.input)
    if args.protocol == "cross-validation":
        result = evaluate_cross_validation(table, args.seed)
    elif args.protocol == "longitudinal":
        result = evaluate_longitudinal(table, args.seed, args.bootstrap)
    else:
        result = evaluate_family(table, args.seed, args.bootstrap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
