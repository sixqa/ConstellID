"""Evaluate a frozen embedding model separately on held-out sites or sessions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.evaluation.identification import load_table
from experiments.evaluation.metrics import (
    bootstrap_verification_by_identity,
    pair_scores,
    rank1_accuracy,
    stratified_folds,
    verification_summary,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--group-field", choices=("sites", "sessions"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    table = load_table(args.input)
    if args.group_field not in table:
        raise ValueError(
            f"{args.input} has no {args.group_field!r} array; add the corresponding "
            "site/session column when extracting embeddings"
        )
    groups = table[args.group_field]
    results = {}
    for group in np.unique(groups):
        mask = groups == group
        labels = table["labels"][mask]
        counts = np.unique(labels, return_counts=True)[1]
        eligible = np.isin(labels, np.unique(labels)[counts >= 2])
        embeddings = table["embeddings"][mask][eligible]
        labels = labels[eligible]
        if len(np.unique(labels)) < 2:
            raise ValueError(f"group {group!r} has fewer than two evaluable identities")
        splits = min(5, int(np.unique(labels, return_counts=True)[1].min()))
        folds = stratified_folds(labels, n_splits=splits, seed=args.seed)
        rank1, by_fold = rank1_accuracy(embeddings, labels, folds)
        genuine, impostor = pair_scores(embeddings, labels, seed=args.seed)
        summary = verification_summary(genuine, impostor)
        summary.update(
            bootstrap_verification_by_identity(
                embeddings,
                labels,
                iterations=args.bootstrap,
                seed=args.seed,
            )
        )
        results[str(group)] = {
            "identities": int(len(np.unique(labels))),
            "samples": int(len(labels)),
            "rank1": rank1,
            "rank1_by_fold": by_fold,
            "verification": summary,
        }
    payload = {
        "group_field": args.group_field,
        "frozen_model_evaluation": True,
        "groups": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
