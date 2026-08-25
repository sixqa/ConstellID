"""Biometric metrics used by Figures 4--6 of the manuscript."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]
IntArray = NDArray[np.integer]


def normalize_embeddings(embeddings: FloatArray) -> NDArray[np.float64]:
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 2 or len(values) < 2:
        raise ValueError("embeddings must have shape (N, D), with N >= 2")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("embeddings must not contain zero vectors")
    return values / norms


def rank1_accuracy(
    embeddings: FloatArray,
    labels: IntArray,
    folds: IntArray,
) -> tuple[float, list[float]]:
    """Evaluate each fold once, using all remaining folds as the gallery."""

    features = normalize_embeddings(embeddings)
    labels = np.asarray(labels)
    folds = np.asarray(folds)
    if labels.shape != (len(features),) or folds.shape != (len(features),):
        raise ValueError("labels and folds must have shape (N,)")

    scores: list[float] = []
    for fold in np.unique(folds):
        query = folds == fold
        gallery = ~query
        if not query.any() or not gallery.any():
            raise ValueError(f"fold {fold!r} has no query or gallery samples")
        nearest = np.argmax(features[query] @ features[gallery].T, axis=1)
        predicted = labels[gallery][nearest]
        scores.append(float(np.mean(predicted == labels[query])))
    return float(np.mean(scores)), scores


def cross_stage_rank1_accuracy(
    embeddings: FloatArray,
    labels: IntArray,
    stages: NDArray,
) -> float:
    """Leave-one-session-out Rank-1 with same-stage gallery entries excluded."""

    features = normalize_embeddings(embeddings)
    labels = np.asarray(labels)
    stages = np.asarray(stages)
    if labels.shape != (len(features),) or stages.shape != (len(features),):
        raise ValueError("labels and stages must have shape (N,)")
    similarities = features @ features.T
    similarities[stages[:, None] == stages[None, :]] = -np.inf
    if np.any(np.all(~np.isfinite(similarities), axis=1)):
        raise ValueError("every query requires at least one cross-stage gallery sample")
    predicted = labels[np.argmax(similarities, axis=1)]
    return float(np.mean(predicted == labels))


def stratified_folds(
    labels: IntArray,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> NDArray[np.int64]:
    """Assign every sample to exactly one approximately stratified fold."""

    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must have shape (N,)")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    rng = np.random.default_rng(seed)
    folds = np.empty(len(labels), dtype=np.int64)
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        if len(indices) < n_splits:
            raise ValueError(
                f"class {label!r} has {len(indices)} samples; {n_splits} folds require at least "
                f"{n_splits}"
            )
        rng.shuffle(indices)
        folds[indices] = np.arange(len(indices)) % n_splits
    return folds


def pair_scores(
    embeddings: FloatArray,
    labels: IntArray,
    *,
    stages: NDArray | None = None,
    families: NDArray | None = None,
    genuine_cross_stage_only: bool = False,
    impostor_relation: str = "any",
    balance_impostors: bool = True,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Create genuine and impostor cosine scores under a paper protocol."""

    features = normalize_embeddings(embeddings)
    labels = np.asarray(labels)
    stages = None if stages is None else np.asarray(stages)
    families = None if families is None else np.asarray(families)
    if labels.shape != (len(features),):
        raise ValueError("labels must have shape (N,)")
    if genuine_cross_stage_only and stages is None:
        raise ValueError("longitudinal evaluation requires a stages array")
    if impostor_relation != "any" and families is None:
        raise ValueError("family-aware evaluation requires a families array")

    row, col = np.triu_indices(len(features), k=1)
    same_identity = labels[row] == labels[col]
    genuine_mask = same_identity.copy()
    if genuine_cross_stage_only:
        genuine_mask &= stages[row] != stages[col]

    impostor_mask = ~same_identity
    if impostor_relation == "same_family":
        impostor_mask &= families[row] == families[col]
    elif impostor_relation == "cross_family":
        impostor_mask &= families[row] != families[col]
    elif impostor_relation != "any":
        raise ValueError(f"unsupported impostor relation: {impostor_relation}")

    similarities = np.einsum("ij,ij->i", features[row], features[col])
    genuine = similarities[genuine_mask]
    impostor = similarities[impostor_mask]
    if not len(genuine) or not len(impostor):
        raise ValueError("protocol produced an empty genuine or impostor set")
    if balance_impostors and len(impostor) > len(genuine):
        rng = np.random.default_rng(seed)
        impostor = rng.choice(impostor, size=len(genuine), replace=False)
    return genuine, impostor


@dataclass(frozen=True)
class VerificationCurve:
    thresholds: NDArray[np.float64]
    far: NDArray[np.float64]
    frr: NDArray[np.float64]
    tar: NDArray[np.float64]


def verification_curve(
    genuine: FloatArray,
    impostor: FloatArray,
) -> VerificationCurve:
    genuine = np.asarray(genuine, dtype=np.float64)
    impostor = np.asarray(impostor, dtype=np.float64)
    if not len(genuine) or not len(impostor):
        raise ValueError("genuine and impostor scores must be non-empty")
    thresholds = np.unique(np.concatenate(([np.inf], genuine, impostor, [-np.inf])))[::-1]
    sorted_genuine = np.sort(genuine)
    sorted_impostor = np.sort(impostor)
    far = (
        len(sorted_impostor)
        - np.searchsorted(sorted_impostor, thresholds, side="left")
    ) / len(sorted_impostor)
    frr = np.searchsorted(sorted_genuine, thresholds, side="left") / len(sorted_genuine)
    return VerificationCurve(thresholds, far, frr, 1.0 - frr)


def roc_auc(genuine: FloatArray, impostor: FloatArray) -> float:
    """Compute AUC from pair ordering, with ties worth one half."""

    genuine = np.asarray(genuine, dtype=np.float64)
    impostor = np.asarray(impostor, dtype=np.float64)
    scores = np.concatenate((genuine, impostor))
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    genuine_rank_sum = ranks[: len(genuine)].sum()
    mann_whitney = genuine_rank_sum - len(genuine) * (len(genuine) + 1) / 2
    return float(mann_whitney / (len(genuine) * len(impostor)))


def verification_summary(
    genuine: FloatArray,
    impostor: FloatArray,
    *,
    far_targets: tuple[float, ...] = (0.001, 0.01, 0.05, 0.10),
) -> dict[str, float]:
    curve = verification_curve(genuine, impostor)
    eer_index = int(np.argmin(np.abs(curve.far - curve.frr)))
    result = {
        "roc_auc": roc_auc(genuine, impostor),
        "eer": float((curve.far[eer_index] + curve.frr[eer_index]) / 2),
        "eer_threshold": float(curve.thresholds[eer_index]),
        "genuine_pairs": int(len(genuine)),
        "impostor_pairs": int(len(impostor)),
    }
    for target in far_targets:
        valid = np.flatnonzero(curve.far <= target)
        index = valid[-1] if len(valid) else 0
        name = f"{target * 100:g}pct"
        result[f"tar_at_far_{name}"] = float(curve.tar[index])
        result[f"frr_at_far_{name}"] = float(curve.frr[index])
    return result


def bootstrap_verification(
    genuine: FloatArray,
    impostor: FloatArray,
    *,
    iterations: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    aucs = np.empty(iterations)
    eers = np.empty(iterations)
    for index in range(iterations):
        sampled_genuine = rng.choice(genuine, size=len(genuine), replace=True)
        sampled_impostor = rng.choice(impostor, size=len(impostor), replace=True)
        summary = verification_summary(sampled_genuine, sampled_impostor)
        aucs[index] = summary["roc_auc"]
        eers[index] = summary["eer"]
    return {
        "roc_auc_95ci": np.quantile(aucs, [0.025, 0.975]).tolist(),
        "eer_95ci": np.quantile(eers, [0.025, 0.975]).tolist(),
    }


def cohens_d(genuine: FloatArray, impostor: FloatArray) -> float:
    """Return descriptive standardized separation without assuming pair independence."""

    genuine = np.asarray(genuine, dtype=np.float64)
    impostor = np.asarray(impostor, dtype=np.float64)
    if len(genuine) < 2 or len(impostor) < 2:
        raise ValueError("Cohen's d requires at least two scores in each group")
    degrees = len(genuine) + len(impostor) - 2
    pooled = np.sqrt(
        ((len(genuine) - 1) * genuine.var(ddof=1)
         + (len(impostor) - 1) * impostor.var(ddof=1))
        / degrees
    )
    if pooled == 0:
        return float(np.inf if genuine.mean() != impostor.mean() else 0.0)
    return float((genuine.mean() - impostor.mean()) / pooled)


def _identity_level_scores(
    embeddings: FloatArray,
    labels: IntArray,
    *,
    stages: NDArray | None = None,
    families: NDArray | None = None,
    genuine_cross_stage_only: bool = False,
    impostor_relation: str = "any",
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
]:
    """Aggregate dependent image pairs into independent identity-level units."""

    features = normalize_embeddings(embeddings)
    labels = np.asarray(labels)
    stages = None if stages is None else np.asarray(stages)
    families = None if families is None else np.asarray(families)
    identities = np.unique(labels)
    index_by_identity = [np.flatnonzero(labels == identity) for identity in identities]

    genuine_scores: list[float] = []
    genuine_identity: list[int] = []
    for identity_index, sample_indices in enumerate(index_by_identity):
        row, col = np.triu_indices(len(sample_indices), k=1)
        if genuine_cross_stage_only:
            if stages is None:
                raise ValueError("cross-stage bootstrap requires stages")
            keep = stages[sample_indices[row]] != stages[sample_indices[col]]
            row, col = row[keep], col[keep]
        if len(row):
            similarities = np.einsum(
                "ij,ij->i",
                features[sample_indices[row]],
                features[sample_indices[col]],
            )
            genuine_scores.append(float(similarities.mean()))
            genuine_identity.append(identity_index)

    impostor_scores: list[float] = []
    impostor_identities: list[tuple[int, int]] = []
    for left in range(len(identities)):
        left_indices = index_by_identity[left]
        for right in range(left + 1, len(identities)):
            right_indices = index_by_identity[right]
            if impostor_relation != "any":
                if families is None:
                    raise ValueError("family-aware bootstrap requires families")
                same_family = families[left_indices[0]] == families[right_indices[0]]
                if impostor_relation == "same_family" and not same_family:
                    continue
                if impostor_relation == "cross_family" and same_family:
                    continue
                if impostor_relation not in {"same_family", "cross_family"}:
                    raise ValueError(f"unsupported impostor relation: {impostor_relation}")
            similarities = features[left_indices] @ features[right_indices].T
            impostor_scores.append(float(similarities.mean()))
            impostor_identities.append((left, right))

    if not genuine_scores or not impostor_scores:
        raise ValueError("identity-level protocol produced an empty score group")
    return (
        np.asarray(genuine_scores, dtype=np.float64),
        np.asarray(genuine_identity, dtype=np.int64),
        np.asarray(impostor_scores, dtype=np.float64),
        np.asarray(impostor_identities, dtype=np.int64),
    )


def bootstrap_verification_by_identity(
    embeddings: FloatArray,
    labels: IntArray,
    *,
    stages: NDArray | None = None,
    families: NDArray | None = None,
    genuine_cross_stage_only: bool = False,
    impostor_relation: str = "any",
    iterations: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Cluster bootstrap verification metrics with identity as the resampling unit.

    Image-pair scores are first averaged within each genuine identity and each
    impostor identity pair. Bootstrap multiplicities are then applied to those
    identity-level units, preventing shared images from being treated as
    independent observations.
    """

    labels = np.asarray(labels)
    identity_count = len(np.unique(labels))
    genuine, genuine_id, impostor, impostor_ids = _identity_level_scores(
        embeddings,
        labels,
        stages=stages,
        families=families,
        genuine_cross_stage_only=genuine_cross_stage_only,
        impostor_relation=impostor_relation,
    )
    rng = np.random.default_rng(seed)
    aucs = np.empty(iterations)
    eers = np.empty(iterations)
    identity_summary = verification_summary(genuine, impostor)
    probabilities = np.full(identity_count, 1.0 / identity_count)
    for index in range(iterations):
        multiplicity = rng.multinomial(identity_count, probabilities)
        genuine_weight = multiplicity[genuine_id]
        impostor_weight = (
            multiplicity[impostor_ids[:, 0]] * multiplicity[impostor_ids[:, 1]]
        )
        sampled_genuine = np.repeat(genuine, genuine_weight)
        sampled_impostor = np.repeat(impostor, impostor_weight)
        if not len(sampled_genuine) or not len(sampled_impostor):
            aucs[index] = np.nan
            eers[index] = np.nan
            continue
        summary = verification_summary(sampled_genuine, sampled_impostor)
        aucs[index] = summary["roc_auc"]
        eers[index] = summary["eer"]
    return {
        "cluster_unit": "identity",
        "identity_level_roc_auc": identity_summary["roc_auc"],
        "identity_level_eer": identity_summary["eer"],
        "roc_auc_95ci": np.nanquantile(aucs, [0.025, 0.975]).tolist(),
        "eer_95ci": np.nanquantile(eers, [0.025, 0.975]).tolist(),
    }


__all__ = [
    "VerificationCurve",
    "bootstrap_verification",
    "bootstrap_verification_by_identity",
    "cohens_d",
    "cross_stage_rank1_accuracy",
    "normalize_embeddings",
    "pair_scores",
    "rank1_accuracy",
    "roc_auc",
    "stratified_folds",
    "verification_curve",
    "verification_summary",
]
