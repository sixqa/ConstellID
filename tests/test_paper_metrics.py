import numpy as np

from experiments.evaluation.metrics import (
    bootstrap_verification_by_identity,
    cohens_d,
    cross_stage_rank1_accuracy,
    pair_scores,
    rank1_accuracy,
    roc_auc,
    stratified_folds,
    verification_summary,
)


def test_rank1_fivefold_uses_each_sample_once() -> None:
    labels = np.repeat(np.arange(2), 5)
    embeddings = np.vstack(
        (
            np.tile([1.0, 0.0], (5, 1)),
            np.tile([0.0, 1.0], (5, 1)),
        )
    )
    folds = stratified_folds(labels, n_splits=5, seed=42)
    mean, by_fold = rank1_accuracy(embeddings, labels, folds)
    assert mean == 1.0
    assert by_fold == [1.0] * 5


def test_verification_metrics_are_exact_for_separated_scores() -> None:
    genuine = np.asarray([0.8, 0.9, 1.0])
    impostor = np.asarray([-0.2, 0.0, 0.1])
    summary = verification_summary(genuine, impostor)
    assert roc_auc(genuine, impostor) == 1.0
    assert summary["eer"] == 0.0
    assert summary["tar_at_far_1pct"] == 1.0


def test_longitudinal_pairs_exclude_same_stage() -> None:
    embeddings = np.asarray([[1.0, 0.0], [0.9, 0.1], [1.0, 0.0], [0.0, 1.0], [0.1, 0.9]])
    labels = np.asarray([0, 0, 0, 1, 1])
    stages = np.asarray([1, 1, 2, 1, 2])
    genuine, impostor = pair_scores(
        embeddings,
        labels,
        stages=stages,
        genuine_cross_stage_only=True,
        balance_impostors=False,
    )
    assert len(genuine) == 3
    assert len(impostor) == 6


def test_cross_stage_rank1_excludes_same_stage_gallery() -> None:
    embeddings = np.asarray(
        [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]]
    )
    labels = np.asarray([0, 0, 1, 1])
    stages = np.asarray([0, 1, 0, 1])
    assert cross_stage_rank1_accuracy(embeddings, labels, stages) == 1.0


def test_cluster_bootstrap_resamples_identities_not_image_pairs() -> None:
    embeddings = np.asarray(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [0.0, 1.0],
            [0.01, 0.99],
            [-1.0, 0.0],
            [-0.99, 0.01],
        ]
    )
    labels = np.repeat(np.arange(3), 2)
    result = bootstrap_verification_by_identity(
        embeddings,
        labels,
        iterations=20,
        seed=7,
    )
    assert result["cluster_unit"] == "identity"
    assert 0 <= result["identity_level_roc_auc"] <= 1
    assert 0 <= result["identity_level_eer"] <= 1
    assert len(result["roc_auc_95ci"]) == 2
    assert len(result["eer_95ci"]) == 2


def test_cohens_d_is_descriptive_separation() -> None:
    assert cohens_d(np.asarray([0.8, 0.9]), np.asarray([0.0, 0.1])) > 5
