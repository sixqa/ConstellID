import pytest
import torch

from constellid.evaluation.knn import CosineKNN, stratified_split


def test_cosine_knn_predicts_majority_label() -> None:
    features = torch.tensor(
        [[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.0, 1.0], [0.1, 0.9], [0.2, 0.8]]
    )
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    queries = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    predictions = CosineKNN(k=3, batch_size=1).fit(features, labels).predict(queries)

    assert predictions.tolist() == [0, 1]


def test_cosine_knn_requires_fit() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        CosineKNN().predict(torch.ones((1, 2)))


def test_cosine_knn_accepts_training_aliases() -> None:
    features = torch.eye(3)
    labels = torch.arange(3)
    knn = CosineKNN(k=1).fit(features, labels)

    assert knn.X_train is features
    torch.testing.assert_close(knn.y_train, labels)


def test_stratified_split_is_reproducible_and_balanced() -> None:
    embeddings = torch.arange(48, dtype=torch.float32).reshape(12, 4)
    labels = torch.tensor([0] * 6 + [1] * 6)

    first = stratified_split(embeddings, labels, test_size=0.34, random_seed=7)
    second = stratified_split(embeddings, labels, test_size=0.34, random_seed=7)

    for first_tensor, second_tensor in zip(first, second):
        torch.testing.assert_close(first_tensor, second_tensor)

    _, test_embeddings, _, test_labels = first
    assert len(test_embeddings) == 4
    assert torch.bincount(test_labels).tolist() == [2, 2]
