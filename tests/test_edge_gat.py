import pytest
import torch

pytest.importorskip("torch_geometric")
pytest.importorskip("torch_cluster")

from torch_cluster import knn_graph

from constellid.inference.export import EndToEndPointEmbedding, dense_knn_graph
from constellid.models.edge_gat import PointSetEmbedding
from experiments.ablations.operators import build_backbone


def test_edge_gat_forward_contract() -> None:
    torch.manual_seed(7)
    model = PointSetEmbedding().eval()
    points = torch.randn(2, 16, 2)

    embeddings, norms = model(points)

    assert embeddings.shape == (2, 128)
    assert norms.shape == (2, 1)
    assert torch.isfinite(embeddings).all()
    torch.testing.assert_close(
        torch.linalg.vector_norm(embeddings, dim=1),
        torch.ones(2),
        atol=1e-6,
        rtol=1e-6,
    )


def test_dense_knn_graph_matches_torch_cluster() -> None:
    torch.manual_seed(9)
    points = torch.randn(32, 2)
    batch = torch.zeros(32, dtype=torch.long)

    expected = knn_graph(points, 9, batch)
    actual = dense_knn_graph(points, 9)

    torch.testing.assert_close(actual, expected)


def test_end_to_end_export_graph_matches_backbone() -> None:
    torch.manual_seed(9)
    backbone = PointSetEmbedding().eval()
    points = torch.randn(1, 120, 2)

    actual = EndToEndPointEmbedding(backbone).eval()(points)
    centered = points - points.mean(dim=1, keepdim=True)
    radius = torch.linalg.vector_norm(centered, dim=2).amax(dim=1, keepdim=True)
    normalized = centered / radius.unsqueeze(-1)
    expected, _ = backbone(normalized)

    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "variant",
    [
        "no_relative_key",
        "uniform_attention",
        "neighbor_value",
        "static_second_graph",
        "mean_pool",
    ],
)
def test_component_ablation_forward_contract(variant: str) -> None:
    model = build_backbone(variant).eval()
    embedding, norm = model(torch.randn(2, 16, 2))
    assert embedding.shape == (2, 128)
    assert norm.shape == (2, 1)
    assert torch.isfinite(embedding).all()
