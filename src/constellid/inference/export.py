"""Single-file ONNX export for the complete point-set embedding graph."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from constellid.models.edge_gat import PointSetEmbedding


def dense_knn_graph(features: torch.Tensor, k: int) -> torch.Tensor:
    """Build a source-to-target KNN graph using ONNX-standard tensor operators."""

    point_count = features.shape[0]
    offsets = features.unsqueeze(1) - features.unsqueeze(0)
    distances = torch.sum(offsets * offsets, dim=-1)
    point_ids = torch.arange(point_count, device=features.device)
    self_mask = point_ids.unsqueeze(0) == point_ids.unsqueeze(1)
    distances = distances.masked_fill(self_mask, torch.finfo(features.dtype).max)
    neighbors = torch.topk(
        distances,
        k,
        dim=1,
        largest=False,
        sorted=True,
    ).indices
    targets = torch.arange(point_count, device=features.device)
    targets = targets.unsqueeze(1).expand(-1, k)
    return torch.stack((neighbors.reshape(-1), targets.reshape(-1)), dim=0)


class EndToEndPointEmbedding(nn.Module):
    """Normalize 120 points, construct both KNN graphs, and return an embedding."""

    def __init__(self, backbone: PointSetEmbedding, *, num_points: int = 120) -> None:
        super().__init__()
        self.num_points = num_points
        self.first_k = backbone.first_k
        self.second_k = backbone.second_k
        self.conv1 = backbone.conv1
        self.conv2 = backbone.conv2
        self.fusion = backbone.fusion
        self.gate_nn = backbone.global_att_pool.gate_nn
        self.fc_embedding = backbone.fc_embedding

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        # Deployment is deliberately batch-one with a fixed (1, 120, 2) input.
        features = points[0]
        centered = features - torch.mean(features, dim=0, keepdim=True)
        # ReduceL2 matches PyTorch/NumPy normalization more reliably than an
        # expanded square-sum-sqrt graph around exactly tied KNN distances.
        radius = torch.linalg.vector_norm(centered, ord=2, dim=1).max()
        normalized = centered / radius.clamp_min(torch.finfo(features.dtype).eps)

        edge1 = dense_knn_graph(normalized, self.first_k)
        feature1 = self.conv1(normalized, edge1)
        edge2 = dense_knn_graph(feature1, self.second_k)
        feature2 = self.conv2(feature1, edge2)

        fused = self.fusion(torch.cat([feature1, feature2], dim=1))
        attention = torch.softmax(self.gate_nn(fused), dim=0)
        pooled = torch.sum(attention * fused, dim=0, keepdim=True)
        embedding = self.fc_embedding(pooled)
        norm = torch.linalg.vector_norm(embedding, ord=2, dim=-1, keepdim=True)
        return embedding / norm.clamp_min(torch.finfo(embedding.dtype).eps)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_embedding_onnx(
    backbone: PointSetEmbedding,
    output_dir: str | Path,
    *,
    num_points: int = 120,
    opset: int = 18,
    seed: int = 42,
    checkpoint_path: str | Path | None = None,
) -> dict[str, object]:
    """Export and numerically validate one complete batch-one ONNX model."""

    import onnx
    import onnxruntime as ort

    if num_points != 120:
        raise ValueError(f"ConstellID ONNX export requires exactly 120 points, got {num_points}")
    if backbone.first_k >= num_points or backbone.second_k >= num_points:
        raise ValueError("KNN neighbor counts must be smaller than the point count")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "edgegat_embedding.onnx"
    manifest_path = output_dir / "export_manifest.json"

    backbone = backbone.eval().cpu()
    export_model = EndToEndPointEmbedding(backbone, num_points=num_points).eval()

    torch.manual_seed(seed)
    points = torch.randn(1, num_points, backbone.input_dim, dtype=torch.float32)
    with torch.no_grad():
        onnx_graph_reference = export_model(points)
        centered = points - points.mean(dim=1, keepdim=True)
        radius = torch.linalg.vector_norm(centered, dim=2).amax(dim=1, keepdim=True)
        normalized = centered / radius.unsqueeze(-1).clamp_min(
            torch.finfo(points.dtype).eps
        )
        backbone_reference, _ = backbone(normalized)

    pytorch_diff = float(
        torch.max(torch.abs(onnx_graph_reference - backbone_reference))
    )
    if pytorch_diff > 1e-6:
        raise RuntimeError(
            f"end-to-end graph differs from backbone: {pytorch_diff:.3e}"
        )

    torch.onnx.export(
        export_model,
        points,
        model_path,
        input_names=["points"],
        output_names=["embedding"],
        dynamic_axes={"points": {1: "num_points"}},
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(model_path))

    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    ort_embedding = session.run(
        ["embedding"],
        {"points": points.numpy()},
    )[0]
    onnxruntime_diff = float(
        np.max(np.abs(ort_embedding - backbone_reference.numpy()))
    )
    if onnxruntime_diff > 1e-4:
        raise RuntimeError(
            f"ONNX Runtime differs from PyTorch: {onnxruntime_diff:.3e}"
        )

    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    manifest: dict[str, object] = {
        "format": "constellid-edgegat-end-to-end",
        "opset": opset,
        "model": model_path.name,
        "input_name": "points",
        "input_shape": [1, num_points, backbone.input_dim],
        "input_dtype": "float32",
        "normalization": "center_and_unit_radius",
        "first_k": backbone.first_k,
        "second_k": backbone.second_k,
        "output_name": "embedding",
        "output_shape": [1, int(backbone_reference.shape[1])],
        "output_normalization": "l2",
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "checkpoint_sha256": (
            _sha256(checkpoint) if checkpoint is not None else None
        ),
        "model_sha256": _sha256(model_path),
        "pytorch_graph_diff": pytorch_diff,
        "onnxruntime_diff": onnxruntime_diff,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


__all__ = [
    "EndToEndPointEmbedding",
    "dense_knn_graph",
    "export_embedding_onnx",
]
