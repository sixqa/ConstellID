"""Point-constellation preprocessing and embedding inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray

from constellid.data.preprocessing import (
    normalize_unit_radius,
    normalize_zscore,
    sample_fixed_points,
)


class PointEmbedder:
    """Apply the exact preprocessing contract before model inference."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: str = "cpu",
        fixed_points: int = 120,
        normalization: str = "unit_radius",
        seed: int = 42,
    ) -> None:
        if normalization not in {"unit_radius", "zscore"}:
            raise ValueError(f"unknown normalization: {normalization}")
        self.model = model.eval().to(device)
        self.device = torch.device(device)
        self.fixed_points = fixed_points
        self.normalization = normalization
        self.seed = seed

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        **kwargs,
    ) -> PointEmbedder:
        from constellid.training.checkpoint import load_backbone_checkpoint

        model = load_backbone_checkpoint(
            checkpoint,
            map_location="cpu",
        )
        return cls(model, **kwargs)

    def preprocess(self, points: ArrayLike) -> torch.Tensor:
        sampled = sample_fixed_points(
            points,
            self.fixed_points,
            rng=np.random.default_rng(self.seed),
        )
        if self.normalization == "unit_radius":
            sampled = normalize_unit_radius(sampled)
        else:
            sampled = normalize_zscore(sampled)
        return torch.as_tensor(sampled, dtype=torch.float32).unsqueeze(0)

    @torch.inference_mode()
    def embed(self, points: ArrayLike) -> NDArray[np.float32]:
        tensor = self.preprocess(points).to(self.device)
        output = self.model(tensor)
        embeddings = output[0] if isinstance(output, tuple) else output
        return embeddings.detach().cpu().numpy().astype(np.float32, copy=False)


class OnnxPointEmbedder:
    """Run the complete single-file point-embedding ONNX model."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        fixed_points: int = 120,
        seed: int = 42,
        providers: list[str] | None = None,
        session=None,
    ) -> None:
        if fixed_points != 120:
            raise ValueError("the exported embedding model requires exactly 120 points")
        self.model_path = Path(model_path)
        self.fixed_points = fixed_points
        self.seed = seed

        if session is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.log_severity_level = 3
            session = ort.InferenceSession(
                str(self.model_path),
                sess_options=options,
                providers=providers or ["CPUExecutionProvider"],
            )
        self.session = session

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or inputs[0].name != "points":
            raise ValueError("embedding ONNX must expose one 'points' input")
        if len(outputs) != 1 or outputs[0].name != "embedding":
            raise ValueError("embedding ONNX must expose one 'embedding' output")

    def preprocess(self, points: ArrayLike) -> NDArray[np.float32]:
        sampled = sample_fixed_points(
            points,
            self.fixed_points,
            rng=np.random.default_rng(self.seed),
        )
        return np.ascontiguousarray(sampled[None], dtype=np.float32)

    def embed(self, points: ArrayLike) -> NDArray[np.float32]:
        embedding = self.session.run(
            ["embedding"],
            {"points": self.preprocess(points)},
        )[0]
        return np.asarray(embedding, dtype=np.float32)


__all__ = ["OnnxPointEmbedder", "PointEmbedder"]
