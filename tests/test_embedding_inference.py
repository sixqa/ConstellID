from types import SimpleNamespace

import numpy as np

from constellid.inference.embedder import OnnxPointEmbedder


class _FakeEmbeddingSession:
    def get_inputs(self):
        return [SimpleNamespace(name="points")]

    def get_outputs(self):
        return [SimpleNamespace(name="embedding")]

    def run(self, output_names, inputs):
        assert output_names == ["embedding"]
        assert inputs["points"].shape == (1, 120, 2)
        return [np.ones((1, 128), dtype=np.float32)]


def test_onnx_point_embedder_contract() -> None:
    embedder = OnnxPointEmbedder("unused.onnx", session=_FakeEmbeddingSession())

    output = embedder.embed(np.arange(240, dtype=np.float32).reshape(120, 2))

    assert output.shape == (1, 128)
    assert output.dtype == np.float32
