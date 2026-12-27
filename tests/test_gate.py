import numpy as np
import pytest
import torch
from src.export import quantize_onnx as q


def test_gate(tmp_path, monkeypatch):
    path = tmp_path / "weights"
    path.write_bytes(b"fixture")
    x = np.stack([np.zeros((3, 224, 224)), np.ones((3, 224, 224))]).astype("float32")
    y = np.array([0, 1])

    class Fixture:
        sign = 1

        def run(self, _, feeds):
            return [feeds["rgb"][:, 0, 0, 0] * self.sign]

    original, quantized = Fixture(), Fixture()
    monkeypatch.setattr(q, "session", lambda p: quantized if p == path else original)

    def model(t):
        return [t[:, 0, 0, 0]]

    assert q.validate(model, None, path, x, y)["flip_int8_auc"] == 1
    quantized.sign = -1
    with pytest.raises(ValueError, match="AUC gate"):
        q.validate(model, None, path, x, y)
    with pytest.raises(AssertionError):
        q.validate(lambda t: [torch.ones(len(t))], None, path, x, y)
