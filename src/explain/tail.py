"""Store the differentiable graph once, reusing the INT8 model's largest matrices."""

import gzip
from io import BytesIO
import json
import numpy as np
import onnx
from onnx import numpy_helper
import torch


def _initializers(source):
    model = onnx.load_model_from_string(source)
    return {v.name: v for v in model.graph.initializer}


def save_tail(traced, fp, quant, path):
    """Match by exact FP32 value, never by export order or guessed node IDs."""
    weights = _initializers(fp.read_bytes())
    packed = _initializers(quant.read_bytes())
    mapping = {}
    # The trace shares tensors with the source model. Work on a private copy.
    stream = BytesIO()
    torch.jit.save(traced, stream)
    graph = torch.jit.load(BytesIO(stream.getvalue()))
    with torch.no_grad():
        for name, parameter in graph.named_parameters():
            if parameter.numel() < 100_000:
                continue
            array = parameter.numpy()
            for key, value in weights.items():
                if key + "_quantized" not in packed:
                    continue
                for transpose in [False, True] if array.ndim == 2 else [False]:
                    expected = array.T if transpose else array
                    if tuple(value.dims) == expected.shape and np.array_equal(
                        numpy_helper.to_array(value), expected
                    ):
                        mapping[name] = [key, transpose]
                        parameter.zero_()
                        break
                if name in mapping:
                    break
    if len(mapping) < 24:
        raise RuntimeError("Linear weight sharing failed. Check ONNX export versions.")
    archive = BytesIO()
    torch.jit.save(graph, archive, _extra_files={"shared.json": json.dumps(mapping)})
    path.write_bytes(gzip.compress(archive.getvalue(), compresslevel=1, mtime=0))


def load_tail(compressed, model_bytes):
    """Use only artifacts from a trusted local export, after checking their digests."""
    extra = {"shared.json": ""}
    graph = torch.jit.load(
        BytesIO(gzip.decompress(compressed)), map_location="cpu", _extra_files=extra
    )
    weights = _initializers(model_bytes)
    params = dict(graph.named_parameters())
    with torch.no_grad():
        for name, (key, transpose) in json.loads(extra["shared.json"]).items():
            q, z, s = [
                numpy_helper.to_array(weights[key + suffix])
                for suffix in ("_quantized", "_zero_point", "_scale")
            ]
            array = (q.astype(np.float32) - z) * s
            params[name].copy_(torch.from_numpy(array.T if transpose else array))
    for parameter in graph.parameters():
        parameter.requires_grad_(False)
    return graph.eval()
