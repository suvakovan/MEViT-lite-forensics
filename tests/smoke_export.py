"""Manual CPU test. Run with python -m tests.smoke_export from the project root."""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import onnx
import torch
from src.models.compact_mevit import CompactMEViT
from src.export.quantize_onnx import export, session


def smoke(folder, backbone):
    torch.manual_seed(7)
    m = CompactMEViT(backbone).eval().requires_grad_(False)
    print(backbone, sum(p.numel() for p in m.parameters()))
    fp, q = export(m, folder)
    graph = onnx.load(fp)
    assert graph.opset_import[0].version == 17
    assert [node.name for node in graph.graph.input] == ["rgb"]
    assert [node.name for node in graph.graph.output] == ["logit", "feat_map"]
    for tensor in [*graph.graph.input, *graph.graph.output]:
        assert tensor.type.tensor_type.shape.dim[0].dim_param == "batch"
    weights = {item.name: item for item in graph.graph.initializer}
    frozen = weights["tail.noise.0.filters"]
    np.testing.assert_array_equal(onnx.numpy_helper.to_array(frozen), m.tail.noise[0].filters.numpy())
    assert any(node.op_type == "Conv" and frozen.name in node.input for node in graph.graph.node)
    del weights, graph, frozen
    tail_path = folder / "gradcam_tail.pt.gz"
    print("INT8, FP32 tail bytes", q.stat().st_size, tail_path.stat().st_size)
    from src.explain.tail import load_tail

    tail = load_tail(tail_path.read_bytes(), q.read_bytes())
    a, b = session(fp), session(q)
    assert [o.name for o in b.get_outputs()] == ["logit", "feat_map"]
    for n in [1, 2]:
        x = torch.rand(n, 3, 224, 224, requires_grad=True)
        captured = []
        hook = m.rgb.blocks[-1].register_forward_hook(
            lambda mod, inputs, out: captured.append(out)
        )
        logit, fmap = m(x)
        hook.remove()
        assert captured[0] is fmap and fmap.shape[2:] == (7, 7)
        grad = torch.autograd.grad(logit.sum(), fmap)[0]
        f = fmap.detach().requires_grad_()
        out = tail(x.detach(), f)[0]
        assert (logit - out).abs().max() < 0.1
        approx = torch.autograd.grad(out.sum(), f)[0]
        similarity = (
            torch.nn.functional.cosine_similarity(grad.flatten(1), approx.flatten(1))
            .min()
            .item()
        )
        print("gradient cosine", similarity)
        assert similarity > 0.95
        data = {"rgb": x.detach().numpy()}
        outputs = a.run(None, data)
        for expected, actual in zip((logit, fmap), outputs, strict=True):
            np.testing.assert_allclose(
                expected.detach().numpy(), actual, atol=1e-4, rtol=1e-5
            )
        score, feat = b.run(None, data)
        assert score.shape == (n, 1) and feat.shape == tuple(fmap.shape)
        assert np.isfinite(score).all() and np.isfinite(feat).all()
        print("passed", n, feat.shape)


if __name__ == "__main__":
    with TemporaryDirectory() as d:
        for name in ["efficientnet_b4", "efficientnet_b2"]:
            smoke(Path(d), name)
