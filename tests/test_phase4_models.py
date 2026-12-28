"""Phase 4 CPU contracts with synthetic inputs and offline weights."""
from io import BytesIO
import socket

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from src.data.augmentations import preprocess_for_onnx
from src.data.labels import HF_STARTER, FFPP, binary_label
from src.models.compact_mevit import (
    CompactMEViT, Block, SRMNoiseBranch, count_parameters, parameter_breakdown,
)
from src.models.srm_layer import SRMLayer, SRMFilterLayer
from src.training.losses import (
    CompositeMEViTLoss, DomainAlignmentLoss, MEViTLoss, PatchDistanceLoss, coral, patch_loss,
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("Unexpected network or pretrained weight request")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket, "getaddrinfo", reject)
    monkeypatch.setattr(torch.hub, "download_url_to_file", reject)


def test_canonical_filters():
    srm = SRMFilterLayer()
    assert SRMFilterLayer is SRMLayer
    assert set(dict(srm.named_buffers())) == {"filters"}
    assert not list(srm.parameters()) and not srm.filters.requires_grad
    assert srm.state_dict()["filters"].dtype == torch.float32
    assert srm.filters.shape == (3, 1, 5, 5)
    kernels = torch.zeros(3, 5, 5)
    kernels[0, 1:4, 1:4] = torch.tensor([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]])
    kernels[1] = torch.tensor([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2],
                               [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]])
    kernels[2, 2, 1:4] = torch.tensor([1, -2, 1])
    torch.testing.assert_close(srm.filters[:, 0], kernels / torch.tensor([4, 12, 2])[:, None, None])
    assert srm.filters.sum((1, 2, 3)).abs().max() < 1e-6


def test_noise_optimizer_and_reflect():
    noise = SRMNoiseBranch()
    original = noise[0].filters.clone()
    x = torch.rand(2, 3, 224, 224)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        residual = noise[0](x)
        assert residual.dtype == torch.float32
        assert noise[0](torch.full_like(x, 0.5)).abs().max() < 1e-4
    assert residual.shape == x.shape and residual.abs().max() == 3
    assert residual.std() > 0
    impulse = torch.zeros(1, 3, 9, 9)
    impulse[:, :, 4, 4] = 1 / 255
    torch.testing.assert_close(noise[0](impulse)[0, :, 2:7, 2:7], original[:, 0])
    optimizer = torch.optim.SGD(noise.parameters(), lr=0.01)
    before = noise[1][0].weight.detach().clone()
    features = noise(x)
    assert features.shape == (2, 128, 7, 7)
    features.square().mean().backward()
    optimizer.step()
    assert not torch.equal(before, noise[1][0].weight)
    assert torch.equal(original, noise[0].filters)


@pytest.mark.parametrize("name,channels,head,low,high", [
    ("efficientnet_b4", 448, 1792, 40, 60), ("efficientnet_b2", 352, 1408, 25, 40)])
@pytest.mark.parametrize("use_srm", [True, False])
def test_architecture(name, channels, head, low, high, use_srm):
    model = CompactMEViT(backbone_name=name, pretrained=False, use_srm=use_srm).eval()
    stats = count_parameters(model)
    breakdown = parameter_breakdown(model)
    print(name, use_srm, stats, breakdown)
    assert stats["total"] == sum(breakdown.values()) == sum(p.numel() for p in model.parameters())
    assert stats["frozen"] == 0 and stats["trainable"] == stats["total"]
    assert low <= stats["total_millions"] <= high
    assert len(model.tail.encoder) == 7 and isinstance(model.tail.encoder[-1], nn.LayerNorm)
    assert all(isinstance(block, Block) and block.num_heads == 8 for block in model.tail.encoder[:-1])
    assert model.tail.fuse[0].in_channels == head + (128 if use_srm else 0)
    assert model.tail.pos.shape == (1, 50, 512)
    assert (model.tail.noise is not None) == use_srm
    assert any(isinstance(m, SRMLayer) for m in model.modules()) == use_srm
    raw = np.random.default_rng(7).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    x = torch.from_numpy(preprocess_for_onnx(raw))
    seen = {}
    def capture(module, args, result):
        seen["map"] = result
    def stem(module, args):
        seen["stem"] = args[0]
    def noise(module, args):
        seen["noise"] = args[0]
    hooks = [model.rgb.blocks[-1].register_forward_hook(capture),
             model.rgb.conv_stem.register_forward_pre_hook(stem)]
    if use_srm:
        hooks.append(model.tail.noise.register_forward_pre_hook(noise))
    out = model(x, return_all=True)
    for hook in hooks:
        hook.remove()
    assert set(out) == {"logit", "feat_map", "patch_tokens", "cls_token"}
    assert out["feat_map"] is seen["map"]
    assert out["feat_map"].shape == (1, channels, 7, 7)
    assert out["patch_tokens"].shape == (1, 49, 512)
    assert out["cls_token"].shape == (1, 512)
    assert out["logit"].shape == (1, 1)
    torch.testing.assert_close(seen["stem"], (x - model.mean) / model.std)
    if use_srm:
        assert seen["noise"] is x
    grad = torch.autograd.grad(out["logit"].sum(), seen["map"])[0]
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    with torch.no_grad():
        logit, fmap = model(x)
        assert torch.equal(logit, out["logit"]) and torch.equal(fmap, out["feat_map"])
        logits, maps = model(x.repeat(2, 1, 1, 1))
        assert logits.shape == (2, 1) and maps.shape == (2, channels, 7, 7)
        if not use_srm:
            model.train()
            assert len(model(x)) == 3 and len(model(x, return_all=False)) == 2


@pytest.mark.parametrize("config", [
    dict(backbone="resnet50"), dict(backbone="efficientnet_b4", backbone_name="efficientnet_b2"),
    dict(embed_dim=0), dict(embed_dim=513), dict(num_heads=0), dict(vit_depth=-1),
    dict(dropout=1), dict(dropout=-0.1), dict(mlp_ratio=float("nan")), dict(srm_channels=0),
])
def test_invalid_config(config):
    with pytest.raises(ValueError):
        CompactMEViT(**config)


def test_config_and_strict_checkpoint_roundtrip():
    config = dict(embed_dim=96, vit_depth=2, num_heads=3, mlp_ratio=2, dropout=0.2, srm_channels=16)
    m = CompactMEViT("efficientnet_b2", False, **config).eval()
    assert m.tail.encoder[0].mlp[1].out_features == 192
    assert m.tail.encoder[0].drop.p == 0.2 and len(m.tail.encoder) == 3
    assert m.tail.noise[3][0].out_channels == 16
    stream = BytesIO()
    torch.save(m.state_dict(), stream)
    stream.seek(0)
    restored = CompactMEViT(backbone="efficientnet_b2", **config).eval()
    restored.load_state_dict(torch.load(stream, weights_only=True, map_location="cpu"), strict=True)
    x = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        assert torch.equal(m(x)[0], restored(x)[0])
    restored.rgb.requires_grad_(False)
    assert count_parameters(restored)["frozen"] == count_parameters(restored.rgb)["total"]


def inputs():
    return (torch.randn(4, 1, requires_grad=True), torch.randn(4, 49, 8, requires_grad=True),
            torch.randn(4, 8, requires_grad=True), torch.tensor([0, 1, 0, 1]), torch.tensor([0, 0, 1, 1]))


def test_pairwise_reference_and_chunk_gradients():
    _, patches, _, labels, _ = inputs()
    z = F.normalize(patches, dim=-1, eps=1e-8)
    r, f = z[labels == 0].flatten(0, 1), z[labels == 1].flatten(0, 1)
    mask = ~torch.eye(len(r), dtype=torch.bool)
    reference = (1 - r @ r.T)[mask].mean() + (r @ f.T).relu().mean()
    chunked = PatchDistanceLoss(chunk_size=17)(patches, labels)
    torch.testing.assert_close(chunked, reference)
    torch.testing.assert_close(torch.autograd.grad(chunked, patches)[0],
                               torch.autograd.grad(reference, patches)[0])


def test_cosine_extremes():
    patches = torch.ones(2, 49, 4)
    labels = torch.tensor([0, 1])
    assert patch_loss(patches, labels) == 1
    patches[1].neg_()
    assert patch_loss(patches, labels) == 0
    patches.zero_().requires_grad_()
    loss = patch_loss(patches, labels)
    loss.backward()
    assert loss == 1 and torch.isfinite(patches.grad).all()


def test_domain_covariance_reference():
    x = torch.randn(6, 7, requires_grad=True)
    domains = torch.tensor([0, 0, 0, 1, 1, 1])
    diff = torch.cov(x[:3].T) - torch.cov(x[3:].T)
    loss = DomainAlignmentLoss()(x, domains)
    torch.testing.assert_close(loss, diff.square().sum() / (4 * 7**2))
    assert loss > 0
    assert coral(torch.cat([x[:3], x[:3] + 1]), domains) < 1e-10


@pytest.mark.parametrize("weights", [(0.5, 0.5), (0.0, 0.0), (1.0, 0.2)])
def test_composite_autocast_and_legacy(weights):
    x, p, c, y, d = inputs()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        total, metrics = CompositeMEViTLoss(*weights)(x, p, c, y[:, None], d)
    bce = F.binary_cross_entropy_with_logits(x, y.float()[:, None])
    expected = bce + weights[0] * patch_loss(p, y) + weights[1] * coral(c, d)
    torch.testing.assert_close(total, expected)
    assert total.dtype == torch.float32 and total.ndim == 0
    assert metrics == dict(bce=bce.item(), pdl=patch_loss(p, y).item(),
                           dal=coral(c, d).item(), total=total.item())
    assert all(type(v) is float for v in metrics.values())
    total.backward()
    assert all(torch.isfinite(t.grad).all() for t in (x, p, c))
    old = MEViTLoss()(x, p, c, y, d)
    assert old.ndim == 0 and old.requires_grad


@pytest.mark.parametrize("index,bad", [(3, [0, 1, 2, 1]), (4, [0, 2, 1, 1]),
                                       (3, [1]*4), (4, [0, 0, 0, 1])])
def test_strict_batches(index, bad):
    args = list(inputs())
    args[index] = torch.tensor(bad)
    with pytest.raises(ValueError):
        CompositeMEViTLoss()(*args)


@pytest.mark.parametrize("field", range(5))
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite(field, bad):
    args = list(inputs())
    args[field] = args[field].detach().float().clone()
    args[field].view(-1)[0] = bad
    with pytest.raises(ValueError, match="nonfinite"):
        CompositeMEViTLoss()(*args)


def test_backward_all_paths():
    m = CompactMEViT("efficientnet_b2").train()
    filters = m.tail.noise[0].filters.clone()
    outputs = m(torch.rand(4, 3, 224, 224))
    assert [tuple(t.shape) for t in outputs] == [(4, 1), (4, 49, 512), (4, 512)]
    loss, metrics = CompositeMEViTLoss()(*outputs, torch.tensor([0, 1, 0, 1]), torch.tensor([0, 0, 1, 1]))
    loss.backward()
    for p in (m.rgb.conv_stem.weight, m.tail.noise[1][0].weight, m.tail.encoder[0].qkv[1].weight,
              m.tail.head.weight, m.tail.cls_token):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    assert torch.equal(m.tail.noise[0].filters, filters)
    assert [binary_label(HF_STARTER, i) for i in [0, 1]] == [1, 0]
    assert [binary_label(FFPP, i) for i in [0, 1]] == [0, 1]


@pytest.mark.parametrize("field,shape", [(0,(4,)), (1,(4,48,8)), (2,(4,9)), (3,(2,2)), (4,(1,4))])
def test_incompatible_shapes(field, shape):
    args = list(inputs())
    args[field] = torch.zeros(shape)
    with pytest.raises(ValueError, match="Expected"):
        CompositeMEViTLoss()(*args)


def test_device_mismatch():
    args = list(inputs())
    args[-1] = torch.empty(4, device="meta")
    with pytest.raises(ValueError, match="device"):
        CompositeMEViTLoss()(*args)


def test_nonfinite_covariance_output():
    _, _, cls, _, domains = inputs()
    with pytest.raises(FloatingPointError, match="DAL"):
        coral(cls * 1e30, domains)


def test_low_precision_inputs_preserve_graph():
    logits, patches, cls, y, d = inputs()
    half_inputs = [t.detach().half().requires_grad_() for t in (logits, patches, cls)]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        total, metrics = CompositeMEViTLoss(chunk_size=21)(*half_inputs, y, d)
    assert total.dtype == torch.float32
    total.backward()
    for t in half_inputs:
        assert t.grad.dtype == torch.float16 and torch.isfinite(t.grad).all()
        assert t.grad.abs().sum() > 0
