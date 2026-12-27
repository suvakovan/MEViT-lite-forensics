import numpy as np
import torch
from src.models.compact_mevit import CompactMEViT
from src.models.srm_layer import SRMLayer
from src.data.augmentations import transforms
from src.training.losses import MEViTLoss


def test_filters():
    layer = SRMLayer()
    assert not list(layer.parameters())
    assert layer.filters.sum((1, 2, 3)).abs().max() < 1e-6
    assert layer(torch.ones(2, 3, 20, 20)).abs().max() < 1e-4
    assert layer(torch.rand(2, 3, 20, 20)).abs().max() <= 3


def test_transforms():
    for training in [True, False]:
        x = transforms(training)(image=np.zeros((224, 224, 3), np.uint8))["image"]
        assert x.shape == (3, 224, 224) and x.dtype == torch.float32


from src.training.losses import patch_loss, coral
from src.data.augmentations import training_views
import pytest


def test_training():
    model = CompactMEViT("efficientnet_b2")
    outputs = model(torch.rand(4, 3, 224, 224))
    assert [tuple(x.shape) for x in outputs] == [(4, 1), (4, 49, 512), (4, 512)]
    loss = MEViTLoss()(*outputs, torch.tensor([0, 1, 0, 1]), torch.tensor([0, 0, 1, 1]))
    loss.backward()
    for p in [model.tail.head.weight, model.tail.cls_token, model.rgb.conv_stem.weight]:
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_math():
    labels = torch.tensor([0, 1, 0, 1])
    domains = torch.tensor([0, 0, 1, 1])
    patches = torch.randn(4, 49, 2)
    z = torch.nn.functional.normalize(patches, dim=-1)
    r, f = z[labels == 0].flatten(0, 1), z[labels == 1].flatten(0, 1)
    compact = (1 - r @ r.T)[torch.triu(torch.ones(98, 98, dtype=torch.bool), 1)].mean()
    expected = compact + (r @ f.T).relu().mean()
    torch.testing.assert_close(patch_loss(patches, labels), expected)
    cls = torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 0.0], [0.0, 2.0]])
    torch.testing.assert_close(coral(cls, domains), torch.tensor(0.5))
    total = MEViTLoss()(torch.zeros(4, 1), patches, cls, labels, domains)
    torch.testing.assert_close(total, torch.tensor(2.0).log() + 0.5 * expected + 0.25)
    with pytest.raises(ValueError):
        coral(cls, labels * 0)
    with pytest.raises(ValueError):
        patch_loss(patches, labels * 0)


def test_views():
    img = np.random.default_rng(9).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    a, b = training_views(88)(img)
    assert not torch.equal(a, b)
    c, d = training_views(88)(img)
    assert torch.equal(a, c) and torch.equal(b, d)
