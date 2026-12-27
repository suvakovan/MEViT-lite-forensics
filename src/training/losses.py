"""Project-specific binary adaptation. Domains 0 = clean, 1 = compressed."""

import torch
from torch import nn
from torch.nn import functional as F


def patch_loss(patches, labels):
    """Mean real-real distance + mean real-fake cosine hinge at zero."""
    z = F.normalize(patches.float(), dim=-1, eps=1e-8)
    real = z[labels == 0].flatten(0, 1)
    fake = z[labels == 1].flatten(0, 1)
    n = len(real)
    if n < 2 or not len(fake):
        raise ValueError("PDL requires both real and fake faces in the batch")
    # Sum of off-diagonal dot products, without constructing an N x N matrix.
    similarity = (real.sum(0).square().sum() - real.square().sum()) / (n * (n - 1))
    compact = (1 - similarity).clamp_min(0)
    separate = F.relu(real @ fake.T).mean()
    return compact + separate


def coral(cls, domains):
    """Squared Frobenius distance of unbiased sample covariances / (4 D²)."""

    def covariance(a):
        if len(a) < 2:
            raise ValueError("CORAL needs at least two examples per domain")
        centered = a - a.mean(0)
        return centered.T @ centered / (len(a) - 1)

    clean = covariance(cls[domains == 0].float())
    compressed = covariance(cls[domains == 1].float())
    return (clean - compressed).square().mean() / 4


class MEViTLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logit, patches, cls, labels, domains):
        b = len(logit)
        if (
            logit.shape != (b, 1)
            or cls.ndim != 2
            or len(cls) != b
            or patches.shape != (b, 49, cls.shape[-1])
        ):
            raise ValueError("Expected [B,1], [B,49,D], [B,D]")
        labels = labels.reshape(-1)
        domains = domains.reshape(-1)
        for field in (labels, domains):
            if field.numel() != b or not ((field == 0) | (field == 1)).all():
                raise ValueError("Each image needs a binary label and domain")
        with torch.autocast(device_type=logit.device.type, enabled=False):
            bce = self.bce(logit.float(), labels.float()[:, None])
            return bce + 0.5 * patch_loss(patches, labels) + 0.5 * coral(cls, domains)
