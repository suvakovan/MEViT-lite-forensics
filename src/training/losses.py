"""MEViT project binary adaptations. Compression domains are original=0, compressed=1."""
import math
from numbers import Real

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _check_tensor(value, name, device, *, binary=False):
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be a tensor")
    if value.device != device:
        raise ValueError(f"{name} must be on {device}")
    if value.is_complex() or (not binary and not value.is_floating_point()):
        raise ValueError(f"{name} must contain real floating-point features")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains nonfinite values (NaN or Inf)")
    if binary and not ((value == 0) | (value == 1)).all():
        raise ValueError(f"{name} must be binary (0 or 1)")


def _finite(value, name):
    if not torch.isfinite(value):
        raise FloatingPointError(f"Nonfinite {name} loss")
    return value


def _separation_sum(real, fake):
    return F.relu(real @ fake.T).sum()


def patch_loss(patches, labels, chunk_size=None):
    """Off-diagonal real cosine distance plus real/fake positive cosine."""
    if not isinstance(patches, torch.Tensor) or patches.ndim != 3 or patches.shape[1] != 49 or not patches.shape[2]:
        raise ValueError("Expected patch tokens [B,49,D] with D > 0")
    if chunk_size is not None and (type(chunk_size) is not int or chunk_size <= 0):
        raise ValueError("chunk_size must be a positive integer or None")
    b = len(patches)
    _check_tensor(patches, "patches", patches.device)
    _check_tensor(labels, "labels", patches.device, binary=True)
    if labels.shape not in ((b,), (b, 1)):
        raise ValueError("Expected labels [B] or [B,1]")
    labels = labels.reshape(-1)
    with torch.autocast(device_type=patches.device.type, enabled=False):
        z = F.normalize(patches.float(), dim=-1, eps=1e-8)
        real = z[labels == 0].flatten(0, 1)
        fake = z[labels == 1].flatten(0, 1)
        n = len(real)
        if n < 2 or not len(fake):
            raise ValueError("PDL requires both real and fake faces in the batch")
        # Sum off-diagonal dot products without a quadratic real-real matrix.
        similarity = (real.sum(0).square().sum() - real.square().sum()) / (n * (n - 1))
        compact = (1 - similarity).clamp_min(0)
        if chunk_size is None or chunk_size >= n:
            separate = _separation_sum(real, fake)
        else:
            # Recompute each hinge mask in backward instead of retaining all chunks.
            separate = sum(checkpoint(_separation_sum, part, fake, use_reentrant=False)
                           for part in real.split(chunk_size))
        return _finite(compact + separate / (n * len(fake)), "PDL")


def coral(cls, domains):
    """Squared Frobenius distance of unbiased sample covariances / (4 D squared)."""
    if not isinstance(cls, torch.Tensor) or cls.ndim != 2 or not cls.shape[1]:
        raise ValueError("Expected CLS tokens [B,D] with D > 0")
    b = len(cls)
    _check_tensor(cls, "cls", cls.device)
    _check_tensor(domains, "domains", cls.device, binary=True)
    if domains.shape not in ((b,), (b, 1)):
        raise ValueError("Expected domains [B] or [B,1]")
    domains = domains.reshape(-1)

    def covariance(a):
        if len(a) < 2:
            raise ValueError("CORAL needs at least two examples per domain")
        centered = a - a.mean(0)
        return centered.T @ centered / (len(a) - 1)

    with torch.autocast(device_type=cls.device.type, enabled=False):
        clean = covariance(cls[domains == 0].float())
        compressed = covariance(cls[domains == 1].float())
        return _finite((clean - compressed).square().mean() / 4, "DAL")


class PatchDistanceLoss(nn.Module):
    def __init__(self, chunk_size=None):
        super().__init__()
        self.chunk_size = chunk_size

    def forward(self, patch_tokens, labels):
        return patch_loss(patch_tokens, labels, self.chunk_size)


class DomainAlignmentLoss(nn.Module):
    def forward(self, cls_tokens, domain_ids):
        return coral(cls_tokens, domain_ids)


class MEViTLoss(nn.Module):
    """Scalar notebook API. Both classes and at least two views per domain are required."""

    def __init__(self, lambda_pdl=0.5, lambda_dal=0.5, chunk_size=None):
        super().__init__()
        for weight in (lambda_pdl, lambda_dal):
            if isinstance(weight, bool) or not isinstance(weight, Real) or not math.isfinite(weight) or weight < 0:
                raise ValueError("Loss coefficients must be finite and nonnegative")
        self.lambda_pdl, self.lambda_dal = lambda_pdl, lambda_dal
        self.bce = nn.BCEWithLogitsLoss()
        self.pdl = PatchDistanceLoss(chunk_size)
        self.dal = DomainAlignmentLoss()

    def _components(self, logit, patches, cls, labels, domains):
        if not all(isinstance(t, torch.Tensor) for t in (logit, patches, cls, labels, domains)):
            raise ValueError("All loss inputs must be tensors")
        if logit.ndim != 2 or logit.shape[1] != 1:
            raise ValueError("Expected logit [B,1]")
        b = len(logit)
        if cls.ndim != 2 or len(cls) != b or patches.shape != (b, 49, cls.shape[-1]):
            raise ValueError("Expected [B,1], [B,49,D], [B,D]")
        if any(t.device != logit.device for t in (patches, cls, labels, domains)):
            raise ValueError("All loss inputs must be on the same device")
        _check_tensor(logit, "logit", logit.device)
        with torch.autocast(device_type=logit.device.type, enabled=False):
            pdl = self.pdl(patches, labels)
            dal = self.dal(cls, domains)
            bce = self.bce(logit.float(), labels.float().reshape(b, 1))
            total = bce + self.lambda_pdl * pdl + self.lambda_dal * dal
            return dict(bce=bce, pdl=pdl, dal=dal, total=_finite(total, "composite"))

    def forward(self, logit, patches, cls, labels, domains):
        return self._components(logit, patches, cls, labels, domains)["total"]


class CompositeMEViTLoss(MEViTLoss):
    """Differentiable objective plus detached Python scalars for logging."""

    def forward(self, logits, patch_tokens, cls_tokens, labels, domain_ids):
        parts = self._components(logits, patch_tokens, cls_tokens, labels, domain_ids)
        # One device-to-host transfer for all metrics.
        values = torch.stack(tuple(parts.values())).detach().tolist()
        return parts["total"], dict(zip(parts, values, strict=True))
