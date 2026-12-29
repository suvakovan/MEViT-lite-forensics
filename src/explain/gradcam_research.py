"""Research/export-only genuine gradient-based Grad-CAM helper.

Requires PyTorch and the differentiable TorchScript classification tail.
Do NOT import this module from the default offline Torch-free local application.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch


def gradcam(rgb, batch, features, tail, fake):
    """Genuine gradient-based Grad-CAM on blocks[-1] using the differentiable PyTorch tail."""
    with torch.enable_grad():
        fmap = torch.tensor(features, dtype=torch.float32, requires_grad=True)
        logits = tail(torch.from_numpy(batch), fmap)[0]
        score = logits.sum() if fake else -logits.sum()
        gradient = torch.autograd.grad(score, fmap)[0]
        weights = gradient.mean((2, 3), keepdim=True)
        cams = (weights * fmap.detach()).sum(1).relu().numpy()
    if not np.isfinite(cams).all():
        raise ValueError("Nonfinite Grad-CAM")
    cam = (cams[0] + cams[1, :, ::-1]) / 2 if len(cams) == 2 else cams[0]
    if cam.max() == 0:
        return rgb.copy()
    intensity = cv2.resize(cam / cam.max(), (224, 224))
    heat = cv2.applyColorMap((255 * intensity).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(rgb, 0.55, cv2.cvtColor(heat, cv2.COLOR_BGR2RGB), 0.45, 0)
