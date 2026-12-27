import cv2
import numpy as np


def png(rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()


def ela(rgb):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("JPEG encoding failed")
    diff = cv2.absdiff(bgr, cv2.imdecode(encoded, cv2.IMREAD_COLOR))
    return cv2.cvtColor(
        cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_BGR2RGB
    )


def gradcam(rgb, batch, features, tail, fake):
    """Class gradient on blocks[-1] using the FP32 tail at the INT8 activations."""
    import torch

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
