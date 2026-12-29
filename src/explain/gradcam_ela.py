"""Explainability utilities: Torch-free Spatial Activation Heatmap, OpenCV ELA, and PNG helpers.

This module contains zero PyTorch imports.
The default offline local application uses ``generate_activation_cam_overlay()`` and MUST
label it honestly as "Spatial Activation Heatmap" (NOT class-specific Grad-CAM).

The legacy ``gradcam()`` function delegates to ``src.explain.gradcam_research.gradcam``
solely for backward compatibility with research/export tests in PyTorch environments.
"""

from __future__ import annotations

import base64
from io import BytesIO
import math
from numbers import Integral, Real

import cv2
import numpy as np
from PIL import Image

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def png(rgb: np.ndarray) -> bytes:
    """Encode an RGB uint8 image into PNG bytes."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB image [H,W,3], got dtype={arr.dtype} shape={arr.shape}")
    ok, buf = cv2.imencode(".png", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()


def validate_png_bytes(
    png_bytes: bytes,
    *,
    expected_size: tuple[int, int] | None = (224, 224),
    normalize_rgb: bool = True,
) -> tuple[bytes, int, int]:
    """Validate PNG signature, decode safely with Pillow, verify dimensions, and return RGB PNG bytes."""
    if not isinstance(png_bytes, (bytes, bytearray)) or len(png_bytes) < len(PNG_SIGNATURE):
        raise ValueError("Evidence image bytes are empty or too short to be a valid PNG.")
    raw = bytes(png_bytes)
    if not raw.startswith(PNG_SIGNATURE):
        raise ValueError("Evidence image bytes lack a valid PNG file signature.")
    try:
        with Image.open(BytesIO(raw), formats=["PNG"]) as im:
            im.load()
            width, height = im.size
            if width <= 0 or height <= 0:
                raise ValueError(f"Decoded PNG has invalid dimensions: ({width}, {height})")
            if expected_size is not None and (width, height) != expected_size:
                raise ValueError(f"Expected PNG dimensions {expected_size}, got ({width}, {height})")
            if normalize_rgb and im.mode != "RGB":
                out = BytesIO()
                im.convert("RGB").save(out, format="PNG")
                raw = out.getvalue()
            return raw, width, height
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to decode evidence PNG image: {exc}") from exc


def png_bytes_to_data_uri(
    png_bytes: bytes,
    *,
    expected_size: tuple[int, int] | None = (224, 224),
) -> str:
    """Validate PNG bytes and encode them as an offline embedded base64 data URI."""
    validated, _, _ = validate_png_bytes(png_bytes, expected_size=expected_size, normalize_rgb=True)
    encoded = base64.b64encode(validated).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def generate_ela_map(
    rgb_image: np.ndarray,
    jpeg_quality: int = 90,
    out_size: int = 224,
) -> np.ndarray:
    """Generate a Torch-free OpenCV JPEG Error Level Analysis (ELA) RGB visualization.

    ELA visualizes pixel differences after simulated JPEG recompression in memory.
    It cannot independently prove manipulation and must not override classifier verdicts.
    """
    arr = np.asarray(rgb_image)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8 or arr.size == 0:
        raise ValueError(
            f"Expected non-empty uint8 RGB image [H,W,3], got dtype={arr.dtype} shape={arr.shape}"
        )
    if isinstance(jpeg_quality, bool) or not isinstance(jpeg_quality, Integral) or not (1 <= int(jpeg_quality) <= 100):
        raise ValueError(f"jpeg_quality must be an integer in [1, 100], got {jpeg_quality!r}")
    if isinstance(out_size, bool) or not isinstance(out_size, Integral) or int(out_size) < 1:
        raise ValueError(f"out_size must be a positive integer, got {out_size!r}")

    q = int(jpeg_quality)
    target = int(out_size)
    bgr = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok or encoded is None or encoded.size == 0:
        raise ValueError("JPEG encoding failed during ELA generation")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape != bgr.shape:
        raise ValueError("JPEG decoding failed during ELA generation")

    diff = cv2.absdiff(bgr, decoded)
    max_val = max(1, int(diff.max()))
    ela_bgr = np.clip(diff.astype(np.float32) * (255.0 / float(max_val)), 0.0, 255.0).astype(np.uint8)
    if ela_bgr.shape[0] != target or ela_bgr.shape[1] != target:
        interp = cv2.INTER_AREA if min(ela_bgr.shape[0], ela_bgr.shape[1]) >= target else cv2.INTER_CUBIC
        ela_bgr = cv2.resize(ela_bgr, (target, target), interpolation=interp)
    return np.ascontiguousarray(cv2.cvtColor(ela_bgr, cv2.COLOR_BGR2RGB))


def ela(rgb: np.ndarray) -> np.ndarray:
    """Backward-compatible Q90 ELA helper returning (224, 224, 3) RGB uint8."""
    return generate_ela_map(rgb, jpeg_quality=90, out_size=224)


def generate_activation_cam_overlay(
    crop_rgb_224: np.ndarray,
    feat_map: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Generate a Torch-free Spatial Activation Heatmap overlay (NOT class-specific Grad-CAM).

    Supported ``feat_map`` shapes: ``[C, 7, 7]``, ``[1, C, 7, 7]``, ``[2, C, 7, 7]``.
    For Flip-TTA (batch 2), separate ReLU-mean activation maps are computed, the second
    map is horizontally unflipped, and the aligned spatial maps are averaged before scaling.
    """
    crop = np.asarray(crop_rgb_224)
    if crop.dtype != np.uint8 or crop.shape != (224, 224, 3):
        raise ValueError(
            f"Expected uint8 RGB crop with shape (224, 224, 3), got dtype={crop.dtype} shape={crop.shape}"
        )
    if isinstance(alpha, bool) or not isinstance(alpha, Real) or not math.isfinite(float(alpha)):
        raise ValueError(f"alpha must be a finite float in [0, 1], got {alpha!r}")
    blend_alpha = float(alpha)
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError(f"alpha must be within [0, 1], got {blend_alpha!r}")

    fmap = np.asarray(feat_map)
    if not np.issubdtype(fmap.dtype, np.number) or np.issubdtype(fmap.dtype, np.complexfloating):
        raise ValueError(f"feat_map must have a real numeric dtype, got {fmap.dtype}")
    if fmap.ndim == 3:
        if fmap.shape[0] < 1 or fmap.shape[1:] != (7, 7):
            raise ValueError(f"Expected 3D feat_map [C, 7, 7], got shape {fmap.shape}")
        fmap_b = fmap[None, ...]
    elif fmap.ndim == 4:
        if fmap.shape[0] not in (1, 2) or fmap.shape[1] < 1 or fmap.shape[2:] != (7, 7):
            raise ValueError(f"Expected 4D feat_map [1|2, C, 7, 7], got shape {fmap.shape}")
        fmap_b = fmap
    else:
        raise ValueError(
            f"Unsupported feat_map ndim={fmap.ndim} shape={fmap.shape}; expected [C,7,7], [1,C,7,7], or [2,C,7,7]"
        )

    fmap_f64 = np.asarray(fmap_b, dtype=np.float64)
    if not np.isfinite(fmap_f64).all():
        raise ValueError("Nonfinite value encountered in feat_map for activation heatmap")

    if fmap_f64.shape[0] == 2:
        cam0 = np.maximum(fmap_f64[0], 0.0).mean(axis=0)
        cam1 = np.maximum(fmap_f64[1], 0.0).mean(axis=0)
        cam = (cam0 + cam1[:, ::-1]) / 2.0
    else:
        cam = np.maximum(fmap_f64[0], 0.0).mean(axis=0)

    cam_min = float(cam.min())
    cam_max = float(cam.max())
    cam_range = cam_max - cam_min
    if not math.isfinite(cam_min) or not math.isfinite(cam_max) or cam_range <= 0.0:
        return np.ascontiguousarray(crop.copy())

    norm_cam = (cam - cam_min) / cam_range
    resized = cv2.resize(norm_cam.astype(np.float32), (224, 224), interpolation=cv2.INTER_CUBIC)
    clipped = np.clip(resized, 0.0, 1.0)
    heat_bgr = cv2.applyColorMap((clipped * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(
        np.ascontiguousarray(crop),
        1.0 - blend_alpha,
        heat_rgb,
        blend_alpha,
        0.0,
    )
    return np.ascontiguousarray(blended)


def gradcam(rgb, batch, features, tail, fake):
    """Backward-compatible delegator to research-only PyTorch Grad-CAM module."""
    from src.explain.gradcam_research import gradcam as _research_gradcam

    return _research_gradcam(rgb, batch, features, tail, fake)
