"""Shared CPU validation; importing this module never imports training libraries."""
from numbers import Integral, Real
import math
import numpy as np


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def validate_rgb_uint8(image, shape=None):
    """Validate layout/dtype; RGB order itself is a caller-supplied contract."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Expected a NumPy RGB image")
    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB pixels in [0,255]")
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) <= 0:
        raise ValueError("Expected a nonempty RGB image with shape (H,W,3)")
    if shape is not None and image.shape != shape:
        raise ValueError(f"Expected RGB shape {shape}")
    return image


def binary_value(value, name="label"):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value not in (0, 1):
        raise ValueError(f"{name} must be binary (0 or 1)")
    return int(value)
