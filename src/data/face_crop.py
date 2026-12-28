"""Reusable offline face detection, with legacy functional entry points."""
import math
from numbers import Real
from types import SimpleNamespace
import cv2
import numpy as np
from .validation import positive_int, validate_rgb_uint8


def _expanded_bbox(x1, y1, x2, y2, img_w, img_h, scale, outward=False):
    img_w, img_h = positive_int(img_w, "img_w"), positive_int(img_h, "img_h")
    values = (x1, y1, x2, y2, scale)
    if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in values):
        raise ValueError("Bounding box and scale must be finite numbers")
    if scale <= 0 or x2 <= x1 or y2 <= y1:
        raise ValueError("Bounding box must have positive area and scale must be positive")
    # Check the actual detection before expansion; never manufacture an intersecting face.
    if x2 <= 0 or y2 <= 0 or x1 >= img_w or y1 >= img_h:
        raise ValueError("Bounding box is completely outside the image")
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = scale * max(max(1, x2 - x1), max(1, y2 - y1)) / 2
    low, high = (math.floor, math.ceil) if outward else (round, round)
    left, top = max(0, int(low(cx - half))), max(0, int(low(cy - half)))
    right, bottom = min(img_w, int(high(cx + half))), min(img_h, int(high(cy + half)))
    # A subpixel square at a valid pixel can round to zero width/height.
    if right == left and 0 <= left < img_w:
        right += 1
    if bottom == top and 0 <= top < img_h:
        bottom += 1
    if not (0 <= left < right <= img_w and 0 <= top < bottom <= img_h):
        raise ValueError("Expanded bounding box does not intersect the image")
    return left, top, right, bottom


def expand_and_clamp_bbox(x1: int, y1: int, x2: int, y2: int,
                          img_w: int, img_h: int, scale: float = 1.3) -> tuple[int, int, int, int]:
    return _expanded_bbox(x1, y1, x2, y2, img_w, img_h, scale)


def bounds(width, height, box):
    """Legacy XYWH adapter: retains outward floor/ceil rounding and None on invalid boxes."""
    try:
        x, y, w, h = box
        return _expanded_bbox(x, y, x + w, y + h, width, height, 1.3, outward=True)
    except (TypeError, ValueError, OverflowError):
        return None


def _create_mediapipe(model_selection, confidence):
    import mediapipe as mp
    return mp.solutions.face_detection.FaceDetection(
        model_selection=model_selection, min_detection_confidence=confidence)


def _create_haar():
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if cascade.empty():
        raise RuntimeError("OpenCV frontal-face Haar cascade could not be loaded")
    return cascade


def _select_crop(rgb, detections, scale, out_size):
    validate_rgb_uint8(rgb)
    out_size = positive_int(out_size, "out_size")
    if isinstance(scale, bool) or not isinstance(scale, Real) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    h, w = rgb.shape[:2]
    candidates = []
    for detection in detections or ():
        b = detection.location_data.relative_bounding_box
        x, y, bw, bh = b.xmin * w, b.ymin * h, b.width * w, b.height * h
        try:
            rect = expand_and_clamp_bbox(x, y, x + bw, y + bh, w, h, scale)
        except (TypeError, ValueError, OverflowError):
            continue
        score = detection.score[0] if len(detection.score) else None
        if score is not None:
            score = float(score)
            if not math.isfinite(score) or not 0 <= score <= 1:
                score = None
        candidates.append((bw * bh, score if score is not None else -1.0, rect, score))
    if not candidates:
        return dict(face_detected=False, crop_rgb=None, bbox=None, confidence=0.0)
    _, _, rect, confidence = max(candidates, key=lambda v: (v[0], v[1]))
    x1, y1, x2, y2 = rect
    mode = cv2.INTER_AREA if min(x2 - x1, y2 - y1) >= out_size else cv2.INTER_CUBIC
    crop = cv2.resize(rgb[y1:y2, x1:x2], (out_size, out_size), interpolation=mode)
    return dict(face_detected=True, crop_rgb=np.ascontiguousarray(crop), bbox=rect, confidence=confidence)


class FaceCropper:
    """One reusable detector. Haar confidence is None (unavailable, not calibrated).

    Auto fallback happens only at initialization, never after a normal no-face result.
    Instances own native resources; create one per process/worker, not per image.
    """
    def __init__(self, model_selection=1, min_detection_confidence=0.5, backend="auto"):
        if backend not in ("auto", "mediapipe", "haar"):
            raise ValueError("backend must be auto, mediapipe or haar")
        if isinstance(model_selection, bool) or model_selection not in (0, 1):
            raise ValueError("model_selection must be 0 or 1")
        if (isinstance(min_detection_confidence, bool) or not isinstance(min_detection_confidence, Real)
                or not math.isfinite(min_detection_confidence) or not 0 <= min_detection_confidence <= 1):
            raise ValueError("min_detection_confidence must be within [0,1]")
        self.backend = None
        self._engine = None
        self._closed = False
        self.fallback_reason = None
        if backend != "haar":
            try:
                self._engine = _create_mediapipe(model_selection, min_detection_confidence)
                self.backend = "mediapipe"
            except Exception as error:
                if backend == "mediapipe":
                    raise RuntimeError("MediaPipe could not initialize; verify the pinned local dependencies or select backend='haar'") from error
                self.fallback_reason = type(error).__name__
        if self._engine is None:
            try:
                self._engine = _create_haar()
                self.backend = "haar"
            except Exception as error:
                raise RuntimeError("No face detector could initialize. Repair MediaPipe or install one OpenCV distribution with the bundled Haar cascade.") from error

    def process(self, rgb_image):
        """MediaPipe-compatible adapter retained for functional callers."""
        if self._closed:
            raise RuntimeError("FaceCropper is closed")
        validate_rgb_uint8(rgb_image)
        rgb_image = np.ascontiguousarray(rgb_image)
        if self.backend == "mediapipe":
            return self._engine.process(rgb_image)
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        boxes = self._engine.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        h, w = rgb_image.shape[:2]
        detections = [SimpleNamespace(
            score=[None], location_data=SimpleNamespace(relative_bounding_box=SimpleNamespace(
                xmin=float(x) / w, ymin=float(y) / h, width=float(bw) / w, height=float(bh) / h)))
            for x, y, bw, bh in boxes]
        return SimpleNamespace(detections=detections)

    def crop_face(self, rgb_image: np.ndarray, scale: float = 1.3, out_size: int = 224) -> dict:
        validate_rgb_uint8(rgb_image)
        positive_int(out_size, "out_size")
        return _select_crop(rgb_image, self.process(rgb_image).detections, scale, out_size)

    def close(self):
        if not self._closed:
            self._closed = True
            engine, self._engine = self._engine, None
            if engine is not None and hasattr(engine, "close"):
                engine.close()

    def __enter__(self):
        if self._closed:
            raise RuntimeError("FaceCropper is closed")
        return self

    def __exit__(self, *args):
        self.close()


def detector():
    return FaceCropper()


def crop_face(rgb, engine):
    """Legacy return: resized crop or None; supports native MediaPipe and FaceCropper."""
    if isinstance(engine, FaceCropper):
        return engine.crop_face(rgb)["crop_rgb"]
    validate_rgb_uint8(rgb)
    return _select_crop(rgb, engine.process(rgb).detections, 1.3, 224)["crop_rgb"]
