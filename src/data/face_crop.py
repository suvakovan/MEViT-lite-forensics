import math
import cv2


def detector():
    import mediapipe as mp

    return mp.solutions.face_detection.FaceDetection(
        model_selection=1, min_detection_confidence=0.5
    )


def bounds(width, height, box):
    x, y, w, h = box
    if min(w, h) <= 0:
        return None
    cx, cy, radius = x + w / 2, y + h / 2, 0.65 * max(w, h)
    left, top = max(0, math.floor(cx - radius)), max(0, math.floor(cy - radius))
    right, bottom = (
        min(width, math.ceil(cx + radius)),
        min(height, math.ceil(cy + radius)),
    )
    return (left, top, right, bottom) if right > left and bottom > top else None


def crop_face(rgb, engine):
    h, w = rgb.shape[:2]
    candidates = []
    for det in engine.process(rgb).detections or ():
        b = det.location_data.relative_bounding_box
        rect = bounds(w, h, (b.xmin * w, b.ymin * h, b.width * w, b.height * h))
        if rect:
            candidates.append((b.width * b.height, det.score[0], rect))
    if not candidates:
        return None
    x, y, r, b = max(candidates)[2]
    mode = cv2.INTER_AREA if min(r - x, b - y) >= 224 else cv2.INTER_CUBIC
    return cv2.resize(rgb[y:b, x:r], (224, 224), interpolation=mode)
