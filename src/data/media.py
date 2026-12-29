"""Offline image and MP4 video decoding utilities with bounded size and cleanup guarantees."""

from __future__ import annotations

from io import BytesIO
import math
from numbers import Real
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from PIL import Image, ImageOps

MAX_UPLOAD_BYTES = 25_000_000
MAX_IMAGE_PIXELS = 25_000_000
MAX_VIDEO_PIXELS = 8_400_000
MAX_VIDEO_FRAMES = 3600


def frames(raw: bytes, video: bool):
    """Legacy generator yielding RGB uint8 numpy arrays from image or MP4 bytes."""
    if not 0 < len(raw) <= MAX_UPLOAD_BYTES:
        raise ValueError("Use a nonempty file up to 25 MB.")
    if not video:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as im:
            if im.width * im.height > MAX_IMAGE_PIXELS or getattr(im, "is_animated", False):
                raise ValueError("Use a single image up to 25 megapixels.")
            yield np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        return
    if len(raw) < 8 or raw[4:8] != b"ftyp":
        raise ValueError("Expected an MP4 container.")
    import av

    with av.open(BytesIO(raw), format="mov", options={"enable_drefs": "0"}) as movie:
        if not movie.streams.video:
            raise ValueError("No video stream.")
        stream = movie.streams.video[0]
        n = stream.frames
        if not 5 <= n <= MAX_VIDEO_FRAMES or stream.width * stream.height > MAX_VIDEO_PIXELS:
            raise ValueError("Use a short indexed MP4 with 5-3600 frames, up to UHD.")
        selected = set(np.linspace(0, n - 1, min(n, 8), dtype=int))
        for i, frame in enumerate(movie.decode(stream)):
            if i in selected:
                yield frame.to_ndarray(format="rgb24")
                selected.remove(i)
            if not selected:
                return
        raise ValueError("Incomplete video. Please re-export the MP4.")


def sample_video_bytes(raw: bytes, num_frames: int = 8) -> dict[str, Any]:
    """Decode up to ``num_frames`` uniformly distributed frames from MP4 bytes.

    Preserves original frame indices and timestamps (``None`` when FPS is unknown).
    Handles short clips safely and guarantees temporary file and decoder cleanup.
    """
    if not 0 < len(raw) <= MAX_UPLOAD_BYTES:
        raise ValueError("Use a nonempty MP4 file up to 25 MiB.")
    if len(raw) < 8 or raw[4:8] != b"ftyp":
        raise ValueError("Expected a valid MP4 container (missing ftyp signature).")
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
        raise ValueError("num_frames must be a positive integer")

    # Prefer in-memory PyAV decode when available; clean up container in finally.
    try:
        import av

        with av.open(BytesIO(raw), format="mov", options={"enable_drefs": "0"}) as movie:
            if not movie.streams.video:
                raise ValueError("MP4 contains no video stream.")
            stream = movie.streams.video[0]
            if stream.width * stream.height > MAX_VIDEO_PIXELS:
                raise ValueError("Video resolution exceeds UHD limit.")
            fps_val: float | None = None
            raw_rate = stream.average_rate or stream.base_rate
            if raw_rate is not None:
                try:
                    rate_f = float(raw_rate)
                    if math.isfinite(rate_f) and rate_f > 0.0:
                        fps_val = rate_f
                except (TypeError, ValueError, ZeroDivisionError):
                    fps_val = None

            total_frames = int(stream.frames) if stream.frames and stream.frames > 0 else None
            if total_frames is not None and total_frames > MAX_VIDEO_FRAMES:
                raise ValueError(f"Video exceeds maximum {MAX_VIDEO_FRAMES} indexed frames.")

            if total_frames is not None:
                indices = [int(i) for i in np.linspace(0, total_frames - 1, min(num_frames, total_frames), dtype=int)]
                target_set = set(indices)
                sampled: list[dict[str, Any]] = []
                for idx, frame in enumerate(movie.decode(stream)):
                    if idx in target_set:
                        ts_sec: float | None = None
                        if frame.time is not None and math.isfinite(float(frame.time)):
                            ts_sec = float(frame.time)
                        elif fps_val is not None:
                            ts_sec = float(idx / fps_val)
                        sampled.append(
                            {
                                "frame_index": idx,
                                "timestamp_sec": ts_sec,
                                "frame_rgb": np.ascontiguousarray(frame.to_ndarray(format="rgb24")),
                            }
                        )
                        target_set.remove(idx)
                    if not target_set:
                        break
                if not sampled:
                    raise ValueError("MP4 contains no decodable video frames.")
                return {
                    "frames": sampled,
                    "total_frames": total_frames,
                    "fps": fps_val,
                    "decoder": "pyav",
                }

            # Unindexed stream fallback: collect bounded frames and uniformly subsample
            all_decoded: list[dict[str, Any]] = []
            for idx, frame in enumerate(movie.decode(stream)):
                if idx >= MAX_VIDEO_FRAMES:
                    raise ValueError(f"Video exceeds maximum {MAX_VIDEO_FRAMES} frames.")
                ts_sec = None
                if frame.time is not None and math.isfinite(float(frame.time)):
                    ts_sec = float(frame.time)
                elif fps_val is not None:
                    ts_sec = float(idx / fps_val)
                all_decoded.append(
                    {
                        "frame_index": idx,
                        "timestamp_sec": ts_sec,
                        "frame_rgb": np.ascontiguousarray(frame.to_ndarray(format="rgb24")),
                    }
                )
            if not all_decoded:
                raise ValueError("MP4 contains no decodable video frames.")
            pick = np.linspace(0, len(all_decoded) - 1, min(num_frames, len(all_decoded)), dtype=int)
            return {
                "frames": [all_decoded[int(i)] for i in pick],
                "total_frames": len(all_decoded),
                "fps": fps_val,
                "decoder": "pyav",
            }
    except ImportError:
        pass

    # OpenCV temp-file fallback with guaranteed cleanup inside finally.
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(raw)
            tmp_path = Path(tmp.name)
        sampled_frames = sample_video_frames(str(tmp_path), num_frames=num_frames)
        return {
            "frames": sampled_frames,
            "total_frames": None,
            "fps": None,
            "decoder": "opencv",
        }
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def sample_video_frames(video_path: str, num_frames: int = 8) -> list[dict]:
    """Sample a local MP4 deterministically. Missing/invalid FPS gives timestamp None.

    Failed decoding raises ValueError rather than silently returning an incomplete
    sample. This preprocessing API has no upload-size limit; frames() retains the
    separate Streamlit limits. No URL or remote capture source is accepted.
    """
    import cv2
    from .validation import positive_int

    if not isinstance(video_path, (str, Path)):
        raise TypeError("video_path must be a string or pathlib.Path")
    num_frames = positive_int(num_frames, "num_frames")
    if str(video_path).startswith(("\\\\", "//")):
        raise ValueError("Remote UNC video paths are not supported by offline sampling")
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {path}")
    if path.suffix.lower() != ".mp4":
        raise ValueError("Expected a local MP4 file")
    capture = cv2.VideoCapture(str(path.resolve()))
    try:
        if not capture.isOpened():
            raise ValueError("Cannot open MP4; it may be corrupted or unsupported")
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not isinstance(count, Real) or not math.isfinite(count) or count < 1:
            raise ValueError("Video has no readable indexed frames")
        count = int(count)
        fps_valid = isinstance(fps, Real) and math.isfinite(fps) and fps > 0
        indices = np.linspace(0, count - 1, min(num_frames, count), dtype=int)
        sampled = []
        for index in indices:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                raise ValueError(f"Cannot seek to video frame {index}")
            ok, bgr = capture.read()
            if not ok or bgr is None or not bgr.size:
                raise ValueError(f"Cannot decode video frame {index}")
            sampled.append(
                dict(
                    frame_index=int(index),
                    timestamp_sec=float(index / fps) if fps_valid else None,
                    frame_rgb=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)),
                )
            )
        return sampled
    finally:
        capture.release()
