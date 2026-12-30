"""Streaming upload validation, magic-byte checks & decompression-bomb protection."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re

from fastapi import UploadFile
import numpy as np
from PIL import Image, ImageOps

from src.api.errors import APIError
from src.data.media import MAX_IMAGE_PIXELS, MAX_VIDEO_PIXELS

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_VIDEO_EXTS = {".mp4"}
ALLOWED_EXTS = ALLOWED_IMAGE_EXTS | ALLOWED_VIDEO_EXTS
STREAM_CHUNK_BYTES = 1024 * 1024  # 1 MiB


def sanitize_filename(name: str | None) -> str:
    base = Path(name or "upload").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned[:64] or "upload"


async def read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    """Stream upload body enforcing max_bytes even when Content-Length is absent or forged."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(STREAM_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise APIError(
                413,
                "PAYLOAD_TOO_LARGE",
                f"Upload exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MiB.",
            )
        chunks.append(chunk)
    raw = b"".join(chunks)
    if not raw:
        raise APIError(400, "EMPTY_UPLOAD", "Uploaded file is empty.")
    return raw


def detect_media_kind(filename: str | None, raw: bytes, content_type: str | None = None) -> tuple[str, str]:
    """Validate extension + magic bytes + content-type consistency."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise APIError(415, "UNSUPPORTED_MEDIA_TYPE", "Supported formats: .jpg, .jpeg, .png, .webp, .mp4.")

    ct = (content_type or "").split(";", 1)[0].strip().lower()
    if ext in ALLOWED_VIDEO_EXTS:
        if len(raw) < 8 or raw[4:8] != b"ftyp":
            raise APIError(400, "INVALID_VIDEO", "File content is not a valid MP4 container.")
        if ct and ct not in ("application/octet-stream", "video/mp4", "video/quicktime"):
            raise APIError(415, "MEDIA_TYPE_MISMATCH", "Content-Type does not match MP4 file.")
        return "video", "mp4"

    # Verify image magic signatures before Pillow decode
    is_jpg = raw.startswith(b"\xff\xd8\xff")
    is_png = raw.startswith(b"\x89PNG\r\n\x1a\n")
    is_webp = len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
    if not (is_jpg or is_png or is_webp):
        raise APIError(400, "INVALID_IMAGE", "File content is not a valid JPEG, PNG, or WEBP image.")
    if ext in (".jpg", ".jpeg") and not is_jpg:
        raise APIError(400, "INVALID_IMAGE", "File extension does not match JPEG content.")
    if ext == ".png" and not is_png:
        raise APIError(400, "INVALID_IMAGE", "File extension does not match PNG content.")
    if ext == ".webp" and not is_webp:
        raise APIError(400, "INVALID_IMAGE", "File extension does not match WEBP content.")
    if ct and ct not in ("application/octet-stream", "image/jpeg", "image/jpg", "image/png", "image/webp"):
        raise APIError(415, "MEDIA_TYPE_MISMATCH", "Content-Type does not match image file.")
    return "image", ext.lstrip(".")


def decode_image_safe(raw: bytes) -> np.ndarray:
    """Decode single RGB uint8 image with decompression-bomb protection."""
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as im:
            if im.width <= 0 or im.height <= 0:
                raise APIError(400, "INVALID_IMAGE", "Image has invalid dimensions.")
            if im.width * im.height > MAX_IMAGE_PIXELS:
                raise APIError(400, "IMAGE_TOO_LARGE", "Image resolution exceeds 25 megapixel limit.")
            if getattr(im, "is_animated", False):
                raise APIError(400, "UNSUPPORTED_ANIMATION", "Animated images are not supported.")
            return np.ascontiguousarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    except APIError:
        raise
    except Exception:
        raise APIError(400, "CORRUPTED_IMAGE", "Image could not be decoded safely.")


def validate_video_duration(raw: bytes, max_seconds: int) -> float | None:
    """Inspect MP4 duration and resolution using PyAV before decoding frames."""
    try:
        import av

        with av.open(BytesIO(raw), format="mov", options={"enable_drefs": "0"}) as movie:
            if not movie.streams.video:
                raise APIError(400, "INVALID_VIDEO", "MP4 contains no video stream.")
            stream = movie.streams.video[0]
            if stream.width <= 0 or stream.height <= 0 or stream.width * stream.height > MAX_VIDEO_PIXELS:
                raise APIError(400, "VIDEO_TOO_LARGE", "Video resolution exceeds UHD pixel budget.")
            dur_sec: float | None = None
            if stream.duration is not None and stream.time_base is not None:
                dur_sec = float(stream.duration * stream.time_base)
            elif movie.duration is not None:
                dur_sec = float(movie.duration / 1_000_000.0)
            if dur_sec is not None and dur_sec > float(max_seconds) + 0.25:
                raise APIError(400, "VIDEO_TOO_LONG", f"Video duration exceeds {max_seconds} second limit.")
            return dur_sec
    except APIError:
        raise
    except Exception:
        raise APIError(400, "CORRUPTED_VIDEO", "MP4 video could not be parsed safely.")
