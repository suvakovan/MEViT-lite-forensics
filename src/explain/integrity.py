"""Offline supporting metadata signals. No verdict or provenance verification."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image

try:
    import c2pa
except (ImportError, OSError, RuntimeError):
    c2pa = None

TAGS = {271: "Make", 272: "Model", 305: "Software", 36867: "DateTimeOriginal"}
# Keep legacy marker ordering; append new markers in a fixed, deterministic order.
WORDS = (
    "c2pa", "adobe", "midjourney", "dall-e", "gemini", "generated",
    "jumbf", "dall\u00b7e", "openai", "stable diffusion", "ai generated",
    "ai-generated", "trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia",
)
AI_WORDS = frozenset(WORDS) - {"c2pa", "jumbf", "adobe", "generated"}


def compute_sha256_bytes(raw_bytes: bytes) -> str:
    """Hash original bytes before any decoding, resizing or recompression."""
    return sha256(raw_bytes).hexdigest()


def compute_sha256_file(file_path: str) -> str:
    """Hash a str/Path file with bounded memory; propagate clear filesystem errors."""
    digest = sha256()
    with Path(file_path).open("rb") as source:
        for chunk in iter(lambda: source.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_metadata(raw_bytes: bytes, filename: str = "") -> dict:
    """Inspect images or scan MP4/other bytes for unverified provenance markers.

    filename is informational only; untrusted extensions cannot establish format.
    MP4 has no Pillow EXIF support, so it returns metadata_unavailable unless
    specific AI markers are present. A marker is never a model classification.
    """
    data = raw_bytes.lower()
    # bytes.lower handles ASCII. DALL middle-dot E is matched in UTF-8 and Latin-1.
    hits = [word for word in WORDS if word.lower().encode("utf-8") in data
            or (word == "dall\u00b7e" and word.lower().encode("latin-1") in data)]
    exif = {}
    readable = False
    try:
        with Image.open(BytesIO(raw_bytes), formats=["JPEG", "PNG", "WEBP"]) as check:
            check.verify()
        with Image.open(BytesIO(raw_bytes), formats=["JPEG", "PNG", "WEBP"]) as image:
            tags = image.getexif()
            try:
                nested = tags.get_ifd(34665) if 34665 in tags else {}
            except Exception:
                nested = {}
            for code, name in TAGS.items():
                try:
                    value = nested.get(code, tags.get(code))
                    if isinstance(value, bytes):
                        value = value.decode("utf-8", "replace")
                    if value is not None:
                        value = " ".join(str(value).replace("\0", "").split())[:128]
                        if value:
                            exif[name] = value
                except Exception:
                    continue
            readable = True
    except Exception:
        # Unsupported videos, empty/corrupt inputs and malformed EXIF are signals
        # of unavailable inspection, never evidence of manipulation.
        pass
    ai_marker = any(word in AI_WORDS for word in hits)
    if ai_marker:
        status = "c2pa_ai_detected"
    elif readable and (exif.get("Make") or exif.get("Model")):
        status = "camera_exif_present"
    elif readable:
        status = "metadata_stripped"
    else:
        status = "metadata_unavailable"
    return {
        "status": status,
        "exif": exif,
        "xmp_hits": hits,
        "keywords": hits.copy(),
        "c2pa_available": c2pa is not None,
        "c2pa_marker_present": "c2pa" in hits or "jumbf" in hits,
        "ai_marker_present": ai_marker,
        "c2pa": "unverified",
        "provenance_verified": False,
    }


def metadata_description(metadata):
    """Translate compatibility status names into cautious user-facing text."""
    return {
        "metadata_stripped": "No recognized camera metadata found.",
        "metadata_unavailable": "Metadata could not be inspected.",
        "camera_exif_present": "Camera metadata found; authenticity is unverified.",
        "c2pa_ai_detected": "Specific AI marker found; evidence is unverified.",
    }.get(metadata.get("status"), "Metadata evidence is unverified.")


def inspect_bytes(raw_bytes: bytes):
    digest = compute_sha256_bytes(raw_bytes)
    return digest, inspect_metadata(raw_bytes)
