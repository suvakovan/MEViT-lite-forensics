"""Local metadata signals only. Never fetch remote manifests or infer a verdict."""

from hashlib import sha256
from io import BytesIO

from PIL import Image

try:
    import c2pa
except (ImportError, OSError, RuntimeError):
    c2pa = None

TAGS = {271: "Make", 272: "Model", 305: "Software", 36867: "DateTimeOriginal"}
WORDS = ("c2pa", "adobe", "midjourney", "dall-e", "gemini", "generated")


def inspect_bytes(raw):
    digest = sha256(raw).hexdigest()
    data = raw.lower()
    hits = [w for w in WORDS if w.encode() in data]
    exif = {}
    status = "metadata_unavailable"
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as image:
            tags = image.getexif()
            nested = tags.get_ifd(34665) if 34665 in tags else {}
            for code, name in TAGS.items():
                value = nested.get(code, tags.get(code))
                if isinstance(value, bytes):
                    value = value.decode("utf-8", "replace")
                if value is not None:
                    value = " ".join(str(value).replace("\0", "").split())[:128]
                    if value:
                        exif[name] = value
            status = "camera_exif_present" if exif else "metadata_stripped"
    except Exception:
        # Unsupported video containers and damaged EXIF are not proof of stripping.
        pass
    return digest, {
        "status": status,
        "exif": exif,
        "keywords": hits,
        "c2pa": "unverified"
        if c2pa is not None
        else "unverified (optional reader absent)",
    }
