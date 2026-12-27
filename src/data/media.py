from io import BytesIO
import av
import numpy as np
from PIL import Image, ImageOps


def frames(raw, video):
    if not 0 < len(raw) <= 25_000_000:
        raise ValueError("Use a nonempty file up to 25 MB.")
    if not video:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as im:
            if im.width * im.height > 25_000_000 or getattr(im, "is_animated", False):
                raise ValueError("Use a single image up to 25 megapixels.")
            yield np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        return
    if raw[4:8] != b"ftyp":
        raise ValueError("Expected an MP4 container.")
    with av.open(BytesIO(raw), format="mov", options={"enable_drefs": "0"}) as movie:
        if not movie.streams.video:
            raise ValueError("No video stream.")
        stream = movie.streams.video[0]
        n = stream.frames
        if not 5 <= n <= 3600 or stream.width * stream.height > 8_400_000:
            raise ValueError("Use a short indexed MP4 with 5–3600 frames, up to UHD.")
        selected = set(np.linspace(0, n - 1, min(n, 8), dtype=int))
        for i, frame in enumerate(movie.decode(stream)):
            if i in selected:
                yield frame.to_ndarray(format="rgb24")
                selected.remove(i)
            if not selected:
                return
        raise ValueError("Incomplete video. Please re-export the MP4.")
