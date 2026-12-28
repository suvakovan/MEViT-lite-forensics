from io import BytesIO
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
    import av

    with av.open(BytesIO(raw), format="mov", options={"enable_drefs": "0"}) as movie:
        if not movie.streams.video:
            raise ValueError("No video stream.")
        stream = movie.streams.video[0]
        n = stream.frames
        if not 5 <= n <= 3600 or stream.width * stream.height > 8_400_000:
            raise ValueError("Use a short indexed MP4 with 5Ã¢â‚¬â€œ3600 frames, up to UHD.")
        selected = set(np.linspace(0, n - 1, min(n, 8), dtype=int))
        for i, frame in enumerate(movie.decode(stream)):
            if i in selected:
                yield frame.to_ndarray(format="rgb24")
                selected.remove(i)
            if not selected:
                return
        raise ValueError("Incomplete video. Please re-export the MP4.")



def sample_video_frames(video_path: str, num_frames: int = 8) -> list[dict]:
    """Sample a local MP4 deterministically. Missing/invalid FPS gives timestamp None.

    Failed decoding raises ValueError rather than silently returning an incomplete
    sample. This preprocessing API has no upload-size limit; frames() retains the
    separate Streamlit limits. No URL or remote capture source is accepted.
    """
    from pathlib import Path
    from numbers import Real
    import math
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
            sampled.append(dict(frame_index=int(index),
                                timestamp_sec=float(index / fps) if fps_valid else None,
                                frame_rgb=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
        return sampled
    finally:
        capture.release()
