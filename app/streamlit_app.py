"""MEViT AI Face Forensics — 100% Offline Windows CPU Forensic Dashboard (Phase 9A).

Zero PyTorch, zero Albumentations, zero CUDA, and zero external network calls.
Uses ONNX Runtime CPUExecutionProvider (ORT_ENABLE_ALL, hardware-aware threads,
inter=1) via ``ONNXDeepfakeEngine`` with safe artifact-fingerprint caching,
single-slot engine lifecycle management, synchronized FaceCropper reuse, and
offline embedded base64 PNG data-URI evidence rendering.
"""

from __future__ import annotations

import html
from io import BytesIO
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DESKTOP_CHROME_CSS = """
<style>
[data-testid="stAppDeployButton"],
[data-testid="stToolbarActions"],
[data-testid="stStatusWidget"],
#MainMenu,
footer {
    display: none !important;
    visibility: hidden !important;
}
</style>
"""


def _is_desktop_mode() -> bool:
    return os.environ.get("CONVFORMER_DESKTOP_MODE") == "1"


def _data_root() -> Path:
    """Return writable user data directory in desktop mode; ROOT otherwise."""
    if _is_desktop_mode():
        override = os.environ.get("CONVFORMER_DATA_DIR", "").strip()
        if override:
            return Path(override).expanduser().resolve()
    return ROOT

from src.data.face_crop import FaceCropper
from src.data.media import MAX_IMAGE_PIXELS, MAX_UPLOAD_BYTES, sample_video_bytes
from src.db.db_helper import (
    find_by_sha256,
    initialize as init_local_storage,
    list_recent_outputs,
    save_maps,
    save_pdf,
)
from src.explain.gradcam_ela import (
    generate_activation_cam_overlay,
    generate_ela_map,
    png,
    png_bytes_to_data_uri,
    validate_png_bytes,
)
from src.explain.integrity import compute_sha256_bytes, inspect_metadata, metadata_description
from src.explain.verdict import (
    DEFAULT_REVIEW_BAND,
    REVIEW_BAND_DISCLOSURE,
    SCORE_DISCLOSURE,
    evaluate_score_presentation,
)
from src.export.onnx_inference import (
    BUNDLE_REQUIRED_FILES,
    EXPECTED_DEPLOYMENT_ZIP_SHA256,
    ONNXDeepfakeEngine,
    bundle_artifact_fingerprint,
    load_and_verify_deployment_bundle,
    resolve_bundle_dir,
)
from desktop import PRODUCT_NAME, PRODUCT_VERSION
from desktop.runtime_paths import resolve_user_data_root
from src.report.pdf_generator import DISCLAIMER, generate_forensic_pdf
from src.runtime import (
    DEFAULT_PROFILE,
    PROFILE_LABELS,
    VALID_PROFILES,
    EngineResourceManager,
    FaceCropperManager,
    get_cpu_hardware_info,
    load_runtime_preferences,
    resolve_effective_threads,
    resolve_runtime_prefs_path,
    save_runtime_preferences,
)
from src.updates import (
    UpdateCheckResult,
    check_for_updates,
    get_default_config as get_update_config,
    load_update_preferences,
    record_dismissed_version,
    validate_https_url,
)
from src.updates.preferences import resolve_update_prefs_path

ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png", "webp", "mp4")
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")
MAX_VIDEO_SAMPLED_FRAMES = 8

DASHBOARD_CSS = """
<style>
/* GitHub Dark monochrome black-and-white theme matched to ConvFormer-Nano lynx icon */
.stApp {
    background-color: #0d1117;
    color: #f0f6fc;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}
header[data-testid="stHeader"] { background-color: #0d1117; }
.block-container {
    padding-top: 1.1rem;
    padding-bottom: 1.6rem;
    max-width: 1260px;
}

/* Void black sidebar */
section[data-testid="stSidebar"] {
    background-color: #010409;
    border-right: 1px solid #30363d;
}
section[data-testid="stSidebar"] * { color: #c9d1d9; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #f0f6fc; }
section[data-testid="stSidebar"] [data-testid="stExpander"] {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 10px;
}
section[data-testid="stSidebar"] hr { border-color: #21262d; }
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: #161b22;
    border-color: #30363d;
    color: #f0f6fc;
}
section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
    background-color: #21262d;
    border: 1px solid #30363d;
    color: #f0f6fc;
    border-radius: 8px;
}
section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
    background-color: #30363d;
    border-color: #8b949e;
}

/* Monochrome primary button (crisp white on void dark) */
button[kind="primary"], [data-testid="stBaseButton-primary"] {
    background-color: #f0f6fc !important;
    border-color: #f0f6fc !important;
    color: #0d1117 !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
}
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
    background-color: #ffffff !important;
    border-color: #ffffff !important;
    color: #010409 !important;
}
button[kind="primary"]:disabled, [data-testid="stBaseButton-primary"]:disabled {
    background-color: #21262d !important;
    border-color: #30363d !important;
    color: #6e7681 !important;
}
button[kind="secondary"], [data-testid="stBaseButton-secondary"] {
    background-color: #21262d !important;
    border-color: #30363d !important;
    color: #f0f6fc !important;
    border-radius: 8px !important;
}
button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover {
    background-color: #30363d !important;
    border-color: #8b949e !important;
}

/* Expanders & file uploader */
[data-testid="stExpander"] {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
}
[data-testid="stFileUploaderDropzone"] {
    background-color: #161b22 !important;
    border: 1px dashed #484f58 !important;
    border-radius: 10px !important;
}

/* Sidebar branding & status pills */
.sb-brand {
    padding: 0.25rem 0 0.75rem 0;
    border-bottom: 1px solid #21262d;
    margin-bottom: 0.85rem;
}
.sb-brand-title {
    display: flex; align-items: center; gap: 0.5rem;
    font-size: 1.18rem; font-weight: 800; color: #f0f6fc;
    letter-spacing: 0.01em; line-height: 1.15;
}
.sb-brand-sub { font-size: 0.76rem; color: #8b949e; margin-top: 0.24rem; }
.sb-pills { display: flex; flex-wrap: wrap; gap: 0.35rem; margin-top: 0.65rem; }
.sb-pill {
    display: inline-block; padding: 0.14rem 0.5rem; border-radius: 999px;
    font-size: 0.68rem; font-weight: 600; letter-spacing: 0.02em;
    border: 1px solid #30363d; background: #161b22; color: #c9d1d9;
}
.sb-pill-teal { background: #21262d; border-color: #8b949e; color: #f0f6fc; }
.sb-pill-green { background: #0f2e1a; border-color: #2ea043; color: #3fb950; }
.sb-pill-amber { background: #2e2208; border-color: #9e6a03; color: #d29922; }
.sb-pill-red { background: #361417; border-color: #da3633; color: #f85149; }

/* Surfaces & cards */
.fx-topbar {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;
    padding: 0.2rem 0 0.75rem 0; margin-bottom: 0.75rem; border-bottom: 1px solid #21262d;
}
.fx-title { font-size: 1.4rem; font-weight: 800; color: #f0f6fc; margin: 0; line-height: 1.2; }
.fx-subtitle { font-size: 0.85rem; color: #8b949e; margin: 0.12rem 0 0 0; }
.fx-mode-chip {
    display: inline-flex; align-items: center; gap: 0.35rem;
    padding: 0.24rem 0.7rem; border-radius: 999px; font-size: 0.74rem; font-weight: 600;
    background: #2e2208; color: #d29922; border: 1px solid #9e6a03;
}
.fx-mode-chip-green { background: #0f2e1a; color: #3fb950; border-color: #2ea043; }
.fx-card {
    background: #161b22; border: 1px solid #30363d; border-radius: 12px;
    padding: 1rem 1.2rem; margin-bottom: 0.8rem; color: #f0f6fc;
}
.fx-verdict-card {
    background: #161b22; border: 1px solid #30363d; border-left-width: 5px;
    border-radius: 12px; padding: 1.05rem 1.25rem; margin-bottom: 0.8rem;
}
.fx-tone-amber { border-left-color: #d29922; }
.fx-tone-red { border-left-color: #f85149; }
.fx-tone-green { border-left-color: #3fb950; }
.fx-status-pill {
    display: inline-block; padding: 0.18rem 0.65rem; border-radius: 999px;
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase;
}
.fx-pill-amber { background: #2e2208; color: #d29922; border: 1px solid #9e6a03; }
.fx-pill-red { background: #361417; color: #f85149; border: 1px solid #da3633; }
.fx-pill-green { background: #0f2e1a; color: #3fb950; border: 1px solid #2ea043; }

/* Metric tiles (Row 2) */
.fx-kpi {
    background: #161b22; border: 1px solid #30363d; border-radius: 10px;
    padding: 0.7rem 0.9rem; height: 100%;
}
.fx-kpi-label {
    font-size: 0.71rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.04em; color: #8b949e; margin-bottom: 0.18rem;
}
.fx-kpi-val { font-size: 1.02rem; font-weight: 700; color: #f0f6fc; line-height: 1.25; overflow-wrap: break-word; }
.fx-kpi-sub { font-size: 0.72rem; color: #8b949e; margin-top: 0.12rem; }
.fx-sha-box {
    background: #010409; border: 1px solid #30363d; border-radius: 8px;
    padding: 0.55rem 0.8rem; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.78rem; color: #f0f6fc; word-break: break-all; white-space: pre-wrap;
    margin-bottom: 0.65rem;
}
.fx-ev-dl-link {
    display: inline-flex; align-items: center; justify-content: center; width: 100%;
    padding: 0.42rem 0.75rem; border-radius: 8px; border: 1px solid #30363d;
    background: #21262d; color: #f0f6fc !important; text-decoration: none !important;
    font-size: 0.85rem; font-weight: 500; box-sizing: border-box;
    min-height: 2.4rem;
}
.fx-ev-dl-link:hover {
    border-color: #8b949e; color: #ffffff !important; background: #30363d;
}

/* Evidence panels (Row 3) */
.fx-ev-figure {
    background: #161b22; border: 1px solid #30363d; border-radius: 10px;
    padding: 0.75rem; margin: 0 0 0.45rem 0;
}
.fx-ev-title {
    font-size: 0.85rem; font-weight: 700; color: #f0f6fc; margin: 0 0 0.45rem 0;
}
.fx-ev-img-wrap {
    width: 100%; aspect-ratio: 1 / 1; background: #010409; border-radius: 8px;
    overflow: hidden; display: flex; align-items: center; justify-content: center;
    border: 1px solid #30363d;
}
.fx-ev-img-wrap img {
    width: 100%; height: 100%; object-fit: contain; display: block;
}
.fx-ev-caption {
    font-size: 0.75rem; color: #8b949e; line-height: 1.35; margin-top: 0.45rem;
    min-height: 2.05rem;
}
.fx-disclaimer {
    background: #161b22; border: 1px solid #30363d; border-left: 4px solid #f0f6fc;
    border-radius: 8px; padding: 0.65rem 0.9rem; font-size: 0.79rem; color: #c9d1d9;
    margin-top: 0.85rem;
}
.fx-preview-wrap {
    width: 100%; max-height: 300px; background: #010409; border: 1px solid #30363d;
    border-radius: 10px; overflow: hidden; display: flex; align-items: center;
    justify-content: center;
}
.fx-preview-wrap img {
    max-width: 100%; max-height: 296px; width: auto; height: auto;
    object-fit: contain; display: block;
}
</style>
"""

SHIELD_SVG = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#f0f6fc" '
    'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" '
    'style="vertical-align:text-bottom;margin-right:4px;">'
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
)


def _brand_logo_html() -> str:
    """Embed the custom monochrome lynx icon offline as a data URI, falling back to SVG."""
    logo_png = ROOT / "desktop" / "assets" / "logo.png"
    if logo_png.is_file():
        import base64

        b64 = base64.b64encode(logo_png.read_bytes()).decode("ascii")
        return (
            f'<img src="data:image/png;base64,{b64}" alt="ConvFormer-Nano" '
            'width="28" height="28" style="border-radius:7px;border:1px solid #30363d;display:block;flex:0 0 28px;"/>'
        )
    return SHIELD_SVG


def _format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024.0:.1f} KiB"
    return f"{size / (1024.0 * 1024.0):.2f} MiB"


def _validate_upload_bytes(raw: bytes, filename: str) -> tuple[bool, str]:
    """Validate upload extension, non-emptiness, and 25 MiB limit."""
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported file extension '.{ext}'. Accepted: {', '.join(ALLOWED_EXTENSIONS)}."
    if len(raw) == 0:
        return False, "Uploaded file is empty (0 bytes)."
    if len(raw) > MAX_UPLOAD_BYTES:
        return False, f"File exceeds the 25 MiB limit ({_format_bytes(len(raw))})."
    return True, ext


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    """Decode JPEG/PNG/WEBP strictly, respecting EXIF orientation and pixel limits."""
    with Image.open(BytesIO(raw), formats=list(IMAGE_FORMATS)) as im:
        if im.width <= 0 or im.height <= 0:
            raise ValueError("Image has invalid zero dimensions.")
        if im.width * im.height > MAX_IMAGE_PIXELS:
            raise ValueError("Image exceeds maximum 25 megapixel limit.")
        if getattr(im, "is_animated", False):
            raise ValueError("Animated images are not supported; upload a single-frame image or MP4.")
        oriented = ImageOps.exif_transpose(im).convert("RGB")
        return np.ascontiguousarray(np.asarray(oriented, dtype=np.uint8))


def _array_to_preview_data_uri(rgb: np.ndarray, max_dim: int = 640) -> str:
    """Encode an RGB preview image as an offline base64 PNG data URI (never hits /media)."""
    h, w = rgb.shape[:2]
    im = Image.fromarray(rgb, mode="RGB")
    if max(h, w) > max_dim:
        im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return png_bytes_to_data_uri(buf.getvalue(), expected_size=im.size)


# ---------------------------------------------------------------------------
# Safe resource caching (zero 101 MiB re-hashing or session creation on reruns)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def _verify_bundle_cached(
    bundle_dir_str: str,
    project_root_str: str,
    fingerprint: tuple[tuple[str, int, int], ...],
) -> dict[str, Any]:
    """Cache SHA-256 + receipt verification keyed by artifact ``(name, size, mtime_ns)``."""
    _ = fingerprint
    return load_and_verify_deployment_bundle(
        bundle_dir_str,
        project_root=Path(project_root_str),
        verify_session=True,
    )


def _load_bundle_status() -> dict[str, Any]:
    bundle_dir = resolve_bundle_dir(ROOT)
    fp = bundle_artifact_fingerprint(bundle_dir, project_root=ROOT)
    return _verify_bundle_cached(str(bundle_dir), str(ROOT), fp)


@st.cache_resource(show_spinner=False)
def _get_engine_manager() -> EngineResourceManager:
    """Single reusable engine lifecycle manager (at most one live ONNX session)."""
    return EngineResourceManager()


@st.cache_resource(show_spinner=False)
def _get_face_cropper_manager() -> FaceCropperManager:
    """Single thread-safe FaceCropper cache (one detector instance per backend)."""
    return FaceCropperManager()


def _runtime_prefs_path() -> Path:
    return resolve_runtime_prefs_path(resolve_user_data_root())


def _active_runtime_resolution() -> tuple[dict[str, Any], dict[str, Any]]:
    hw = get_cpu_hardware_info()
    prefs = load_runtime_preferences(_runtime_prefs_path(), logical_cpus=hw["logical_cpus"])
    resolved = resolve_effective_threads(prefs, logical_cpus=hw["logical_cpus"])
    return prefs, resolved


def _get_engine(
    model_path: str,
    meta_path: str,
    model_sha: str,
    intra_threads: int | None = None,
) -> ONNXDeepfakeEngine:
    """Backward-compatible helper delegating to the single-slot EngineResourceManager."""
    if intra_threads is None:
        _, resolved = _active_runtime_resolution()
        intra_threads = int(resolved["effective_threads"])
    mgr = _get_engine_manager()
    with mgr.acquire(
        model_path=model_path,
        meta_path=meta_path,
        model_sha=model_sha,
        intra_threads=int(intra_threads),
    ) as (eng, _, _):
        return eng


def _get_face_cropper(backend: str) -> FaceCropper:
    """Cache reusable detector instance to avoid reloading Haar/MediaPipe per scan."""
    return _get_face_cropper_manager().get(backend)


def _active_thresholds_from_bundle(bundle: dict[str, Any], use_tta: bool) -> tuple[float | None, float | None]:
    thrs = bundle.get("calibrated_thresholds") or {}
    mode_key = "flip_tta" if use_tta else "single_pass"
    block = thrs.get(mode_key) or {}
    return block.get("image"), block.get("video")


VIDEO_DETECTION_MODES = (
    ("fast", "Fast Detection (Single-pass)"),
    ("balanced", "Balanced Detection (Default, Flip-TTA)"),
    ("conservative", "Conservative Detection (Low-FPR, Flip-TTA)"),
)


def _resolve_video_detection_config(
    bundle: dict[str, Any],
    video_mode: str,
) -> tuple[bool, float | None, str]:
    """Map user-selected video operating mode strictly to frozen bundle metadata thresholds."""
    thrs = bundle.get("calibrated_thresholds") or {}
    sp = thrs.get("single_pass") or {}
    tta = thrs.get("flip_tta") or {}
    if video_mode == "fast":
        return False, sp.get("video"), "Fast Detection (Single-pass)"
    if video_mode == "conservative":
        return True, tta.get("low_fpr_video"), "Conservative Detection (Low-FPR Flip-TTA)"
    return True, tta.get("video"), "Balanced Detection (Flip-TTA)"


# ---------------------------------------------------------------------------
# Reliable offline visual rendering helpers
# ---------------------------------------------------------------------------


def _build_score_gauge_html(pres: dict[str, Any]) -> str:
    """Build an accessible inline SVG horizontal Manipulation Score gauge (0% to 100%)."""
    s = pres.get("score")
    t = pres.get("threshold")
    if s is None or t is None:
        return ""
    s_pct = max(0.0, min(100.0, s * 100.0))
    t_pct = max(0.0, min(100.0, t * 100.0))
    b_low = max(0.0, min(100.0, pres["review_band_low"] * 100.0))
    b_high = max(0.0, min(100.0, pres["review_band_high"] * 100.0))
    tone = pres["display_tone"]
    marker_fill = "#d29922" if tone == "amber" else ("#f85149" if tone == "red" else "#3fb950")
    score_label_x = max(5.5, min(94.5, s_pct))
    thr_label_x = max(8.0, min(92.0, t_pct))
    band_width = max(0.5, b_high - b_low)

    return (
        f'<div style="margin-top:0.75rem;" role="img" '
        f'aria-label="Manipulation score {s_pct:.2f} percent, threshold {t_pct:.2f} percent, '
        f'review band {b_low:.1f} to {b_high:.1f} percent">'
        f'<div style="display:flex;justify-content:space-between;font-size:0.72rem;color:#8b949e;margin-bottom:0.2rem;">'
        f'<span>0% (Low score)</span>'
        f'<span style="color:#d29922;font-weight:600;">Review band: {b_low:.1f}%–{b_high:.1f}% (UX heuristic)</span>'
        f'<span>100% (High score)</span>'
        f'</div>'
        f'<svg viewBox="0 0 100 18" preserveAspectRatio="none" style="width:100%;height:30px;display:block;overflow:visible;">'
        f'<rect x="0" y="6" width="100" height="6" rx="3" fill="#21262d" stroke="#30363d" stroke-width="0.3"/>'
        f'<rect x="{b_low:.2f}" y="6" width="{band_width:.2f}" height="6" fill="#d29922" opacity="0.45"/>'
        f'<line x1="{t_pct:.2f}" y1="3.0" x2="{t_pct:.2f}" y2="15.0" stroke="#f0f6fc" stroke-width="0.8"/>'
        f'<circle cx="{s_pct:.2f}" cy="9" r="2.7" fill="{marker_fill}" stroke="#0d1117" stroke-width="0.65"/>'
        f'</svg>'
        f'<div style="position:relative;height:1.15rem;font-size:0.7rem;">'
        f'<span style="position:absolute;left:{thr_label_x:.2f}%;transform:translateX(-50%);color:#f0f6fc;font-weight:700;white-space:nowrap;">'
        f'Threshold {t_pct:.2f}%</span>'
        f'</div>'
        f'<div style="font-size:0.74rem;color:{marker_fill};font-weight:700;text-align:right;margin-top:-0.1rem;">'
        f'Current Score: {s_pct:.2f}% ({html.escape(pres["margin_text"])})'
        f'</div>'
        f'</div>'
    )


def _render_evidence_panel(
    container,
    png_bytes: bytes,
    *,
    title: str,
    caption: str,
    download_filename: str,
    key_prefix: str,
    expected_size: tuple[int, int] | None = (224, 224),
) -> bool:
    """Validate PNG bytes and render an offline embedded base64 data URI evidence card."""
    safe_title = html.escape(title)
    safe_caption = html.escape(caption)
    try:
        validated_bytes, width, height = validate_png_bytes(
            png_bytes, expected_size=expected_size, normalize_rgb=True
        )
        data_uri = png_bytes_to_data_uri(validated_bytes, expected_size=(width, height))
    except Exception as exc:
        container.error(f"Could not render **{title}**: {exc}")
        return False

    container.markdown(
        f"""
        <figure class="fx-ev-figure">
            <figcaption class="fx-ev-title">{safe_title}</figcaption>
            <div class="fx-ev-img-wrap">
                <img src="{data_uri}" alt="{safe_title}" width="{width}" height="{height}"/>
            </div>
            <div class="fx-ev-caption">{safe_caption}</div>
        </figure>
        """,
        unsafe_allow_html=True,
    )
    safe_dl = html.escape(Path(download_filename).name, quote=True)
    btn_l, btn_r = container.columns(2)
    # Offline base64 anchor download bypasses Streamlit 1.60 Starlette /media/*.png HTTP 500 bug.
    btn_l.markdown(
        f'<a class="fx-ev-dl-link" href="{data_uri}" download="{safe_dl}" '
        f'aria-label="Download {safe_title} PNG">PNG</a>',
        unsafe_allow_html=True,
    )
    with btn_r.popover("Enlarge", width="stretch"):
        st.markdown(
            f'<div style="text-align:center;">'
            f'<img src="{data_uri}" alt="{safe_title}" '
            f'style="width:100%;max-width:448px;height:auto;border-radius:8px;border:1px solid #30363d;"/>'
            f'<div style="font-size:0.8rem;color:#c9d1d9;margin-top:0.4rem;">{safe_title} ({width}×{height} px)</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    return True


def _render_bundle_notice(bundle: dict[str, Any]) -> None:
    if bundle["status"] == "missing":
        missing_str = ", ".join(bundle["missing_files"])
        st.warning(
            f"**Deployment bundle not found** at `{bundle['bundle_dir']}`.\n\n"
            f"Missing file(s): `{missing_str}`.\n\n"
            f"Extract `MEViT_Phase8_Deployment.zip` "
            f"(SHA-256: `{EXPECTED_DEPLOYMENT_ZIP_SHA256}`) into `checkpoints/onnx/` "
            f"(or set `MEVIT_MODEL_DIR`). Required files: `{', '.join(BUNDLE_REQUIRED_FILES)}`. "
            "No predictions are issued without a verified bundle."
        )
    elif bundle["status"] == "invalid":
        err_lines = "\n".join(f"- {e}" for e in bundle["errors"])
        st.error(
            f"**Deployment bundle integrity check failed — inference is blocked.**\n\n{err_lines}"
        )


def _render_topbar(bundle: dict[str, Any]) -> None:
    if bundle["ready"] and bundle["academic_demo_mode"]:
        chip_html = '<span class="fx-mode-chip">Academic Demonstration Mode</span>'
    elif bundle["ready"]:
        chip_html = '<span class="fx-mode-chip fx-mode-chip-green">Bundle Verified</span>'
    else:
        chip_html = '<span class="fx-mode-chip">Inference Unavailable</span>'

    st.markdown(
        f"""
        <div class="fx-topbar">
            <div>
                <h1 class="fx-title">ConvFormer-Nano</h1>
                <p class="fx-subtitle">Offline Deepfake &amp; AI-Generated Face Analysis &middot; Powered by QuantaConvViT</p>
            </div>
            <div>{chip_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Analysis execution (Stages 3–4, called ONLY on explicit Analyze Media click)
# ---------------------------------------------------------------------------


def _run_analysis(
    *,
    raw_bytes: bytes,
    filename: str,
    ext: str,
    sha256_hex: str,
    metadata: dict[str, Any],
    bundle: dict[str, Any],
    use_tta: bool,
    detector_backend: str,
    review_band: float,
    progress_bar,
    status_box,
    sha256_ms: float = 0.0,
    metadata_inspect_ms: float = 0.0,
    effective_threads: int | None = None,
    video_mode: str = "balanced",
) -> dict[str, Any]:
    t_total_start_ns = time.perf_counter_ns()
    is_video = ext == "mp4"
    timings: dict[str, float] = {
        "sha256_ms": float(sha256_ms),
        "metadata_inspect_ms": float(metadata_inspect_ms),
    }

    progress_bar.progress(35)
    status_box.info("Decoding media and detecting largest visible face (1.3× expanded crop)...")

    t0_ns = time.perf_counter_ns()
    if is_video:
        vid_info = sample_video_bytes(raw_bytes, num_frames=MAX_VIDEO_SAMPLED_FRAMES)
        sampled_records = vid_info["frames"]
        frames_sampled = len(sampled_records)
        timings["video_sample_ms"] = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
    else:
        img_rgb = _decode_image_bytes(raw_bytes)
        sampled_records = [{"frame_index": 0, "timestamp_sec": None, "frame_rgb": img_rgb}]
        frames_sampled = 1
        timings["image_decode_ms"] = (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    t0_ns = time.perf_counter_ns()
    cropper_mgr = _get_face_cropper_manager()
    active_backend = str(detector_backend)
    fallback_reason: str | None = None
    valid_crops: list[dict[str, Any]] = []
    for rec in sampled_records:
        det, active_backend, fallback_reason = cropper_mgr.crop_face(
            detector_backend,
            rec["frame_rgb"],
            scale=1.3,
            out_size=224,
        )
        if det["face_detected"] and det["crop_rgb"] is not None:
            valid_crops.append(
                {
                    "frame_index": rec["frame_index"],
                    "timestamp_sec": rec["timestamp_sec"],
                    "crop_rgb": det["crop_rgb"],
                    "bbox": det["bbox"],
                    "det_confidence": det["confidence"],
                }
            )
    timings["detect_crop_ms"] = (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    if not valid_crops:
        t_db_ns = time.perf_counter_ns()
        row_id = save_maps(filename, sha256_hex, "NO_FACE", None, None, None, root=_data_root())
        timings["sqlite_write_ms"] = (time.perf_counter_ns() - t_db_ns) / 1_000_000.0
        timings["model_init_ms"] = 0.0
        total_ms = (time.perf_counter_ns() - t_total_start_ns) / 1_000_000.0
        timings["total_analysis_ms"] = total_ms
        progress_bar.progress(100)
        status_box.warning("Analysis complete: No human face detected.")
        return {
            "status": "no_face",
            "verdict": "NO_FACE",
            "fake_probability": None,
            "threshold_used": None,
            "review_band": review_band,
            "model_version": (bundle.get("metadata") or {}).get("model_version", "N/A"),
            "tta_enabled": bool(use_tta),
            "media_type": "MP4 Video" if is_video else f"{ext.upper()} Image",
            "is_video": is_video,
            "frames_sampled": frames_sampled,
            "frames_analyzed": 0,
            "inference_latency_ms": 0.0,
            "total_latency_ms": total_ms,
            "timings": timings,
            "detector_backend": active_backend,
            "detector_fallback_reason": fallback_reason,
            "row_id": row_id,
            "images": None,
            "frame_results": [],
            "evidence_frame": None,
            "sha256": sha256_hex,
            "metadata": metadata,
            "filename": filename,
            "pdf_bytes": None,
            "pdf_saved_path": None,
            "pdf_filename": None,
        }

    progress_bar.progress(70)
    status_box.info("Running CPU-only ONNX Runtime inference and generating visual evidence...")

    if effective_threads is None:
        _, resolved_rt = _active_runtime_resolution()
        effective_threads = int(resolved_rt["effective_threads"])

    if is_video:
        vid_tta_flag, vid_thr_override, vid_mode_label = _resolve_video_detection_config(bundle, video_mode)
    else:
        vid_tta_flag, vid_thr_override, vid_mode_label = bool(use_tta), None, "Single-Image"

    engine_mgr = _get_engine_manager()
    with engine_mgr.acquire(
        model_path=bundle["model_path"],
        meta_path=bundle["meta_path"],
        model_sha=bundle["hashes"]["int8_onnx_sha256"],
        intra_threads=int(effective_threads),
    ) as (engine, model_init_ms, _):
        timings["model_init_ms"] = float(model_init_ms)
        t_inf_call_ns = time.perf_counter_ns()
        if is_video:
            pred = engine.predict_video_crops(
                [c["crop_rgb"] for c in valid_crops],
                use_tta=vid_tta_flag,
                threshold=vid_thr_override,
                evidence_frame="highest_prob",
            )
            t_post_ns = time.perf_counter_ns()
            rep_idx = int(pred["representative_index"])
            ev = valid_crops[rep_idx]
            ev_crop = ev["crop_rgb"]
            ev_fmaps = pred["feature_maps"]
            frame_rows = [
                {
                    "frame_index": valid_crops[i]["frame_index"],
                    "timestamp_sec": valid_crops[i]["timestamp_sec"],
                    "manipulation_score": float(prob),
                    "is_evidence_frame": (i == rep_idx),
                }
                for i, prob in enumerate(pred["frame_probabilities"])
            ]
            evidence_info = {
                "frame_index": ev["frame_index"],
                "timestamp_sec": ev["timestamp_sec"],
                "manipulation_score": float(pred["evidence_fake_probability"]),
                "selection_mode": "highest_prob",
            }
            agg_ms = (time.perf_counter_ns() - t_post_ns) / 1_000_000.0
        else:
            pred = engine.predict_crop(valid_crops[0]["crop_rgb"], use_tta=use_tta)
            t_post_ns = time.perf_counter_ns()
            ev_crop = valid_crops[0]["crop_rgb"]
            ev_fmaps = pred["feature_maps"]
            frame_rows = []
            evidence_info = {
                "frame_index": 0,
                "timestamp_sec": None,
                "manipulation_score": float(pred["fake_probability"]),
                "selection_mode": "single_image",
            }
            agg_ms = (time.perf_counter_ns() - t_post_ns) / 1_000_000.0
        inf_call_ms = (t_post_ns - t_inf_call_ns) / 1_000_000.0
    onnx_exec_ms = float(pred["latency_ms"])
    timings["preprocess_ms"] = max(0.0, inf_call_ms - onnx_exec_ms)
    timings["onnx_exec_ms"] = onnx_exec_ms
    timings["aggregation_ms"] = agg_ms

    t0_ns = time.perf_counter_ns()
    activation_rgb = generate_activation_cam_overlay(ev_crop, ev_fmaps, alpha=0.45)
    timings["activation_cam_ms"] = (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    t0_ns = time.perf_counter_ns()
    ela_rgb = generate_ela_map(ev_crop, jpeg_quality=90, out_size=224)
    timings["ela_ms"] = (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    t0_ns = time.perf_counter_ns()
    crop_png = png(ev_crop)
    act_png = png(activation_rgb)
    ela_png = png(ela_rgb)
    timings["evidence_encode_ms"] = (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    t0_ns = time.perf_counter_ns()
    row_id = save_maps(
        filename,
        sha256_hex,
        pred["verdict"],
        float(pred["fake_probability"]),
        act_png,
        ela_png,
        root=_data_root(),
        filename_suffix="_activation",
    )
    timings["sqlite_write_ms"] = (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    total_ms = (time.perf_counter_ns() - t_total_start_ns) / 1_000_000.0
    timings["total_analysis_ms"] = total_ms

    progress_bar.progress(100)
    status_box.empty()
    progress_bar.empty()

    return {
        "status": "ok",
        "verdict": pred["verdict"],
        "fake_probability": float(pred["fake_probability"]),
        "threshold_used": float(pred["threshold_used"]),
        "review_band": review_band,
        "model_version": pred["model_version"],
        "tta_enabled": bool(pred["tta_enabled"]),
        "video_detection_mode": vid_mode_label if is_video else None,
        "media_type": "MP4 Video" if is_video else f"{ext.upper()} Image",
        "is_video": is_video,
        "frames_sampled": frames_sampled,
        "frames_analyzed": len(valid_crops),
        "inference_latency_ms": float(pred["latency_ms"]),
        "total_latency_ms": float(total_ms),
        "timings": timings,
        "detector_backend": active_backend,
        "detector_fallback_reason": fallback_reason,
        "row_id": row_id,
        "images": (crop_png, act_png, ela_png),
        "frame_results": frame_rows,
        "evidence_frame": evidence_info,
        "sha256": sha256_hex,
        "metadata": metadata,
        "filename": filename,
        "pdf_bytes": None,
        "pdf_saved_path": None,
        "pdf_filename": None,
    }


def _generate_pdf_for_scan(scan: dict[str, Any], bundle: dict[str, Any]) -> None:
    """Explicitly generate & persist a single PDF for the active scan (never called on render)."""
    detail_text = (
        f"Frames analyzed: {scan['frames_analyzed']}/{scan['frames_sampled']} | "
        f"Detector: {scan['detector_backend']} | Model: {scan['model_version']}"
    )
    if scan["is_video"] and scan["evidence_frame"]:
        ev = scan["evidence_frame"]
        ts_lbl = f"{ev['timestamp_sec']:.2f}s" if ev["timestamp_sec"] is not None else "unknown"
        if scan.get("video_detection_mode"):
            detail_text += f" | Mode: {scan['video_detection_mode']}"
        detail_text += f" | Evidence frame #{ev['frame_index']} ({ts_lbl}, score {ev['manipulation_score'] * 100.0:.2f}%)"

    pdf_name = f"MEViT_Report_Scan_{int(scan['row_id']):03d}.pdf"
    t0 = time.perf_counter()
    pdf_bytes = generate_forensic_pdf(
        filename=scan["filename"],
        sha256=scan["sha256"],
        metadata=scan["metadata"],
        verdict=scan["verdict"],
        fake_probability=scan["fake_probability"],
        threshold_used=scan["threshold_used"],
        review_band=float(scan.get("review_band", DEFAULT_REVIEW_BAND)),
        model_version=scan["model_version"],
        record_id=scan["row_id"],
        media_type=scan["media_type"],
        tta_enabled=scan["tta_enabled"],
        frames_analyzed=scan["frames_analyzed"],
        frames_sampled=scan["frames_sampled"],
        inference_latency_ms=scan["inference_latency_ms"],
        total_latency_ms=scan["total_latency_ms"],
        detector_backend=scan["detector_backend"],
        images=scan["images"],
        detail=detail_text,
        academic_demo=bool(bundle.get("academic_demo_mode", True)),
    )
    saved_rel = save_pdf(scan["row_id"], pdf_bytes, root=_data_root(), preferred_filename=pdf_name)
    scan["pdf_bytes"] = pdf_bytes
    scan["pdf_saved_path"] = str(saved_rel)
    scan["pdf_filename"] = Path(saved_rel).name
    scan["pdf_gen_ms"] = (time.perf_counter() - t0) * 1000.0


def _reset_analysis_state() -> None:
    for key in ("current_scan", "current_scan_key", "pdf_error"):
        st.session_state.pop(key, None)


def _render_results(scan: dict[str, Any], bundle: dict[str, Any]) -> None:
    pres = evaluate_score_presentation(
        scan["fake_probability"],
        scan["threshold_used"],
        verdict=scan["verdict"],
        review_band=float(scan.get("review_band", DEFAULT_REVIEW_BAND)),
    )
    tone = pres["display_tone"]
    tone_card_cls = f"fx-tone-{tone}"
    tone_pill_cls = f"fx-pill-{tone}"
    headline_color = "#d29922" if tone == "amber" else ("#f85149" if tone == "red" else "#3fb950")

    # Row 1 — Verdict / Review Status + Manipulation Score visualization
    if pres["binary_verdict"] == "NO_FACE":
        st.markdown(
            f"""
            <div class="fx-verdict-card {tone_card_cls}">
                <span class="fx-status-pill {tone_pill_cls}">Workflow Status</span>
                <div style="font-size:1.7rem;font-weight:800;color:{headline_color};margin-top:0.3rem;">NO FACE</div>
                <div style="font-size:0.9rem;color:#c9d1d9;margin-top:0.2rem;">
                    No human face detected. Analysis requires a visible human face.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        gauge_html = _build_score_gauge_html(pres)
        safe_status = html.escape(pres["display_status"])
        safe_sub = html.escape(pres["display_subtitle"])
        safe_margin = html.escape(pres["margin_text"])
        safe_bin = html.escape(pres["binary_verdict"])
        st.markdown(
            f"""
            <div class="fx-verdict-card {tone_card_cls}">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:1rem;">
                    <div>
                        <span class="fx-status-pill {tone_pill_cls}">{safe_status}</span>
                        <div style="font-size:1.15rem;font-weight:700;color:{headline_color};margin-top:0.32rem;">{safe_sub}</div>
                        <div style="font-size:0.84rem;color:#8b949e;margin-top:0.2rem;">
                            Technical classification: <strong style="color:#f0f6fc;">{safe_bin}</strong> &nbsp;·&nbsp;
                            Threshold margin: <strong style="color:#f0f6fc;">{safe_margin}</strong>
                        </div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:0.7rem;font-weight:700;letter-spacing:0.05em;text-transform:uppercase;color:#8b949e;">Manipulation Score</div>
                        <div style="font-size:2rem;font-weight:800;color:#f0f6fc;line-height:1.05;">{pres['score_pct']:.2f}%</div>
                        <div style="font-size:0.72rem;color:#8b949e;">Uncalibrated model score</div>
                    </div>
                </div>
                {gauge_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Row 2 — Compact 4-tile telemetry strip
    k1, k2, k3, k4 = st.columns(4)
    thr_display = f"{pres['threshold_pct']:.2f}%" if pres["threshold_pct"] is not None else "N/A"
    mode_display = f"{'Flip-TTA' if scan['tta_enabled'] else 'Single-pass'} · {'Video' if scan['is_video'] else 'Image'}"
    for col, lbl, val, sub in (
        (k1, "Decision Threshold", thr_display, f"Review band: ±{scan.get('review_band', DEFAULT_REVIEW_BAND) * 100:.0f} pp"),
        (k2, "Inference Time", f"{scan['inference_latency_ms']:.1f} ms" if scan["verdict"] != "NO_FACE" else "Skipped", f"Total: {scan['total_latency_ms']:.1f} ms"),
        (k3, "Analyzed Frames", f"{scan['frames_analyzed']} / {scan['frames_sampled']}", f"Scan ID #{scan['row_id']}"),
        (k4, "Active Detection Mode", mode_display, f"Detector: {scan['detector_backend']}"),
    ):
        col.markdown(
            f"""
            <div class="fx-kpi">
                <div class="fx-kpi-label">{html.escape(lbl)}</div>
                <div class="fx-kpi-val">{html.escape(val)}</div>
                <div class="fx-kpi-sub">{html.escape(sub)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Row 3 — Three aligned offline evidence panels
    if scan["verdict"] != "NO_FACE" and scan["images"] is not None:
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        e1, e2, e3 = st.columns(3)
        ela_cap = (
            "Simulated JPEG Q90 recompression differences; cannot independently prove manipulation."
            if (scan["is_video"] or scan["media_type"].startswith(("PNG", "WEBP")))
            else "JPEG Q90 recompression differences; cannot independently prove manipulation."
        )
        rid = int(scan["row_id"])
        _render_evidence_panel(
            e1,
            scan["images"][0],
            title="Expanded Face Crop",
            caption="1.3× largest face crop clamped to image boundaries (224×224 RGB).",
            download_filename=f"MEViT_Scan_{rid:03d}_crop.png",
            key_prefix=f"ev_crop_{rid}",
        )
        _render_evidence_panel(
            e2,
            scan["images"][1],
            title="Spatial Activation Heatmap",
            caption="Strong neural activations (NOT class-specific Grad-CAM).",
            download_filename=f"MEViT_Scan_{rid:03d}_activation.png",
            key_prefix=f"ev_act_{rid}",
        )
        _render_evidence_panel(
            e3,
            scan["images"][2],
            title="Error Level Analysis (JPEG Q90)",
            caption=ela_cap,
            download_filename=f"MEViT_Scan_{rid:03d}_ela.png",
            key_prefix=f"ev_ela_{rid}",
        )

    # Row 4 — Explicit PDF workflow & Analyze Another File
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    a1, a2, a3 = st.columns([1.2, 1.2, 1.2])
    pdf_ready = scan.get("pdf_bytes") is not None
    if not pdf_ready:
        if a1.button("Generate Report", type="primary", key=f"gen_pdf_{scan['row_id']}", width="stretch"):
            try:
                _generate_pdf_for_scan(scan, bundle)
                st.session_state.pop("pdf_error", None)
                st.rerun()
            except Exception as exc:
                st.session_state["pdf_error"] = str(exc)
    else:
        a1.download_button(
            label="Download PDF",
            data=scan["pdf_bytes"],
            file_name=scan["pdf_filename"],
            mime="application/pdf",
            type="primary",
            key=f"dl_pdf_{scan['row_id']}",
            width="stretch",
        )
    if a2.button("Analyze Another File", type="secondary", key=f"another_{scan['row_id']}", width="stretch"):
        _reset_analysis_state()
        st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
        st.rerun()
    if pdf_ready:
        a3.success(f"Saved: `{scan['pdf_filename']}`")
    if st.session_state.get("pdf_error"):
        st.error(f"PDF report generation failed: {st.session_state.pop('pdf_error')}")

    # Video per-frame breakdown
    if scan["is_video"] and scan["frame_results"]:
        st.markdown("##### Video Per-Frame Manipulation Scores")
        ev = scan["evidence_frame"]
        ts_text = f"{ev['timestamp_sec']:.2f} s" if ev["timestamp_sec"] is not None else "unknown timestamp"
        st.caption(
            f"Aggregate video Manipulation Score: **{scan['fake_probability'] * 100.0:.2f}%** "
            f"(mean across {scan['frames_analyzed']} valid face frames; threshold **{scan['threshold_used'] * 100.0:.2f}%**). "
            f"Visual evidence shows the **highest-scoring frame** (#{ev['frame_index']}, {ts_text}, "
            f"score **{ev['manipulation_score'] * 100.0:.2f}%**)."
        )
        st.bar_chart({f"F{r['frame_index']}": r["manipulation_score"] for r in scan["frame_results"]})
        st.dataframe(
            [
                {
                    "Frame Index": r["frame_index"],
                    "Timestamp (s)": f"{r['timestamp_sec']:.2f}" if r["timestamp_sec"] is not None else "N/A",
                    "Manipulation Score": f"{r['manipulation_score'] * 100.0:.2f}%",
                    "Evidence Panel": "Yes (highest)" if r["is_evidence_frame"] else "",
                }
                for r in scan["frame_results"]
            ],
            width="stretch",
            hide_index=True,
        )

    # Expandable technical details (keeps main view clean & immediately actionable)
    with st.expander("Technical Details — Integrity, Metadata, Model & Timings", expanded=False):
        meta = scan.get("metadata") or {}
        exif = meta.get("exif") or {}
        keywords = meta.get("xmp_hits") or meta.get("keywords") or []
        st.markdown("**SHA-256 Fingerprint (untouched uploaded bytes)**")
        st.markdown(f'<div class="fx-sha-box">{html.escape(scan["sha256"])}</div>', unsafe_allow_html=True)
        tc1, tc2 = st.columns(2)
        with tc1:
            st.markdown(f"- **EXIF Status:** `{meta.get('status', 'metadata_unavailable')}`")
            st.markdown(f"- **Description:** {metadata_description(meta)}")
            st.markdown(f"- **Camera:** {exif.get('Make', 'N/A')} {exif.get('Model', '')}".strip())
            st.markdown(f"- **Software:** {exif.get('Software', 'N/A')}")
            st.markdown(f"- **Original Timestamp:** {exif.get('DateTimeOriginal', 'N/A')}")
            st.markdown(f"- **XMP / Keyword Hits:** {', '.join(keywords) if keywords else 'None'}")
            st.markdown(
                f"- **C2PA Marker:** {'Present (unverified)' if meta.get('c2pa_marker_present') else 'Not found'}"
            )
        with tc2:
            st.markdown(f"- **Model Version:** `{scan['model_version']}`")
            st.markdown(f"- **Detector Backend:** `{scan['detector_backend']}`")
            if scan.get("detector_fallback_reason"):
                st.markdown(f"- **Detector Fallback Reason:** `{scan['detector_fallback_reason']}`")
            st.markdown(f"- **Flip-TTA:** `{'Enabled' if scan['tta_enabled'] else 'Disabled'}`")
            st.markdown(f"- **Threshold Margin:** `{pres['margin_text']}`")
            if scan.get("timings"):
                st.json({k: round(v, 2) for k, v in scan["timings"].items()})
        if scan.get("pdf_saved_path"):
            st.caption(f"Archived PDF path: `{scan['pdf_saved_path']}`")

    with st.expander("Performance Details (Local Monotonic Timing)", expanded=False):
        t_data = dict(scan.get("timings") or {})
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Model Init", f"{t_data.get('model_init_ms', 0.0):.2f} ms")
        p2.metric("ONNX Execution", f"{t_data.get('onnx_exec_ms', scan.get('inference_latency_ms', 0.0)):.2f} ms")
        p3.metric("Total Analysis", f"{t_data.get('total_analysis_ms', scan.get('total_latency_ms', 0.0)):.2f} ms")
        p4.metric("PDF Generation", f"{scan['pdf_gen_ms']:.2f} ms" if scan.get("pdf_gen_ms") is not None else "Not generated")
        st.caption(
            "Timings are measured locally via `time.perf_counter_ns()` for display only — "
            "not stored in SQLite and never transmitted over any network."
        )
        if t_data:
            st.json({k: round(float(v), 2) for k, v in t_data.items()})

    st.markdown(
        f'<div class="fx-disclaimer"><strong>Privacy &amp; Academic Notice:</strong> '
        f'100% offline local processing — files never leave this computer. '
        f'{html.escape(SCORE_DISCLOSURE)} {html.escape(REVIEW_BAND_DISCLOSURE)}</div>',
        unsafe_allow_html=True,
    )


def _render_analyze_page(
    bundle: dict[str, Any],
    use_tta: bool,
    detector_backend: str,
    review_band: float,
    video_mode: str = "balanced",
) -> None:
    _render_bundle_notice(bundle)

    current = st.session_state.get("current_scan")
    if current is not None:
        _render_results(current, bundle)
        return

    nonce = st.session_state.get("uploader_nonce", 0)
    uploaded = st.file_uploader(
        "Upload face image or short MP4 video (JPG, JPEG, PNG, WEBP, MP4 — max 25 MiB)",
        type=list(ALLOWED_EXTENSIONS),
        key=f"uploader_{nonce}",
    )
    if uploaded is None:
        st.markdown(
            '<div class="fx-card" style="text-align:center;color:#8b949e;padding:1.1rem;">'
            'Drop a face image or short MP4 clip above to inspect offline on CPU. '
            'No files are uploaded externally or analyzed automatically.'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    raw_bytes = uploaded.getvalue()
    ok, ext_or_err = _validate_upload_bytes(raw_bytes, uploaded.name)
    if not ok:
        st.error(ext_or_err)
        return
    ext = ext_or_err
    is_video = ext == "mp4"

    p_col, i_col = st.columns([1.15, 1.85])
    with p_col:
        if is_video:
            st.video(raw_bytes)
        else:
            try:
                preview_rgb = _decode_image_bytes(raw_bytes)
                preview_uri = _array_to_preview_data_uri(preview_rgb)
                safe_name = html.escape(uploaded.name)
                st.markdown(
                    f'<div class="fx-preview-wrap"><img src="{preview_uri}" alt="{safe_name}"/></div>',
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                st.error(f"Could not decode image: {exc}")
                return

    t_sha_ns = time.perf_counter_ns()
    sha256_hex = compute_sha256_bytes(raw_bytes)
    sha256_ms = (time.perf_counter_ns() - t_sha_ns) / 1_000_000.0
    prior_scans = find_by_sha256(sha256_hex, db_path=_data_root() / "data/local_outputs.db")

    with i_col:
        safe_fn = html.escape(uploaded.name)
        prior_note = (
            f"<div style='color:#d29922;margin-top:0.35rem;font-size:0.8rem;'>"
            f"Previously scanned (Scan #{prior_scans[0]['id']}, {html.escape(str(prior_scans[0]['verdict']))}).</div>"
            if prior_scans
            else ""
        )
        st.markdown(
            f"""
            <div class="fx-card">
                <div style="font-size:0.92rem;"><strong>File:</strong> {safe_fn}</div>
                <div style="font-size:0.84rem;color:#8b949e;margin-top:0.2rem;">
                    {'MP4 Video' if is_video else f'{ext.upper()} Image'} &nbsp;·&nbsp; {_format_bytes(len(raw_bytes))}
                    &nbsp;·&nbsp; Flip-TTA: {'On' if use_tta else 'Off'}
                </div>
                {prior_note}
            </div>
            """,
            unsafe_allow_html=True,
        )
        b1, b2 = st.columns([1.4, 1.0])
        analyze_clicked = b1.button(
            "Analyze Media",
            type="primary",
            disabled=not bundle["ready"],
            width="stretch",
        )
        if b2.button("Clear Selection", type="secondary", width="stretch"):
            _reset_analysis_state()
            st.session_state["uploader_nonce"] = nonce + 1
            st.rerun()

    if analyze_clicked:
        t_meta_ns = time.perf_counter_ns()
        metadata = inspect_metadata(raw_bytes, filename=uploaded.name)
        metadata_inspect_ms = (time.perf_counter_ns() - t_meta_ns) / 1_000_000.0
        _, resolved_rt = _active_runtime_resolution()
        progress = st.progress(10)
        status = st.empty()
        try:
            scan = _run_analysis(
                raw_bytes=raw_bytes,
                filename=uploaded.name,
                ext=ext,
                sha256_hex=sha256_hex,
                metadata=metadata,
                bundle=bundle,
                use_tta=use_tta,
                detector_backend=detector_backend,
                review_band=review_band,
                progress_bar=progress,
                status_box=status,
                sha256_ms=sha256_ms,
                metadata_inspect_ms=metadata_inspect_ms,
                effective_threads=int(resolved_rt["effective_threads"]),
                video_mode=video_mode,
            )
            st.session_state["current_scan"] = scan
            st.rerun()
        except Exception as exc:
            progress.empty()
            status.empty()
            st.error(f"Analysis failed — no verdict issued: {exc}")


def _render_history_page() -> None:
    st.markdown("#### Scan History (Local SQLite)")
    st.caption(
        "Stored strictly in single table `saved_outputs` inside `data/local_outputs.db`. "
        "Historical rows do not store the active decision threshold, so thresholds are never inferred retroactively."
    )
    rows = list_recent_outputs(limit=50, db_path=_data_root() / "data/local_outputs.db")
    if not rows:
        st.info("No scans recorded yet.")
        return

    st.dataframe(
        [
            {
                "ID": r["id"],
                "Timestamp": r["created_at"],
                "Filename": r["filename"],
                "Technical Verdict": r["verdict"],
                "Manipulation Score": f"{r['fake_probability'] * 100.0:.2f}%" if r["fake_probability"] is not None else "NULL",
                "Threshold": "Not recorded",
                "PDF": "Saved" if r["pdf_path"] else "—",
            }
            for r in rows
        ],
        width="stretch",
        hide_index=True,
    )

    selected_id = st.selectbox("Inspect saved scan record", options=[r["id"] for r in rows])
    selected = next((r for r in rows if r["id"] == selected_id), None)
    if selected:
        st.markdown(f'<div class="fx-sha-box">{html.escape(selected["sha256"])}</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        g_path = (_data_root() / selected["gradcam_path"]) if selected["gradcam_path"] else None
        e_path = (_data_root() / selected["ela_path"]) if selected["ela_path"] else None
        if g_path and g_path.is_file():
            _render_evidence_panel(
                c1,
                g_path.read_bytes(),
                title="Spatial Activation Heatmap",
                caption="Stored in gradcam_path (NOT class-specific Grad-CAM).",
                download_filename=g_path.name,
                key_prefix=f"hist_act_{selected['id']}",
            )
        else:
            c1.caption("No activation map stored for this record.")
        if e_path and e_path.is_file():
            _render_evidence_panel(
                c2,
                e_path.read_bytes(),
                title="Error Level Analysis (JPEG Q90)",
                caption="Stored JPEG Q90 recompression diff visualization.",
                download_filename=e_path.name,
                key_prefix=f"hist_ela_{selected['id']}",
            )
        else:
            c2.caption("No ELA map stored for this record.")
        if selected["pdf_path"]:
            p_path = _data_root() / selected["pdf_path"]
            if p_path.is_file():
                st.download_button(
                    f"Download PDF ({p_path.name})",
                    data=p_path.read_bytes(),
                    file_name=p_path.name,
                    mime="application/pdf",
                    key=f"hist_pdf_{selected['id']}",
                )


def _render_model_info_page(bundle: dict[str, Any]) -> None:
    st.markdown("#### Model Information & Validation Receipts")
    if not bundle["ready"]:
        _render_bundle_notice(bundle)
        return

    meta = bundle["metadata"] or {}
    arch = meta.get("architecture") or {}
    quant = meta.get("quantization") or {}
    receipt = bundle["validated_receipt"] or {}
    thrs = bundle["calibrated_thresholds"] or {}
    status = meta.get("status") or {}

    c1, c2, c3, c4 = st.columns(4)
    for col, lbl, val, sub in (
        (c1, "Backbone", str(arch.get("backbone", "efficientnet_b4")), "3 frozen SRM + 6-layer ViT"),
        (c2, "Parameters", f"{arch.get('total_parameters', 0):,}", "224×224 RGB input"),
        (c3, "Quantization", str(quant.get("mode", "dynamic_linear")), f"{float(quant.get('int8_mib', 0.0)):.2f} MiB"),
        (c4, "Active Policy", str(receipt.get("fp32_parity_policy_version", "N/A")), "Full FP32 fidelity passed"),
    ):
        col.markdown(
            f'<div class="fx-kpi"><div class="fx-kpi-label">{html.escape(lbl)}</div>'
            f'<div class="fx-kpi-val">{html.escape(val)}</div>'
            f'<div class="fx-kpi-sub">{html.escape(sub)}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    with st.expander("Calibrated Thresholds & Runtime Contract", expanded=True):
        st.json({"thresholds": thrs, "io_contract": meta.get("io_contract"), "runtime": bundle.get("io_info")})
    with st.expander("Historical Validation Receipt (Separate from Live Runtime & Held-Out Test)", expanded=False):
        st.json(
            {
                "validation_frames": receipt.get("n"),
                "single_pass_fp32_auc": receipt.get("fp32_auc"),
                "single_pass_int8_auc": receipt.get("int8_auc"),
                "flip_tta_fp32_auc": receipt.get("flip_fp32_auc"),
                "flip_tta_int8_auc": receipt.get("flip_int8_auc"),
                "numerical_validation_approved": receipt.get("numerical_validation_approved"),
                "target_laptop_latency_approved": receipt.get("target_laptop_latency_approved"),
                "production_approved": status.get("production_approved", False),
            }
        )
    with st.expander("Artifact SHA-256 Fingerprints", expanded=False):
        st.json(bundle.get("hashes"))


def _render_software_updates_section() -> None:
    """Manual-only Software Updates panel inside About page (zero auto-network calls)."""
    import webbrowser

    cfg = get_update_config()
    prefs_path = resolve_update_prefs_path(_data_root())
    prefs = load_update_preferences(prefs_path)

    st.markdown("##### Software Updates")
    last_checked = prefs.get("last_successful_check_utc") or "Never"
    c1, c2, c3, c4 = st.columns(4)
    for col, lbl, val in (
        (c1, "Product", PRODUCT_NAME),
        (c2, "Installed Version", PRODUCT_VERSION),
        (c3, "Release Channel", str(prefs.get("channel", cfg.channel)).title()),
        (c4, "Update Mode", "Manual"),
    ):
        col.markdown(
            f'<div class="fx-kpi"><div class="fx-kpi-label">{html.escape(lbl)}</div>'
            f'<div class="fx-kpi-val">{html.escape(val)}</div></div>',
            unsafe_allow_html=True,
        )

    st.caption(
        f"Last successful check: **{html.escape(str(last_checked))}**  \n"
        "Update checks contact the official release service only when requested. "
        "Your media and forensic results remain on this device."
    )

    last_click = float(st.session_state.get("update_last_click_ts", 0.0))
    if st.button("Check for Updates", key="btn_check_updates", type="secondary"):
        now_ts = time.monotonic()
        if (now_ts - last_click) >= 1.5 and not st.session_state.get("update_check_in_progress", False):
            st.session_state["update_check_in_progress"] = True
            st.session_state["update_last_click_ts"] = now_ts
            try:
                with st.spinner("Checking for updates..."):
                    res = check_for_updates(cfg, prefs_path=prefs_path)
                st.session_state["update_check_result"] = res
            except Exception:
                st.session_state["update_check_result"] = UpdateCheckResult(
                    status="service_unavailable",
                    message="Unable to check for updates. Your offline forensic tools remain available.",
                    installed_version=PRODUCT_VERSION,
                )
            finally:
                st.session_state["update_check_in_progress"] = False
            prefs = load_update_preferences(prefs_path)

    res: UpdateCheckResult | None = st.session_state.get("update_check_result")
    if res is None:
        if not cfg.is_configured():
            st.info("Update service is not configured yet. Your application remains available offline.")
        else:
            st.caption("Status: Never checked in this session.")
        return

    if res.status == "not_configured":
        st.info("Update service is not configured yet. Your application remains available offline.")
    elif res.status == "up_to_date":
        st.success(html.escape(res.message))
    elif res.status == "not_publicly_approved":
        st.warning(html.escape(res.message))
    elif res.status == "update_available" and res.manifest is not None:
        avail = res.available_version or res.manifest.get("version", "")
        if prefs.get("dismissed_version") == avail:
            st.info(f"Update {html.escape(str(avail))} was dismissed locally (Remind Me Later).")
            return

        rel_date = html.escape(str(res.manifest.get("release_date") or "Unknown"))
        size_mb = float(res.manifest.get("installer_size_bytes", 0)) / (1024**2)
        sha_txt = html.escape(str(res.manifest.get("sha256", "")))
        changes_html = "".join(
            f"<li>{html.escape(str(item))}</li>" for item in (res.manifest.get("changes") or [])
        )
        st.markdown(
            f"""
            <div class="fx-card" style="border-left:4px solid #f0f6fc;">
                <div style="font-size:1rem;font-weight:700;color:#f0f6fc;">
                    A new version of {html.escape(PRODUCT_NAME)} is available.
                </div>
                <div style="font-size:0.84rem;color:#c9d1d9;margin-top:0.35rem;">
                    Installed: <strong>{html.escape(res.installed_version)}</strong> &nbsp;·&nbsp;
                    Available: <strong>{html.escape(str(avail))}</strong> &nbsp;·&nbsp;
                    Released: {rel_date} &nbsp;·&nbsp;
                    Size: {size_mb:.2f} MiB
                </div>
                <div style="font-size:0.74rem;color:#8b949e;margin-top:0.35rem;word-break:break-all;">
                    SHA-256: <code>{sha_txt}</code>
                </div>
                {f'<ul style="font-size:0.82rem;color:#c9d1d9;margin:0.45rem 0 0 1.2rem;">{changes_html}</ul>' if changes_html else ''}
            </div>
            """,
            unsafe_allow_html=True,
        )
        b1, b2, b3 = st.columns(3)
        notes_url = res.manifest.get("release_notes_url")
        if notes_url and b1.button("View Release Notes", key="btn_upd_notes", width="stretch"):
            try:
                safe = validate_https_url(notes_url, allowed_hosts=cfg.trusted_download_hosts)
                webbrowser.open(safe, new=1)
            except Exception:
                st.warning("Release notes URL was rejected by the trusted host allowlist.")

        dl_url = res.manifest.get("download_url")
        if res.manifest.get("public_distribution_approved") is True and dl_url and res.download_allowed:
            if b2.button("Download Update", key="btn_upd_dl", type="primary", width="stretch"):
                try:
                    safe = validate_https_url(dl_url, allowed_hosts=cfg.trusted_download_hosts)
                    webbrowser.open(safe, new=1)
                except Exception:
                    st.warning("Download URL was rejected by the trusted host allowlist.")
        if b3.button("Remind Me Later", key="btn_upd_dismiss", width="stretch"):
            record_dismissed_version(str(avail), prefs_path)
            st.rerun()
    elif res.status in ("offline", "timeout", "service_unavailable"):
        st.warning(html.escape(res.message))
    elif res.status in ("invalid_response", "signature_failed", "unsupported_platform"):
        st.error(html.escape(res.message))
    else:
        st.info(html.escape(res.message))


def _render_cpu_performance_section(bundle: dict[str, Any] | None = None) -> None:
    """Compact CPU runtime profile controls inside the About page (zero OS mutations)."""
    hw = get_cpu_hardware_info()
    prefs_path = _runtime_prefs_path()
    prefs = load_runtime_preferences(prefs_path, logical_cpus=hw["logical_cpus"])
    resolved = resolve_effective_threads(prefs, logical_cpus=hw["logical_cpus"])
    meta = (bundle or {}).get("metadata") or {}
    quant = meta.get("quantization") or {}
    quant_mode = str(quant.get("mode", "dynamic_linear"))
    model_mib = quant.get("int8_mib")
    model_size_txt = f"{float(model_mib):.2f} MiB" if isinstance(model_mib, (int, float)) else "Unavailable"

    st.markdown("##### CPU Performance")
    c1, c2, c3, c4 = st.columns(4)
    for col, lbl, val in (
        (c1, "Processor", str(hw["cpu_name"])),
        (c2, "Cores (Phys / Log)", f"{hw['physical_cores'] or 'N/A'} / {hw['logical_cpus']}"),
        (c3, "Active Profile", PROFILE_LABELS.get(resolved["profile"], resolved["profile"])),
        (c4, "Effective Threads", str(resolved["effective_threads"])),
    ):
        col.markdown(
            f'<div class="fx-kpi"><div class="fx-kpi-label">{html.escape(lbl)}</div>'
            f'<div class="fx-kpi-val" style="font-size:0.9rem;">{html.escape(val)}</div></div>',
            unsafe_allow_html=True,
        )

    st.caption(
        f"ONNX Runtime: `{ort.__version__}` · Provider: `CPUExecutionProvider` · "
        f"Quantization: `{quant_mode}` · Video Strategy: `Sequential (predict_video_crops)` · "
        f"Model Size: `{model_size_txt}` · Status: **100% Offline**"
    )

    profile_keys = list(VALID_PROFILES)
    cur_idx = profile_keys.index(prefs["profile"]) if prefs["profile"] in profile_keys else 0
    selected_profile = st.selectbox(
        "CPU Runtime Profile",
        options=profile_keys,
        index=cur_idx,
        format_func=lambda k: PROFILE_LABELS.get(k, k),
        key="cpu_profile_select",
    )
    custom_val: int | None = prefs.get("custom_threads")
    if selected_profile == "custom":
        default_custom = int(custom_val) if isinstance(custom_val, int) and 1 <= custom_val <= hw["max_safe_threads"] else int(resolved["effective_threads"])
        custom_val = int(
            st.number_input(
                "Custom Intra-Op Threads",
                min_value=1,
                max_value=int(hw["max_safe_threads"]),
                value=default_custom,
                step=1,
                key="cpu_custom_threads",
            )
        )

    st.caption(
        "Higher thread counts may increase CPU utilization, heat, and battery consumption. "
        "Profiles adjust ONNX Runtime threads only and never modify Windows power settings."
    )

    b1, b2 = st.columns(2)
    if b1.button("Apply Settings", key="btn_apply_cpu_profile", type="primary", width="stretch"):
        new_prefs = {
            "schema_version": 1,
            "profile": selected_profile,
            "custom_threads": custom_val if selected_profile == "custom" else None,
        }
        new_res = resolve_effective_threads(new_prefs, logical_cpus=hw["logical_cpus"])
        # Pre-build replacement engine safely if bundle ready; preserve existing engine on failure
        if bundle and bundle.get("ready"):
            ok_eng, _, eng_err = _get_engine_manager().try_reconfigure(
                model_path=bundle["model_path"],
                meta_path=bundle["meta_path"],
                model_sha=bundle["hashes"]["int8_onnx_sha256"],
                intra_threads=int(new_res["effective_threads"]),
            )
            if not ok_eng:
                st.error(f"Failed to apply thread settings; previous engine preserved: {eng_err}")
                return
        ok_save, save_err = save_runtime_preferences(new_prefs, prefs_path, logical_cpus=hw["logical_cpus"])
        if ok_save:
            st.success(f"Applied {PROFILE_LABELS[selected_profile]} ({new_res['effective_threads']} threads).")
            st.rerun()
        else:
            st.error(save_err or "Could not save runtime preferences.")

    if b2.button("Reset to Automatic", key="btn_reset_cpu_profile", type="secondary", width="stretch"):
        reset_prefs = {"schema_version": 1, "profile": DEFAULT_PROFILE, "custom_threads": None}
        ok_save, save_err = save_runtime_preferences(reset_prefs, prefs_path, logical_cpus=hw["logical_cpus"])
        if ok_save:
            st.success("Reset CPU runtime profile to Automatic.")
            st.rerun()
        else:
            st.error(save_err or "Could not reset runtime preferences.")


def _render_about_page(bundle: dict[str, Any] | None = None) -> None:
    st.markdown("#### About & Limitations")
    st.markdown(
        f"""
        **{PRODUCT_NAME} v{PRODUCT_VERSION}** (*Powered by QuantaConvViT · Based on Compact MEViT-B4 + SRM*) is a
        fully offline academic deepfake and AI-generated face analysis aid running on CPU-only ONNX
        Runtime without PyTorch, CUDA, or cloud APIs.

        *"Attention Alone Is Not Enough." — Convolution Sees. Attention Connects. Residuals Reveal.*

        ##### Explainability Honesty
        - The default offline Torch-free build shows a **Spatial Activation Heatmap** (ReLU-mean
          feature activations at `model.rgb.blocks[-1]`, with Flip-TTA unflipping before averaging).
        - **It is NOT class-specific gradient-based Grad-CAM.** Genuine Grad-CAM remains preserved
          in a separate research-only PyTorch module (`src/explain/gradcam_research.py`).
        - **Error Level Analysis (JPEG Q90)** visualizes recompression differences (simulated for
          PNG, WEBP, and video frames) and cannot independently prove manipulation.

        ##### Score & Review-Band Disclosure
        - **Manipulation Score** is an uncalibrated sigmoid model output — not a calibrated
          probability of forgery, and `1 − score` is not verified authenticity.
        - The **±5 percentage point near-threshold review band** is a presentation-only UX heuristic
          to surface borderline results clearly in amber; it has not been independently validated.
        - Binary classification (`FAKE` if `score >= threshold`, else `REAL`) is unchanged.

        ##### Known Limitations
        - Requires a visible human face (largest detected face expanded 1.3×).
        - Heavy JPEG/video compression reduces reliability.
        - False positives and false negatives are possible.
        - Missing EXIF metadata is inconclusive; C2PA/keyword hits are unverified byte-level indicators.
        - Does not analyze audio or lip synchronization.
        - Target laptop latency certification remains pending (`production_approved=False`).
        """
    )
    st.divider()
    _render_cpu_performance_section(bundle)
    st.divider()
    _render_software_updates_section()
    st.markdown(f'<div class="fx-disclaimer"><strong>Disclaimer:</strong> {html.escape(DISCLAIMER)}</div>', unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="ConvFormer-Nano — Offline AI Face Forensics",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)
    if _is_desktop_mode():
        st.markdown(DESKTOP_CHROME_CSS, unsafe_allow_html=True)
    init_local_storage(_data_root())

    bundle = _load_bundle_status()

    with st.sidebar:
        if bundle["ready"]:
            m_pill = '<span class="sb-pill sb-pill-green">Model Ready</span>'
            demo_pill = (
                '<span class="sb-pill sb-pill-amber">Academic Demonstration Mode</span>'
                if bundle["academic_demo_mode"]
                else '<span class="sb-pill sb-pill-green">Production Approved</span>'
            )
        elif bundle["status"] == "missing":
            m_pill = '<span class="sb-pill sb-pill-amber">Bundle Missing</span>'
            demo_pill = ""
        else:
            m_pill = '<span class="sb-pill sb-pill-red">Integrity Failed</span>'
            demo_pill = ""

        st.markdown(
            f"""
            <div class="sb-brand">
                <div class="sb-brand-title">{_brand_logo_html()}<span>ConvFormer-Nano</span></div>
                <div class="sb-brand-sub">v{html.escape(PRODUCT_VERSION)} &middot; Powered by QuantaConvViT</div>
                <div class="sb-pills">
                    {m_pill}
                    <span class="sb-pill sb-pill-teal">Offline CPU</span>
                    <span class="sb-pill">INT8</span>
                    {demo_pill}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        section = st.radio(
            "Navigation",
            options=["Analyze Media", "Scan History", "Model Information", "About"],
            label_visibility="collapsed",
        )

        default_tta = bool((bundle.get("calibrated_thresholds") or {}).get("tta_enabled", True))
        with st.expander("Advanced Settings", expanded=False):
            use_tta = st.toggle(
                "Horizontal-Flip TTA (Images)",
                value=default_tta,
                help="Averages sigmoid scores across original and horizontally flipped face crops for images.",
            )
            vid_mode_keys = [k for k, _ in VIDEO_DETECTION_MODES]
            vid_mode_labels = dict(VIDEO_DETECTION_MODES)
            video_mode = st.selectbox(
                "Video Detection Mode",
                options=vid_mode_keys,
                index=1,
                format_func=lambda k: vid_mode_labels[k],
                help="Fast uses single-pass (0.48), Balanced uses Flip-TTA (0.58), Conservative uses low-FPR Flip-TTA (0.79).",
            )
            if video_mode == "conservative":
                st.caption("Warning: Reducing false positives can increase missed manipulations (especially on heavily compressed video).")
            detector_backend = st.selectbox(
                "Face Detector Backend",
                options=["auto", "haar", "mediapipe"],
                index=0,
                help="Kaggle extraction used OpenCV Haar; select 'haar' for reproducible comparisons.",
            )
            review_band = st.slider(
                "Review Band (± pp, UX heuristic)",
                min_value=0.0,
                max_value=0.15,
                value=DEFAULT_REVIEW_BAND,
                step=0.01,
                format="%.2f",
                help="Presentation-only near-threshold amber band. Does not alter binary verdicts.",
            )

        img_thr, _ = _active_thresholds_from_bundle(bundle, use_tta)
        _, vid_thr, _ = _resolve_video_detection_config(bundle, video_mode)
        if bundle["ready"]:
            st.caption(
                f"Active thresholds — Image: **{img_thr * 100.0:.2f}%** · Video: **{vid_thr * 100.0:.2f}%**"
                if (img_thr is not None and vid_thr is not None)
                else "Thresholds unavailable."
            )

        st.divider()
        if st.button("Clear Current Analysis", width="stretch"):
            _reset_analysis_state()
            st.rerun()

    _render_topbar(bundle)

    if section == "Analyze Media":
        _render_analyze_page(
            bundle,
            use_tta=use_tta,
            detector_backend=detector_backend,
            review_band=review_band,
            video_mode=video_mode,
        )
    elif section == "Scan History":
        _render_history_page()
    elif section == "Model Information":
        _render_model_info_page(bundle)
    else:
        _render_about_page(bundle)


if __name__ == "__main__":
    main()
