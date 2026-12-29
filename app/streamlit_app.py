"""MEViT Lite Forensics — 100% Offline Windows CPU Streamlit Forensic Dashboard.

Zero PyTorch, zero Albumentations, zero CUDA, and zero external network calls.
Uses ONNX Runtime CPUExecutionProvider (intra=4, inter=1) via ``ONNXDeepfakeEngine``.
Default visualization is an honest Torch-free Spatial Activation Heatmap
(NOT class-specific gradient-based Grad-CAM).
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageOps
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.face_crop import FaceCropper
from src.data.media import MAX_IMAGE_PIXELS, MAX_UPLOAD_BYTES, sample_video_bytes
from src.db.db_helper import (
    find_by_sha256,
    initialize as init_local_storage,
    list_recent_outputs,
    save_maps,
    save_pdf,
)
from src.explain.gradcam_ela import generate_activation_cam_overlay, generate_ela_map, png
from src.explain.integrity import compute_sha256_bytes, inspect_metadata, metadata_description
from src.export.onnx_inference import (
    BUNDLE_REQUIRED_FILES,
    EXPECTED_DEPLOYMENT_ZIP_SHA256,
    ONNXDeepfakeEngine,
    load_and_verify_deployment_bundle,
    resolve_bundle_dir,
)
from src.report.pdf_generator import DISCLAIMER, generate_forensic_pdf

ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png", "webp", "mp4")
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")
MAX_VIDEO_SAMPLED_FRAMES = 8

DASHBOARD_CSS = """
<style>
.stApp { background-color: #f4f6f9; color: #0f1f38; }
header[data-testid="stHeader"] { background-color: #f4f6f9; }
section[data-testid="stSidebar"] { background-color: #ffffff; border-right: 1px solid #dbe2ea; }
.mevit-hero {
    background: linear-gradient(135deg, #0f1f38 0%, #16325b 100%);
    color: #ffffff; padding: 1.25rem 1.5rem; border-radius: 10px;
    border-bottom: 4px solid #0d9488; margin-bottom: 1rem;
}
.mevit-hero h1 { color: #ffffff; margin: 0; font-size: 1.65rem; font-weight: 700; letter-spacing: -0.01em; }
.mevit-hero p { color: #cbd5e1; margin: 0.2rem 0 0.7rem 0; font-size: 0.92rem; }
.mevit-badge-row { display: flex; flex-wrap: wrap; gap: 0.45rem; }
.mevit-badge {
    display: inline-flex; align-items: center; gap: 0.3rem;
    padding: 0.18rem 0.6rem; border-radius: 999px; font-size: 0.74rem; font-weight: 600;
    background: rgba(255,255,255,0.12); color: #f8fafc; border: 1px solid rgba(255,255,255,0.22);
}
.mevit-badge-teal { background: rgba(13,148,136,0.28); border-color: #2dd4bf; color: #ccfbf1; }
.mevit-badge-amber { background: rgba(217,119,6,0.28); border-color: #fbbf24; color: #fef3c7; }
.mevit-badge-red { background: rgba(220,38,38,0.28); border-color: #f87171; color: #fee2e2; }
.mevit-badge-green { background: rgba(22,163,74,0.28); border-color: #4ade80; color: #dcfce7; }
.mevit-verdict {
    padding: 1rem 1.25rem; border-radius: 8px; background: #ffffff;
    border: 1px solid #cbd5e1; border-left-width: 6px; margin: 0.75rem 0 1rem 0;
}
.mevit-verdict-real { border-left-color: #15803d; }
.mevit-verdict-fake { border-left-color: #b91c1c; }
.mevit-verdict-noface { border-left-color: #b45309; }
.mevit-card {
    background: #ffffff; border: 1px solid #dbe2ea; border-radius: 8px;
    padding: 0.9rem 1rem; margin-bottom: 0.85rem;
}
.mevit-disclaimer {
    background: #f8fafc; border: 1px solid #cbd5e1; border-left: 4px solid #1d4ed8;
    border-radius: 6px; padding: 0.75rem 1rem; font-size: 0.84rem; color: #334155;
    margin-top: 0.9rem;
}
</style>
"""

SHIELD_SVG = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#2dd4bf" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
    'style="vertical-align:text-bottom;margin-right:6px;">'
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
)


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


def _load_bundle_status() -> dict[str, Any]:
    bundle_dir = resolve_bundle_dir(ROOT)
    return load_and_verify_deployment_bundle(bundle_dir, project_root=ROOT)


@st.cache_resource(show_spinner=False)
def _get_engine(model_path: str, meta_path: str, model_sha: str) -> ONNXDeepfakeEngine:
    # model_sha participates in the cache key so replaced model files reload cleanly.
    _ = model_sha
    return ONNXDeepfakeEngine(model_path, meta_path=meta_path, intra_threads=4)


def _active_thresholds_from_bundle(bundle: dict[str, Any], use_tta: bool) -> tuple[float | None, float | None]:
    thrs = bundle.get("calibrated_thresholds") or {}
    mode_key = "flip_tta" if use_tta else "single_pass"
    block = thrs.get(mode_key) or {}
    return block.get("image"), block.get("video")


def _render_header(bundle: dict[str, Any]) -> None:
    if bundle["ready"] and bundle["academic_demo_mode"]:
        model_badge = '<span class="mevit-badge mevit-badge-amber">Academic Demonstration Mode</span>'
        ready_badge = '<span class="mevit-badge mevit-badge-green">Model Bundle Verified</span>'
    elif bundle["ready"]:
        model_badge = '<span class="mevit-badge mevit-badge-green">Production Approved</span>'
        ready_badge = '<span class="mevit-badge mevit-badge-green">Model Bundle Verified</span>'
    elif bundle["status"] == "missing":
        model_badge = '<span class="mevit-badge mevit-badge-amber">Bundle Missing</span>'
        ready_badge = '<span class="mevit-badge mevit-badge-amber">Inference Unavailable</span>'
    else:
        model_badge = '<span class="mevit-badge mevit-badge-red">Integrity Failed</span>'
        ready_badge = '<span class="mevit-badge mevit-badge-red">Inference Blocked</span>'

    st.markdown(
        f"""
        <div class="mevit-hero">
            <h1>{SHIELD_SVG}MEViT Lite Forensics</h1>
            <p>Offline Deepfake &amp; AI-Generated Face Detection</p>
            <div class="mevit-badge-row">
                <span class="mevit-badge mevit-badge-teal">100% Offline</span>
                <span class="mevit-badge">CPU ExecutionProvider (4 threads)</span>
                <span class="mevit-badge">Torch-Free Local Build</span>
                {ready_badge}
                {model_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_bundle_notice(bundle: dict[str, Any]) -> None:
    if bundle["status"] == "missing":
        missing_str = ", ".join(bundle["missing_files"])
        st.warning(
            f"**Deployment bundle not found** at `{bundle['bundle_dir']}`.\n\n"
            f"Missing file(s): `{missing_str}`.\n\n"
            f"**Setup instructions:** Extract `MEViT_Phase8_Deployment.zip` "
            f"(expected SHA-256: `{EXPECTED_DEPLOYMENT_ZIP_SHA256}`) into `checkpoints/onnx/` "
            f"(or set `MEVIT_MODEL_DIR`). Required files: `{', '.join(BUNDLE_REQUIRED_FILES)}`. "
            "No predictions or placeholder scores are issued without a verified bundle."
        )
    elif bundle["status"] == "invalid":
        err_lines = "\n".join(f"- {e}" for e in bundle["errors"])
        st.error(
            f"**Deployment bundle integrity check failed — inference is blocked.**\n\n{err_lines}\n\n"
            "Verify the bundle checksums and replace corrupted or unverified files."
        )
    elif bundle["academic_demo_mode"]:
        st.info(
            "**Academic Demonstration Mode:** Numerical validation receipts passed (`phase8b_v1`). "
            "`production_approved=False` because target Intel Core i5-1135G7 latency benchmarking is still pending."
        )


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
    progress_bar,
    status_box,
) -> dict[str, Any]:
    """Execute Stages 3 and 4 offline and return a structured result payload."""
    t_total_start = time.perf_counter()
    is_video = ext == "mp4"

    # Stage 3: Preprocessing (Face crop + video sampling)
    progress_bar.progress(45)
    status_box.info("Stage 3 / 5 — Decoding media and detecting largest visible face (1.3x expanded crop)...")

    sampled_records: list[dict[str, Any]] = []
    if is_video:
        vid_info = sample_video_bytes(raw_bytes, num_frames=MAX_VIDEO_SAMPLED_FRAMES)
        sampled_records = vid_info["frames"]
        frames_sampled = len(sampled_records)
    else:
        img_rgb = _decode_image_bytes(raw_bytes)
        sampled_records = [{"frame_index": 0, "timestamp_sec": None, "frame_rgb": img_rgb}]
        frames_sampled = 1

    valid_crops: list[dict[str, Any]] = []
    active_backend = detector_backend
    fallback_reason: str | None = None
    with FaceCropper(backend=detector_backend) as cropper:
        active_backend = str(cropper.backend or detector_backend)
        fallback_reason = cropper.fallback_reason
        for rec in sampled_records:
            det = cropper.crop_face(rec["frame_rgb"], scale=1.3, out_size=224)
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

    if not valid_crops:
        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        row_id = save_maps(filename, sha256_hex, "NO_FACE", None, None, None, root=ROOT)
        progress_bar.progress(100)
        status_box.warning("Stage 5 / 5 — Complete: No human face detected.")
        return {
            "status": "no_face",
            "verdict": "NO_FACE",
            "fake_probability": None,
            "threshold_used": None,
            "model_version": (bundle.get("metadata") or {}).get("model_version", "N/A"),
            "tta_enabled": bool(use_tta),
            "media_type": "MP4 Video" if is_video else f"{ext.upper()} Image",
            "is_video": is_video,
            "frames_sampled": frames_sampled,
            "frames_analyzed": 0,
            "inference_latency_ms": 0.0,
            "total_latency_ms": total_ms,
            "detector_backend": active_backend,
            "detector_fallback_reason": fallback_reason,
            "row_id": row_id,
            "images": None,
            "frame_results": [],
            "evidence_frame": None,
            "sha256": sha256_hex,
            "metadata": metadata,
            "filename": filename,
        }

    # Stage 4: CPU ONNX Runtime inference
    progress_bar.progress(72)
    status_box.info("Stage 4 / 5 — Running CPU-only ONNX Runtime inference and generating visualizations...")

    engine = _get_engine(
        bundle["model_path"],
        bundle["meta_path"],
        bundle["hashes"]["int8_onnx_sha256"],
    )

    if is_video:
        pred = engine.predict_video_crops(
            [c["crop_rgb"] for c in valid_crops],
            use_tta=use_tta,
            evidence_frame="highest_prob",
        )
        rep_idx = int(pred["representative_index"])
        ev = valid_crops[rep_idx]
        ev_crop = ev["crop_rgb"]
        ev_fmaps = pred["feature_maps"]
        frame_rows = [
            {
                "frame_index": valid_crops[i]["frame_index"],
                "timestamp_sec": valid_crops[i]["timestamp_sec"],
                "fake_probability": float(prob),
                "is_evidence_frame": (i == rep_idx),
            }
            for i, prob in enumerate(pred["frame_probabilities"])
        ]
        evidence_info = {
            "frame_index": ev["frame_index"],
            "timestamp_sec": ev["timestamp_sec"],
            "fake_probability": float(pred["evidence_fake_probability"]),
            "selection_mode": "highest_prob",
        }
    else:
        pred = engine.predict_crop(valid_crops[0]["crop_rgb"], use_tta=use_tta)
        ev_crop = valid_crops[0]["crop_rgb"]
        ev_fmaps = pred["feature_maps"]
        frame_rows = []
        evidence_info = {
            "frame_index": 0,
            "timestamp_sec": None,
            "fake_probability": float(pred["fake_probability"]),
            "selection_mode": "single_image",
        }

    # Torch-free visualizations: Spatial Activation Heatmap (NOT Grad-CAM) + OpenCV ELA Q90
    activation_rgb = generate_activation_cam_overlay(ev_crop, ev_fmaps, alpha=0.45)
    ela_rgb = generate_ela_map(ev_crop, jpeg_quality=90, out_size=224)
    crop_png = png(ev_crop)
    act_png = png(activation_rgb)
    ela_png = png(ela_rgb)

    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    # Save visual maps before inserting into SQLite (single table saved_outputs, pdf_path=NULL)
    row_id = save_maps(
        filename,
        sha256_hex,
        pred["verdict"],
        float(pred["fake_probability"]),
        act_png,
        ela_png,
        root=ROOT,
        filename_suffix="_activation",
    )

    progress_bar.progress(100)
    status_box.success("Stage 5 / 5 — Analysis complete and recorded to local SQLite history.")

    return {
        "status": "ok",
        "verdict": pred["verdict"],
        "fake_probability": float(pred["fake_probability"]),
        "threshold_used": float(pred["threshold_used"]),
        "model_version": pred["model_version"],
        "tta_enabled": bool(pred["tta_enabled"]),
        "media_type": "MP4 Video" if is_video else f"{ext.upper()} Image",
        "is_video": is_video,
        "frames_sampled": frames_sampled,
        "frames_analyzed": len(valid_crops),
        "inference_latency_ms": float(pred["latency_ms"]),
        "total_latency_ms": float(total_ms),
        "detector_backend": active_backend,
        "detector_fallback_reason": fallback_reason,
        "row_id": row_id,
        "images": (crop_png, act_png, ela_png),
        "frame_results": frame_rows,
        "evidence_frame": evidence_info,
        "sha256": sha256_hex,
        "metadata": metadata,
        "filename": filename,
    }


def _render_metadata_panel(sha256_hex: str, metadata: dict[str, Any], prior_scans: list[dict[str, Any]]) -> None:
    st.markdown("##### Stage 2 — File Integrity & Metadata Signals")
    st.code(sha256_hex, language=None)
    if prior_scans:
        latest = prior_scans[0]
        st.caption(
            f"Previous scan found in local database: Scan ID #{latest['id']} "
            f"({latest['verdict']}, {latest['created_at']}). Running a new analysis creates a new scan record."
        )
    c1, c2, c3, c4 = st.columns(4)
    exif = metadata.get("exif") or {}
    c1.metric("EXIF Status", metadata.get("status", "metadata_unavailable"))
    c2.metric("Camera", f"{exif.get('Make', 'N/A')} {exif.get('Model', '')}".strip() or "N/A")
    c3.metric("Software", exif.get("Software", "N/A"))
    c4.metric("C2PA Marker", "Present (unverified)" if metadata.get("c2pa_marker_present") else "Not found")
    if exif.get("DateTimeOriginal"):
        st.caption(f"Original Timestamp: `{exif['DateTimeOriginal']}`")
    keywords = metadata.get("xmp_hits") or metadata.get("keywords") or []
    st.caption(
        f"{metadata_description(metadata)} "
        f"XMP / Keyword hits: `{', '.join(keywords) if keywords else 'None'}`. "
        "Missing metadata does not imply manipulation, and markers are unverified indicators that never override the model verdict."
    )


def _render_results(scan: dict[str, Any], bundle: dict[str, Any]) -> None:
    verdict = scan["verdict"]
    css_cls = (
        "mevit-verdict-fake"
        if verdict == "FAKE"
        else ("mevit-verdict-real" if verdict == "REAL" else "mevit-verdict-noface")
    )
    v_label = "NO FACE" if verdict == "NO_FACE" else verdict
    color = "#b91c1c" if verdict == "FAKE" else ("#15803d" if verdict == "REAL" else "#b45309")

    if verdict == "NO_FACE":
        st.markdown(
            f"""
            <div class="mevit-verdict {css_cls}">
                <div style="font-size:1.85rem;font-weight:800;color:{color};">{v_label}</div>
                <div style="font-size:0.95rem;color:#334155;margin-top:0.25rem;">
                    No human face detected. Analysis requires a visible human face.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            f"Scan ID #{scan['row_id']} saved with `NO_FACE` verdict and `NULL` probability. "
            f"Detector backend: `{scan['detector_backend']}`. Total time: `{scan['total_latency_ms']:.1f} ms`."
        )
    else:
        prob_pct = scan["fake_probability"] * 100.0
        st.markdown(
            f"""
            <div class="mevit-verdict {css_cls}">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.75rem;">
                    <div>
                        <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em;color:#64748b;font-weight:700;">Classification Verdict</div>
                        <div style="font-size:2rem;font-weight:800;color:{color};line-height:1.1;">{v_label}</div>
                    </div>
                    <div>
                        <div style="font-size:0.75rem;color:#64748b;font-weight:600;">Fake Probability</div>
                        <div style="font-size:1.6rem;font-weight:700;color:#0f1f38;">{prob_pct:.2f}%</div>
                    </div>
                    <div>
                        <div style="font-size:0.75rem;color:#64748b;font-weight:600;">Decision Threshold</div>
                        <div style="font-size:1.3rem;font-weight:700;color:#0f1f38;">{scan['threshold_used']:.2f}</div>
                    </div>
                    <div>
                        <div style="font-size:0.75rem;color:#64748b;font-weight:600;">Inference / Total Latency</div>
                        <div style="font-size:1.05rem;font-weight:700;color:#0f1f38;">{scan['inference_latency_ms']:.1f} ms / {scan['total_latency_ms']:.1f} ms</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Scan ID", f"#{scan['row_id']}")
        m2.metric("Flip-TTA", "Enabled" if scan["tta_enabled"] else "Disabled")
        m3.metric("Frames Analyzed", f"{scan['frames_analyzed']} / {scan['frames_sampled']}")
        m4.metric("Detector Backend", scan["detector_backend"])

        if scan["detector_fallback_reason"]:
            st.caption(f"Note: MediaPipe unavailable ({scan['detector_fallback_reason']}); initialized OpenCV Haar fallback.")

        st.markdown("##### Visual Evidence Panels")
        c1, c2, c3 = st.columns(3)
        c1.image(scan["images"][0], caption="1.3x Expanded Face Crop", use_container_width=True)
        c1.caption("Largest detected face expanded by 1.3x, clamped to image boundaries, resized to 224x224 RGB.")
        c2.image(scan["images"][1], caption="Spatial Activation Heatmap", use_container_width=True)
        c2.caption(
            "Highlights regions with strong neural activations. This visualization is not class-specific Grad-CAM "
            "and does not prove pixel-level manipulation."
        )
        c3.image(scan["images"][2], caption="OpenCV Error Level Analysis (Q90)", use_container_width=True)
        ela_note = (
            "Uses simulated JPEG Q90 recompression differences (cannot independently prove manipulation)."
            if (scan["is_video"] or scan["media_type"].startswith(("PNG", "WEBP")))
            else "Visualizes JPEG Q90 recompression differences (cannot independently prove manipulation)."
        )
        c3.caption(ela_note)

        if scan["is_video"] and scan["frame_results"]:
            st.markdown("##### Video Per-Frame Probabilities")
            ev = scan["evidence_frame"]
            ts_text = f"{ev['timestamp_sec']:.2f} s" if ev["timestamp_sec"] is not None else "unknown timestamp"
            st.caption(
                f"Aggregate video fake probability: **{scan['fake_probability'] * 100.0:.2f}%** "
                f"(mean across {scan['frames_analyzed']} valid face frames; threshold **{scan['threshold_used']:.2f}**). "
                f"Displayed visual evidence is the **highest-scoring frame** (#{ev['frame_index']}, {ts_text}, "
                f"frame probability **{ev['fake_probability'] * 100.0:.2f}%**)."
            )
            chart_data = {
                f"F{r['frame_index']}": r["fake_probability"] for r in scan["frame_results"]
            }
            st.bar_chart(chart_data)
            table_rows = [
                {
                    "Frame Index": r["frame_index"],
                    "Timestamp (s)": f"{r['timestamp_sec']:.2f}" if r["timestamp_sec"] is not None else "N/A",
                    "Fake Prob (%)": f"{r['fake_probability'] * 100.0:.2f}%",
                    "Evidence Panel": "Yes (highest)" if r["is_evidence_frame"] else "",
                }
                for r in scan["frame_results"]
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)

    # Academic disclaimer
    st.markdown(f'<div class="mevit-disclaimer"><strong>Academic Disclaimer:</strong> {DISCLAIMER}</div>', unsafe_allow_html=True)

    # Two-step PDF export (generate in memory -> save to outputs/pdf -> update_pdf_path -> download)
    detail_text = (
        f"Frames analyzed: {scan['frames_analyzed']}/{scan['frames_sampled']} | "
        f"Detector: {scan['detector_backend']} | Model: {scan['model_version']}"
    )
    if scan["is_video"] and scan["evidence_frame"]:
        ev = scan["evidence_frame"]
        ts_lbl = f"{ev['timestamp_sec']:.2f}s" if ev["timestamp_sec"] is not None else "unknown"
        detail_text += f" | Evidence frame #{ev['frame_index']} ({ts_lbl}, {ev['fake_probability'] * 100.0:.2f}%)"

    if "pdf_bytes" not in scan:
        scan["pdf_bytes"] = generate_forensic_pdf(
            filename=scan["filename"],
            sha256=scan["sha256"],
            metadata=scan["metadata"],
            verdict=scan["verdict"],
            fake_probability=scan["fake_probability"],
            threshold_used=scan["threshold_used"],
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

    safe_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in Path(scan["filename"]).stem)[:40] or "scan"
    dl_name = f"mevit_report_{scan['row_id']}_{safe_stem}.pdf"

    def _persist_pdf(row_id: int, pdf_bytes: bytes) -> None:
        try:
            saved_rel = save_pdf(row_id, pdf_bytes, root=ROOT)
            st.session_state["last_pdf_saved"] = str(saved_rel)
        except Exception as exc:
            st.session_state["pdf_export_error"] = str(exc)

    st.download_button(
        label="Generate & Download Forensic PDF Report",
        data=scan["pdf_bytes"],
        file_name=dl_name,
        mime="application/pdf",
        on_click=_persist_pdf,
        args=(scan["row_id"], scan["pdf_bytes"]),
        key=f"pdf_dl_{scan['row_id']}",
    )
    if st.session_state.get("last_pdf_saved"):
        st.caption(f"PDF archived locally at `{st.session_state['last_pdf_saved']}`.")
    if st.session_state.get("pdf_export_error"):
        st.error(f"Local PDF storage failed: {st.session_state.pop('pdf_export_error')}")


def _render_analyze_page(bundle: dict[str, Any], use_tta: bool, detector_backend: str) -> None:
    _render_bundle_notice(bundle)

    st.markdown("##### Stage 1 — Input Media")
    uploaded = st.file_uploader(
        "Upload a face image or short MP4 video (max 25 MiB)",
        type=list(ALLOWED_EXTENSIONS),
        help="Supported formats: JPG, JPEG, PNG, WEBP, MP4 (up to 25 MiB). All processing runs locally offline.",
    )
    if uploaded is None:
        st.info("Upload an image or short MP4 video to begin local offline forensic inspection.")
        return

    raw_bytes = uploaded.getvalue()
    ok, ext_or_err = _validate_upload_bytes(raw_bytes, uploaded.name)
    if not ok:
        st.error(ext_or_err)
        return
    ext = ext_or_err
    is_video = ext == "mp4"

    # Compute SHA-256 and metadata on untouched bytes BEFORE decoding.
    sha256_hex = compute_sha256_bytes(raw_bytes)
    metadata = inspect_metadata(raw_bytes, filename=uploaded.name)
    prior_scans = find_by_sha256(sha256_hex, db_path=ROOT / "data/local_outputs.db")

    p_col, i_col = st.columns([1.2, 1.8])
    with p_col:
        if is_video:
            st.video(raw_bytes)
        else:
            try:
                preview_rgb = _decode_image_bytes(raw_bytes)
                st.image(preview_rgb, caption=uploaded.name, use_container_width=True)
            except Exception as exc:
                st.error(f"Could not decode image: {exc}")
                return
    with i_col:
        st.markdown(
            f"""
            <div class="mevit-card">
                <div><strong>Filename:</strong> {uploaded.name}</div>
                <div><strong>Media Type:</strong> {'MP4 Video' if is_video else f'{ext.upper()} Image'}</div>
                <div><strong>File Size:</strong> {_format_bytes(len(raw_bytes))}</div>
                <div><strong>Detector Setting:</strong> {detector_backend}</div>
                <div><strong>Flip-TTA:</strong> {'Enabled' if use_tta else 'Disabled'}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        analyze_disabled = not bundle["ready"]
        clicked = st.button(
            "Analyze Media",
            type="primary",
            disabled=analyze_disabled,
            help="Runs offline face detection, CPU ONNX inference, activation heatmap, ELA, and logs to SQLite.",
        )
        if analyze_disabled:
            st.caption("Place a verified deployment bundle in `checkpoints/onnx/` to enable inference.")

    _render_metadata_panel(sha256_hex, metadata, prior_scans)

    # Trigger inference ONLY when the user explicitly clicks Analyze Media.
    if clicked:
        progress = st.progress(10)
        status = st.empty()
        status.info("Stage 1–2 / 5 — Input validated and SHA-256 / metadata captured...")
        try:
            st.session_state.pop("last_pdf_saved", None)
            scan = _run_analysis(
                raw_bytes=raw_bytes,
                filename=uploaded.name,
                ext=ext,
                sha256_hex=sha256_hex,
                metadata=metadata,
                bundle=bundle,
                use_tta=use_tta,
                detector_backend=detector_backend,
                progress_bar=progress,
                status_box=status,
            )
            st.session_state["current_scan"] = scan
            st.session_state["current_scan_key"] = (
                uploaded.name,
                sha256_hex,
                use_tta,
                detector_backend,
                bundle["hashes"].get("int8_onnx_sha256"),
                scan["row_id"],
            )
        except Exception as exc:
            progress.empty()
            status.empty()
            st.error(f"Analysis failed — no verdict issued: {exc}")
            return

    current = st.session_state.get("current_scan")
    if current and current.get("sha256") == sha256_hex:
        st.divider()
        st.markdown("##### Stage 5 — Results & Reporting")
        _render_results(current, bundle)


def _render_history_page() -> None:
    st.subheader("Scan History (Local SQLite)")
    st.caption(
        "Stored strictly in single table `saved_outputs` inside `data/local_outputs.db`. "
        "No raw media BLOBs are stored. Note: the legacy `gradcam_path` column stores the Torch-free "
        "Spatial Activation Heatmap (`*_activation.png`) in this build."
    )
    rows = list_recent_outputs(limit=50, db_path=ROOT / "data/local_outputs.db")
    if not rows:
        st.info("No scans recorded yet. Analyze an image or video in the Analyze Media section.")
        return

    display = [
        {
            "ID": r["id"],
            "Timestamp": r["created_at"],
            "Filename": r["filename"],
            "Verdict": r["verdict"],
            "Fake Prob": f"{r['fake_probability'] * 100.0:.2f}%" if r["fake_probability"] is not None else "NULL",
            "SHA-256 (prefix)": r["sha256"][:16] + "...",
            "PDF Saved": "Yes" if r["pdf_path"] else "No",
        }
        for r in rows
    ]
    st.dataframe(display, use_container_width=True, hide_index=True)

    selected_id = st.selectbox("Inspect saved scan record", options=[r["id"] for r in rows])
    selected = next((r for r in rows if r["id"] == selected_id), None)
    if selected:
        st.code(selected["sha256"], language=None)
        c1, c2 = st.columns(2)
        g_path = (ROOT / selected["gradcam_path"]) if selected["gradcam_path"] else None
        e_path = (ROOT / selected["ela_path"]) if selected["ela_path"] else None
        if g_path and g_path.is_file():
            c1.image(str(g_path), caption="Spatial Activation Heatmap (stored in gradcam_path)", use_container_width=True)
        else:
            c1.caption("No activation map stored for this record.")
        if e_path and e_path.is_file():
            c2.image(str(e_path), caption="OpenCV Error Level Analysis (Q90)", use_container_width=True)
        else:
            c2.caption("No ELA map stored for this record.")
        if selected["pdf_path"]:
            p_path = ROOT / selected["pdf_path"]
            if p_path.is_file():
                st.download_button(
                    f"Download Existing PDF (Scan #{selected['id']})",
                    data=p_path.read_bytes(),
                    file_name=p_path.name,
                    mime="application/pdf",
                    key=f"hist_pdf_{selected['id']}",
                )


def _render_model_info_page(bundle: dict[str, Any]) -> None:
    st.subheader("Model Information & Validation Receipts")
    if not bundle["ready"]:
        _render_bundle_notice(bundle)
        return

    meta = bundle["metadata"] or {}
    arch = meta.get("architecture") or {}
    quant = meta.get("quantization") or {}
    receipt = bundle["validated_receipt"] or {}
    thrs = bundle["calibrated_thresholds"] or {}
    status = meta.get("status") or {}

    c1, c2, c3 = st.columns(3)
    c1.metric("Backbone", arch.get("backbone", "efficientnet_b4"))
    c2.metric("Parameters", f"{arch.get('total_parameters', 'N/A'):,}" if isinstance(arch.get("total_parameters"), int) else "N/A")
    c3.metric("Quantization", quant.get("mode", "dynamic_linear"))

    st.markdown("##### Architecture & Runtime Contract")
    st.json(
        {
            "architecture": arch,
            "io_contract": meta.get("io_contract"),
            "execution_provider": (bundle.get("io_info") or {}).get("providers", ["CPUExecutionProvider"]),
            "intra_op_num_threads": 4,
            "inter_op_num_threads": 1,
            "quantization_method": quant.get("method"),
            "int8_size_mib": round(float(quant.get("int8_mib", 0.0)), 2) if quant.get("int8_mib") is not None else None,
        }
    )

    st.markdown("##### Active Calibrated Thresholds (Phase 7)")
    st.json(thrs)

    st.markdown("##### Validation Metrics (Historical Bundle Receipt — Distinct from Live Runtime & Held-Out Test)")
    st.json(
        {
            "validation_sample_count": receipt.get("n"),
            "fp32_parity_policy_version": receipt.get("fp32_parity_policy_version"),
            "fp32_phase8b_parity_passed": receipt.get("fp32_phase8b_parity_passed"),
            "fp32_full_fidelity_completed": receipt.get("fp32_full_fidelity_completed"),
            "fp32_full_fidelity_passed": receipt.get("fp32_full_fidelity_passed"),
            "single_pass_fp32_auc": receipt.get("fp32_auc"),
            "single_pass_int8_auc": receipt.get("int8_auc"),
            "single_pass_auc_delta_pct": receipt.get("auc_delta_pct"),
            "flip_tta_fp32_auc": receipt.get("flip_fp32_auc"),
            "flip_tta_int8_auc": receipt.get("flip_int8_auc"),
            "flip_tta_auc_delta_pct": receipt.get("flip_auc_delta_pct"),
            "numerical_validation_approved": receipt.get("numerical_validation_approved"),
            "target_laptop_latency_approved": receipt.get("target_laptop_latency_approved"),
            "production_approved": status.get("production_approved", False),
            "hardware_benchmark_status": status.get("hardware_benchmark_status"),
        }
    )

    st.markdown("##### Artifact SHA-256 Fingerprints")
    st.json(bundle.get("hashes"))


def _render_about_page() -> None:
    st.subheader("About & Academic Limitations")
    st.markdown(
        """
        **MEViT Lite Forensics** is an offline academic deepfake and AI-generated face detection aid
        running on CPU-only ONNX Runtime without PyTorch, CUDA, or external cloud APIs.

        #### Explainability Disclosure (Important)
        - The default offline Torch-free build generates a **Spatial Activation Heatmap** (ReLU-mean
          feature activations at `model.rgb.blocks[-1]`, with Flip-TTA unflipping before averaging).
        - **This visualization is NOT class-specific gradient-based Grad-CAM.**
        - The bundled `gradcam_tail.pt.gz` is a TorchScript artifact preserved for research/export
          environments where PyTorch is installed. Genuine Grad-CAM cannot run inside the default
          Torch-free runtime without a separately exported gradient-capable ONNX graph (an open
          future deployment enhancement).
        - **OpenCV Error Level Analysis (ELA Q90)** visualizes JPEG recompression differences.
          For PNG, WEBP, and video frames it uses simulated JPEG recompression. ELA cannot
          independently prove manipulation.

        #### Known Limitations
        - The classifier **requires a visible human face** (largest detected face expanded 1.3x).
        - Heavy JPEG or video compression reduces detection reliability (e.g., FF++ c40 vs c23).
        - Automated scores are probabilistic and can produce **false positives** on genuine faces
          and **false negatives** on sophisticated manipulations.
        - Missing EXIF metadata is **inconclusive** and does not indicate manipulation.
        - Keyword and C2PA marker detection are **unverified byte-level indicators** only (no
          cryptographic provenance validation is performed offline).
        - The system does **not** analyze audio tracks, lip synchronization, or cross-frame identity tracking.
        - Target laptop latency (`< 1000 ms` on Intel Core i5-1135G7) remains pending hardware certification.
        """
    )
    st.markdown(f'<div class="mevit-disclaimer"><strong>Disclaimer:</strong> {DISCLAIMER}</div>', unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="MEViT Lite Forensics",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)
    init_local_storage(ROOT)

    bundle = _load_bundle_status()
    _render_header(bundle)

    # Sidebar controls and live model summary
    with st.sidebar:
        st.markdown("### Navigation")
        section = st.radio(
            "Section",
            options=["Analyze Media", "Scan History", "Model Information", "About & Limitations"],
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("### Inference Controls")
        default_tta = bool((bundle.get("calibrated_thresholds") or {}).get("tta_enabled", True))
        use_tta = st.toggle(
            "Horizontal-Flip TTA",
            value=default_tta,
            help="Averages sigmoid probabilities across original and horizontally flipped face crops.",
        )
        detector_backend = st.selectbox(
            "Face Detector Backend",
            options=["auto", "haar", "mediapipe"],
            index=0,
            help="Kaggle feature extraction used OpenCV Haar. Select 'haar' for reproducible comparisons.",
        )

        img_thr, vid_thr = _active_thresholds_from_bundle(bundle, use_tta)
        st.divider()
        st.markdown("### Active Model")
        if bundle["ready"]:
            meta = bundle["metadata"] or {}
            arch = meta.get("architecture") or {}
            quant = meta.get("quantization") or {}
            st.caption(f"**Version:** `{meta.get('model_version', 'unknown')}`")
            st.caption(f"**Architecture:** `{arch.get('backbone', 'efficientnet_b4')}` + SRM + ViT")
            st.caption(f"**Quantization:** `{quant.get('mode', 'dynamic_linear')}`")
            st.caption(f"**Image Threshold:** `{f'{img_thr:.2f}' if img_thr is not None else 'N/A'}`")
            st.caption(f"**Video Threshold:** `{f'{vid_thr:.2f}' if vid_thr is not None else 'N/A'}`")
        else:
            st.caption("No verified bundle loaded.")
            st.caption(f"Expected path: `checkpoints/onnx/`")

        if st.button("Clear Current Analysis", use_container_width=True):
            st.session_state.pop("current_scan", None)
            st.session_state.pop("current_scan_key", None)
            st.session_state.pop("last_pdf_saved", None)
            st.rerun()

        st.divider()
        st.markdown("### Recent Scans")
        recent = list_recent_outputs(limit=5, db_path=ROOT / "data/local_outputs.db")
        if recent:
            for r in recent:
                p_txt = f"{r['fake_probability'] * 100.0:.1f}%" if r["fake_probability"] is not None else "NULL"
                st.caption(f"#{r['id']} **{r['verdict']}** ({p_txt}) — {r['filename'][:22]}")
        else:
            st.caption("No scans yet.")

    if section == "Analyze Media":
        _render_analyze_page(bundle, use_tta=use_tta, detector_backend=detector_backend)
    elif section == "Scan History":
        _render_history_page()
    elif section == "Model Information":
        _render_model_info_page(bundle)
    else:
        _render_about_page()


if __name__ == "__main__":
    main()
