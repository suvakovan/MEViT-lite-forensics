"""Single-page A4 ReportLab forensic PDF generator (100% offline, Torch-free)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from io import BytesIO
from typing import Any, Sequence

import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen.canvas import Canvas

from src.explain.gradcam_ela import png as encode_png
from src.explain.integrity import metadata_description

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
DISCLAIMER = (
    "Automated predictions are probabilistic and may produce false positives or false negatives. "
    "Results should be reviewed alongside source provenance and independent forensic evidence."
)
EXPLANATION_NOTE = (
    "Spatial Activation Heatmap highlights regions with strong neural activations and is NOT "
    "class-specific Grad-CAM. ELA visualizes JPEG recompression differences and cannot independently "
    "prove manipulation."
)

NAVY = colors.HexColor("#0F1F38")
TEAL = colors.HexColor("#0D9488")
SLATE = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
REAL_GREEN = colors.HexColor("#15803D")
FAKE_RED = colors.HexColor("#B91C1C")
NO_FACE_AMBER = colors.HexColor("#B45309")


def _clean_text(value: Any, max_len: int = 240) -> str:
    if value is None:
        return "N/A"
    text = "".join(ch if (ch.isprintable() and ord(ch) < 65536) else " " for ch in str(value))
    text = " ".join(text.split())
    if not text:
        return "N/A"
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def _as_image_reader(item: bytes | np.ndarray) -> ImageReader:
    if isinstance(item, (bytes, bytearray)):
        return ImageReader(BytesIO(bytes(item)))
    arr = np.asarray(item)
    if arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8:
        return ImageReader(BytesIO(encode_png(arr)))
    raise ValueError(f"Unsupported image input for PDF panel: {type(item).__name__}")


def _draw_wrapped(
    page: Canvas,
    text: str,
    x: float,
    y: float,
    font: str,
    size: float,
    max_width: float,
    leading: float,
    max_lines: int = 3,
    color=NAVY,
) -> float:
    page.setFont(font, size)
    page.setFillColor(color)
    lines = simpleSplit(text, font, size, max_width)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        if len(lines[-1]) > 3:
            lines[-1] = lines[-1][:-3] + "..."
    for i, line in enumerate(lines):
        page.drawString(x, y - i * leading, line)
    return y - len(lines) * leading


def generate_forensic_pdf(
    *,
    filename: str,
    sha256: str,
    metadata: dict[str, Any],
    verdict: str,
    fake_probability: float | None = None,
    threshold_used: float | None = None,
    model_version: str = "N/A",
    record_id: int | str | None = None,
    media_type: str = "Image",
    tta_enabled: bool | None = None,
    frames_analyzed: int | None = None,
    frames_sampled: int | None = None,
    inference_latency_ms: float | None = None,
    total_latency_ms: float | None = None,
    detector_backend: str = "N/A",
    images: Sequence[bytes | np.ndarray] | None = None,
    detail: str = "",
    academic_demo: bool = True,
    timestamp_ist: str | None = None,
) -> bytes:
    """Render a polished, single-page A4 forensic verification PDF entirely in memory."""
    buf = BytesIO()
    page_w, page_h = A4
    margin = 34.0
    content_w = page_w - 2 * margin
    page = Canvas(buf, pagesize=A4)
    page.setTitle("Optimized MEViT — Offline Deepfake Verification Report")

    ts_str = timestamp_ist or datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    verdict_norm = str(verdict).upper()
    if verdict_norm == "FAKE":
        v_color = FAKE_RED
    elif verdict_norm == "REAL":
        v_color = REAL_GREEN
    else:
        v_color = NO_FACE_AMBER

    # Header bar
    page.setFillColor(NAVY)
    page.rect(0, page_h - 68, page_w, 68, stroke=0, fill=1)
    page.setFillColor(TEAL)
    page.rect(0, page_h - 72, page_w, 4, stroke=0, fill=1)
    page.setFillColor(colors.white)
    page.setFont("Helvetica-Bold", 15)
    page.drawString(margin, page_h - 32, "Optimized MEViT — Offline Deepfake Verification Report")
    page.setFont("Helvetica", 8.5)
    page.drawString(margin, page_h - 50, f"Generated: {_clean_text(ts_str, 60)}   |   Execution: 100% Offline CPU (ONNX Runtime)")
    if academic_demo:
        page.setFont("Helvetica-Bold", 7.5)
        page.drawRightString(page_w - margin, page_h - 50, "ACADEMIC DEMONSTRATION MODE")

    y = page_h - 90

    # Verdict banner box
    box_h = 56
    page.setFillColor(LIGHT_BG)
    page.setStrokeColor(v_color)
    page.setLineWidth(1.5)
    page.roundRect(margin, y - box_h, content_w, box_h, 5, stroke=1, fill=1)
    page.setFillColor(v_color)
    page.rect(margin, y - box_h, 7, box_h, stroke=0, fill=1)

    page.setFont("Helvetica-Bold", 20)
    page.drawString(margin + 18, y - 28, verdict_norm.replace("_", " "))
    if verdict_norm == "NO_FACE" or fake_probability is None:
        page.setFont("Helvetica", 9.5)
        page.setFillColor(SLATE)
        page.drawString(margin + 18, y - 45, "No human face detected. Model probability and visual evidence are unavailable.")
    else:
        page.setFont("Helvetica-Bold", 12)
        page.setFillColor(NAVY)
        prob_str = f"Fake Probability: {fake_probability * 100.0:.2f}%"
        page.drawString(margin + 150, y - 26, prob_str)
        page.setFont("Helvetica", 8.5)
        page.setFillColor(SLATE)
        thr_str = f"{threshold_used:.2f}" if threshold_used is not None else "N/A"
        tta_str = "Enabled" if tta_enabled is True else ("Disabled" if tta_enabled is False else "N/A")
        page.drawString(margin + 150, y - 43, f"Calibrated Threshold: {thr_str}   |   Flip-TTA: {tta_str}")

    page.setFont("Helvetica-Bold", 8.5)
    page.setFillColor(SLATE)
    page.drawRightString(page_w - margin - 12, y - 24, f"Scan ID: {_clean_text(record_id, 20)}")
    page.setFont("Helvetica", 8)
    page.drawRightString(page_w - margin - 12, y - 42, f"Detector: {_clean_text(detector_backend, 24)}")

    y -= box_h + 14

    # Case & Runtime Details grid
    page.setFont("Helvetica-Bold", 10)
    page.setFillColor(NAVY)
    page.drawString(margin, y, "Scan Summary & Runtime Telemetry")
    y -= 6
    page.setStrokeColor(BORDER)
    page.setLineWidth(0.7)
    page.line(margin, y, page_w - margin, y)
    y -= 13

    y = _draw_wrapped(
        page,
        f"File: {_clean_text(filename, 180)}",
        margin,
        y,
        "Helvetica-Bold",
        8.5,
        content_w,
        11,
        max_lines=2,
        color=NAVY,
    )
    y -= 2

    inf_str = f"{inference_latency_ms:.1f} ms" if inference_latency_ms is not None else "N/A"
    tot_str = f"{total_latency_ms:.1f} ms" if total_latency_ms is not None else "N/A"
    if frames_analyzed is not None and frames_sampled is not None:
        fr_str = f"{frames_analyzed} / {frames_sampled} sampled"
    elif frames_analyzed is not None:
        fr_str = str(frames_analyzed)
    else:
        fr_str = "N/A"

    if verdict_norm == "NO_FACE":
        inf_str = "Not executed"
        model_ver_display = _clean_text(model_version, 60)
    else:
        model_ver_display = _clean_text(model_version, 60)

    meta_pairs = [
        ("Media Type", _clean_text(media_type, 30)),
        ("Model Version", model_ver_display),
        ("Frames Analyzed", fr_str),
        ("CPU Inference Latency", inf_str),
        ("Total Analysis Latency", tot_str),
        ("Binary Mapping", "0 = REAL  |  1 = FAKE"),
    ]
    col_w = content_w / 2.0
    for idx, (label, val) in enumerate(meta_pairs):
        cx = margin + (idx % 2) * col_w
        cy = y - (idx // 2) * 14
        page.setFont("Helvetica-Bold", 8)
        page.setFillColor(SLATE)
        page.drawString(cx, cy, f"{label}:")
        page.setFont("Helvetica", 8)
        page.setFillColor(NAVY)
        page.drawString(cx + 100, cy, _clean_text(val, 42))
    y -= 3 * 14 + 4

    if detail:
        y = _draw_wrapped(page, _clean_text(detail, 260), margin, y, "Helvetica", 8, content_w, 10, max_lines=2, color=SLATE)
        y -= 4

    # SHA-256 fingerprint
    page.setFont("Helvetica-Bold", 8)
    page.setFillColor(SLATE)
    page.drawString(margin, y, "SHA-256 Fingerprint (original untouched bytes):")
    y -= 12
    page.setFillColor(LIGHT_BG)
    page.rect(margin, y - 5, content_w, 16, stroke=0, fill=1)
    page.setFont("Courier", 8.5)
    page.setFillColor(NAVY)
    page.drawString(margin + 6, y - 0.5, _clean_text(sha256, 80))
    y -= 20

    # Visual Evidence Section (omitted for NO_FACE)
    if verdict_norm != "NO_FACE" and images is not None and len(images) == 3:
        page.setFont("Helvetica-Bold", 10)
        page.setFillColor(NAVY)
        page.drawString(margin, y, "Visual Forensic Evidence")
        y -= 6
        page.setStrokeColor(BORDER)
        page.line(margin, y, page_w - margin, y)
        y -= 10

        panel_size = 158.0
        gap = (content_w - 3 * panel_size) / 2.0
        titles = (
            "1.3x Expanded Face Crop",
            "Spatial Activation Heatmap",
            "OpenCV Error Level Analysis (Q90)",
        )
        captions = (
            "Input crop clamped to image bounds.",
            "Activation map (NOT Grad-CAM).",
            "Simulated JPEG Q90 diff map.",
        )
        img_y = y - panel_size
        for i, (title, cap, raw_img) in enumerate(zip(titles, captions, images, strict=True)):
            px = margin + i * (panel_size + gap)
            page.setStrokeColor(BORDER)
            page.setLineWidth(0.7)
            page.rect(px - 1, img_y - 1, panel_size + 2, panel_size + 2, stroke=1, fill=0)
            page.drawImage(_as_image_reader(raw_img), px, img_y, panel_size, panel_size, preserveAspectRatio=True)
            page.setFont("Helvetica-Bold", 8)
            page.setFillColor(NAVY)
            page.drawCentredString(px + panel_size / 2.0, img_y - 12, title)
            page.setFont("Helvetica", 7)
            page.setFillColor(SLATE)
            page.drawCentredString(px + panel_size / 2.0, img_y - 22, cap)

        y = img_y - 36
        y = _draw_wrapped(page, EXPLANATION_NOTE, margin, y, "Helvetica-Oblique", 7.3, content_w, 9.5, max_lines=2, color=SLATE)
        y -= 10
    elif verdict_norm == "NO_FACE":
        page.setFillColor(LIGHT_BG)
        page.setStrokeColor(NO_FACE_AMBER)
        page.roundRect(margin, y - 46, content_w, 42, 4, stroke=1, fill=1)
        page.setFont("Helvetica-Bold", 9)
        page.setFillColor(NO_FACE_AMBER)
        page.drawString(margin + 12, y - 19, "Visual evidence omitted (NO_FACE)")
        page.setFont("Helvetica", 8)
        page.setFillColor(SLATE)
        page.drawString(
            margin + 12,
            y - 34,
            "No human face was detected in the submitted media; model inference was not executed.",
        )
        y -= 60

    # Metadata & Provenance Signals
    page.setFont("Helvetica-Bold", 10)
    page.setFillColor(NAVY)
    page.drawString(margin, y, "Metadata & Provenance Indicators (Unverified)")
    y -= 6
    page.setStrokeColor(BORDER)
    page.line(margin, y, page_w - margin, y)
    y -= 13

    safe_meta = metadata if isinstance(metadata, dict) else {}
    status_line = f"Status: {_clean_text(safe_meta.get('status'), 40)}   |   {metadata_description(safe_meta)}"
    y = _draw_wrapped(page, status_line, margin, y, "Helvetica-Bold", 8, content_w, 10.5, max_lines=2, color=NAVY)

    keywords = safe_meta.get("xmp_hits") or safe_meta.get("keywords") or []
    kw_text = ", ".join(_clean_text(k, 40) for k in keywords) if keywords else "None detected"
    y = _draw_wrapped(page, f"XMP / Keyword Hits: {kw_text}", margin, y - 2, "Helvetica", 8, content_w, 10.5, max_lines=2, color=SLATE)

    c2pa_status = (
        f"C2PA Marker Present: {'Yes (unverified)' if safe_meta.get('c2pa_marker_present') else 'No'}   |   "
        f"Cryptographic Verification: {'Not performed (offline unverified)' if not safe_meta.get('provenance_verified') else 'Verified'}"
    )
    y = _draw_wrapped(page, c2pa_status, margin, y - 2, "Helvetica", 8, content_w, 10.5, max_lines=2, color=SLATE)

    exif = safe_meta.get("exif") if isinstance(safe_meta.get("exif"), dict) else {}
    if exif:
        y -= 3
        for idx, (tag, value) in enumerate(list(exif.items())[:5]):
            if y < 95:
                break
            line = f"EXIF {_clean_text(tag, 24)}: {_clean_text(value, 95)}"
            y = _draw_wrapped(page, line, margin, y, "Helvetica", 7.8, content_w, 10, max_lines=1, color=SLATE)
    else:
        y -= 2
        page.setFont("Helvetica", 7.8)
        page.setFillColor(SLATE)
        page.drawString(margin, y, "EXIF Tags: None available (missing metadata does not imply manipulation).")

    # Footer disclaimer box (pinned cleanly at bottom of single A4 page)
    disc_h = 46
    disc_y = 30
    page.setFillColor(LIGHT_BG)
    page.setStrokeColor(BORDER)
    page.roundRect(margin, disc_y, content_w, disc_h, 4, stroke=1, fill=1)
    page.setFont("Helvetica-Bold", 7.5)
    page.setFillColor(NAVY)
    page.drawString(margin + 10, disc_y + disc_h - 12, "ACADEMIC DISCLAIMER")
    _draw_wrapped(
        page,
        DISCLAIMER,
        margin + 10,
        disc_y + disc_h - 23,
        "Helvetica",
        7.5,
        content_w - 20,
        9.5,
        max_lines=3,
        color=SLATE,
    )
    page.setFont("Helvetica", 6.8)
    page.setFillColor(SLATE)
    page.drawCentredString(page_w / 2.0, 16, "MEViT Lite Forensics  |  Offline Local CPU Analysis  |  Page 1 of 1")

    page.showPage()
    page.save()
    return buf.getvalue()


def report(name, digest, metadata, verdict, confidence, images, detail):
    """Backward-compatible wrapper preserving legacy positional signature."""
    v = str(verdict).upper()
    fake_prob = None
    if v == "FAKE":
        fake_prob = float(confidence)
    elif v == "REAL":
        fake_prob = float(1.0 - float(confidence))
    return generate_forensic_pdf(
        filename=name,
        sha256=digest,
        metadata=metadata,
        verdict=v,
        fake_probability=fake_prob,
        images=images,
        detail=detail,
    )
