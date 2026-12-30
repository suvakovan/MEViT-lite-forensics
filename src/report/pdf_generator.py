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
from src.explain.verdict import (
    DEFAULT_REVIEW_BAND,
    REVIEW_BAND_DISCLOSURE,
    SCORE_DISCLOSURE,
    evaluate_score_presentation,
)

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
DISCLAIMER = (
    "Automated predictions are probabilistic model estimates and may produce false positives or false negatives. "
    "Results should be reviewed alongside source provenance and independent forensic evidence."
)
EXPLANATION_NOTE = (
    "Spatial Activation Heatmap highlights regions with strong neural activations and is NOT "
    "class-specific Grad-CAM. ELA visualizes JPEG recompression differences and cannot independently "
    "prove manipulation."
)

NAVY = colors.HexColor("#0D1117")
NAVY_SOFT = colors.HexColor("#161B22")
TEAL = colors.HexColor("#30363D")
SLATE = colors.HexColor("#475569")
MUTED = colors.HexColor("#64748B")
LIGHT_BG = colors.HexColor("#F3F6FA")
BORDER = colors.HexColor("#CBD5E1")
REAL_GREEN = colors.HexColor("#15803D")
FAKE_RED = colors.HexColor("#B91C1C")
REVIEW_AMBER = colors.HexColor("#B45309")
AMBER_BAND_FILL = colors.HexColor("#FEF3C7")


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


def _tone_color(tone: str):
    if tone == "red":
        return FAKE_RED
    if tone == "green":
        return REAL_GREEN
    return REVIEW_AMBER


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


def _draw_score_gauge(
    page: Canvas,
    x: float,
    y: float,
    width: float,
    height: float,
    pres: dict[str, Any],
) -> None:
    """Draw a vector 0%–100% horizontal Manipulation Score bar with threshold & review band."""
    # Track
    page.setFillColor(colors.HexColor("#E2E8F0"))
    page.setStrokeColor(BORDER)
    page.setLineWidth(0.6)
    page.roundRect(x, y, width, height, height / 2.0, stroke=1, fill=1)

    t = pres.get("threshold")
    s = pres.get("score")
    if t is not None:
        b_low = pres["review_band_low"]
        b_high = pres["review_band_high"]
        bx1 = x + b_low * width
        bx2 = x + b_high * width
        page.setFillColor(AMBER_BAND_FILL)
        page.rect(bx1, y + 0.5, max(1.0, bx2 - bx1), height - 1.0, stroke=0, fill=1)

        # Threshold marker
        tx = x + t * width
        page.setStrokeColor(NAVY)
        page.setLineWidth(1.6)
        page.line(tx, y - 4, tx, y + height + 4)
        page.setFont("Helvetica-Bold", 6.5)
        page.setFillColor(NAVY)
        page.drawCentredString(tx, y + height + 6, f"Threshold {t * 100.0:.2f}%")

    if s is not None:
        sx = x + s * width
        marker_color = _tone_color(pres["display_tone"])
        page.setFillColor(marker_color)
        page.setStrokeColor(colors.white)
        page.setLineWidth(1.0)
        page.circle(sx, y + height / 2.0, height * 0.58, stroke=1, fill=1)
        page.setFont("Helvetica-Bold", 6.5)
        page.setFillColor(marker_color)
        page.drawCentredString(max(x + 28, min(x + width - 28, sx)), y - 9, f"Score {s * 100.0:.2f}%")

    # Scale ticks
    page.setFont("Helvetica", 6.2)
    page.setFillColor(MUTED)
    page.drawString(x, y - 9, "0%")
    page.drawRightString(x + width, y - 9, "100%")


def generate_forensic_pdf(
    *,
    filename: str,
    sha256: str,
    metadata: dict[str, Any],
    verdict: str,
    fake_probability: float | None = None,
    threshold_used: float | None = None,
    review_band: float = DEFAULT_REVIEW_BAND,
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
    pres = evaluate_score_presentation(
        fake_probability,
        threshold_used,
        verdict=verdict,
        review_band=review_band,
    )
    buf = BytesIO()
    page_w, page_h = A4
    margin = 34.0
    content_w = page_w - 2 * margin
    page = Canvas(buf, pagesize=A4)
    page.setTitle("ConvFormer-Nano v1.0 — Offline AI Face Forensics Report")

    ts_str = timestamp_ist or datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    accent = _tone_color(pres["display_tone"])

    # Header bar
    page.setFillColor(NAVY)
    page.rect(0, page_h - 66, page_w, 66, stroke=0, fill=1)
    page.setFillColor(TEAL)
    page.rect(0, page_h - 70, page_w, 4, stroke=0, fill=1)
    page.setFillColor(colors.white)
    page.setFont("Helvetica-Bold", 15.0)
    page.drawString(margin, page_h - 29, "ConvFormer-Nano  |  Offline AI Face Forensics Report")
    page.setFont("Helvetica", 7.8)
    page.setFillColor(colors.HexColor("#CBD5E1"))
    page.drawString(
        margin,
        page_h - 46,
        f"Powered by QuantaConvViT (Compact MEViT-B4 + SRM)  |  {_clean_text(ts_str, 40)}",
    )
    if academic_demo:
        page.setFont("Helvetica-Bold", 7.3)
        page.setFillColor(colors.HexColor("#FEF3C7"))
        page.drawRightString(page_w - margin, page_h - 46, "ACADEMIC DEMONSTRATION MODE")

    y = page_h - 86

    # Status / Verdict card
    is_no_face = pres["binary_verdict"] == "NO_FACE"
    card_h = 68 if is_no_face else 108
    page.setFillColor(LIGHT_BG)
    page.setStrokeColor(accent)
    page.setLineWidth(1.4)
    page.roundRect(margin, y - card_h, content_w, card_h, 6, stroke=1, fill=1)
    page.setFillColor(accent)
    page.rect(margin, y - card_h, 7, card_h, stroke=0, fill=1)

    page.setFont("Helvetica-Bold", 16.5)
    page.drawString(margin + 16, y - 24, pres["display_status"])
    page.setFont("Helvetica", 8.3)
    page.setFillColor(SLATE)
    page.drawString(margin + 16, y - 38, _clean_text(pres["display_subtitle"], 95))

    page.setFont("Helvetica-Bold", 8.3)
    page.setFillColor(NAVY)
    page.drawRightString(page_w - margin - 12, y - 22, f"Scan ID: #{_clean_text(record_id, 18)}")
    page.setFont("Helvetica", 7.8)
    page.setFillColor(MUTED)
    page.drawRightString(page_w - margin - 12, y - 36, f"Detector: {_clean_text(detector_backend, 24)}")

    if not is_no_face:
        score_txt = f"{pres['score_pct']:.2f}%" if pres["score_pct"] is not None else "N/A"
        thr_txt = f"{pres['threshold_pct']:.2f}%" if pres["threshold_pct"] is not None else "Not recorded"
        cols = [
            ("MANIPULATION SCORE", score_txt),
            ("DECISION THRESHOLD", thr_txt),
            ("TECHNICAL VERDICT", pres["binary_verdict"]),
        ]
        col_x_positions = [margin + 16, margin + 178, margin + 345]
        for (lbl, val), cx in zip(cols, col_x_positions):
            page.setFont("Helvetica-Bold", 6.6)
            page.setFillColor(MUTED)
            page.drawString(cx, y - 54, lbl)
            page.setFont("Helvetica-Bold", 12)
            page.setFillColor(NAVY)
            page.drawString(cx, y - 68, val)

        page.setFont("Helvetica", 7.5)
        page.setFillColor(SLATE)
        page.drawString(margin + 16, y - 81, f"Threshold margin: {_clean_text(pres['margin_text'], 90)}")

        _draw_score_gauge(page, margin + 16, y - 97, content_w - 32, 9, pres)

    y -= card_h + 12

    # Summary & Runtime Telemetry
    page.setFont("Helvetica-Bold", 9.8)
    page.setFillColor(NAVY)
    page.drawString(margin, y, "Scan Summary & Runtime Telemetry")
    y -= 5
    page.setStrokeColor(BORDER)
    page.setLineWidth(0.7)
    page.line(margin, y, page_w - margin, y)
    y -= 12

    y = _draw_wrapped(
        page,
        f"File: {_clean_text(filename, 180)}",
        margin,
        y,
        "Helvetica-Bold",
        8.3,
        content_w,
        10.5,
        max_lines=2,
        color=NAVY,
    )
    y -= 3

    inf_str = "Not executed" if is_no_face else (f"{inference_latency_ms:.1f} ms" if inference_latency_ms is not None else "N/A")
    tot_str = f"{total_latency_ms:.1f} ms" if total_latency_ms is not None else "N/A"
    fr_str = (
        f"{frames_analyzed} / {frames_sampled} sampled"
        if (frames_analyzed is not None and frames_sampled is not None)
        else (str(frames_analyzed) if frames_analyzed is not None else "N/A")
    )
    tta_str = "Enabled" if tta_enabled is True else ("Disabled" if tta_enabled is False else "N/A")

    meta_pairs = [
        ("Media Type", _clean_text(media_type, 30)),
        ("Model Version", _clean_text(model_version, 44)),
        ("Active Mode", f"Flip-TTA: {tta_str}"),
        ("Frames Analyzed", fr_str),
        ("Inference Time", inf_str),
        ("Total Analysis Time", tot_str),
    ]
    col_w = content_w / 2.0
    for idx, (label, val) in enumerate(meta_pairs):
        cx = margin + (idx % 2) * col_w
        cy = y - (idx // 2) * 13
        page.setFont("Helvetica-Bold", 7.8)
        page.setFillColor(SLATE)
        page.drawString(cx, cy, f"{label}:")
        page.setFont("Helvetica", 7.8)
        page.setFillColor(NAVY)
        page.drawString(cx + 95, cy, _clean_text(val, 44))
    y -= 3 * 13 + 3

    if detail:
        y = _draw_wrapped(page, _clean_text(detail, 260), margin, y, "Helvetica", 7.8, content_w, 10, max_lines=2, color=SLATE)
        y -= 3

    # SHA-256 fingerprint
    page.setFont("Helvetica-Bold", 7.6)
    page.setFillColor(SLATE)
    page.drawString(margin, y, "SHA-256 Fingerprint (original untouched bytes):")
    y -= 11
    page.setFillColor(LIGHT_BG)
    page.rect(margin, y - 4, content_w, 15, stroke=0, fill=1)
    page.setFont("Courier", 8.2)
    page.setFillColor(NAVY)
    page.drawString(margin + 6, y, _clean_text(sha256, 80))
    y -= 18

    # Visual Evidence Section
    if not is_no_face and images is not None and len(images) == 3:
        page.setFont("Helvetica-Bold", 9.8)
        page.setFillColor(NAVY)
        page.drawString(margin, y, "Visual Forensic Evidence")
        y -= 5
        page.setStrokeColor(BORDER)
        page.line(margin, y, page_w - margin, y)
        y -= 9

        panel_size = 160.0
        gap = (content_w - 3 * panel_size) / 2.0
        titles = (
            "Expanded Face Crop (1.3x)",
            "Spatial Activation Heatmap",
            "Error Level Analysis (JPEG Q90)",
        )
        captions = (
            "224x224 RGB input crop clamped to bounds.",
            "Strong activations (NOT Grad-CAM).",
            "Simulated JPEG Q90 diff map.",
        )
        img_y = y - panel_size
        for i, (title, cap, raw_img) in enumerate(zip(titles, captions, images, strict=True)):
            px = margin + i * (panel_size + gap)
            page.setStrokeColor(BORDER)
            page.setLineWidth(0.7)
            page.rect(px - 1, img_y - 1, panel_size + 2, panel_size + 2, stroke=1, fill=0)
            page.drawImage(_as_image_reader(raw_img), px, img_y, panel_size, panel_size, preserveAspectRatio=True)
            page.setFont("Helvetica-Bold", 7.9)
            page.setFillColor(NAVY)
            page.drawCentredString(px + panel_size / 2.0, img_y - 11, title)
            page.setFont("Helvetica", 6.9)
            page.setFillColor(SLATE)
            page.drawCentredString(px + panel_size / 2.0, img_y - 20, cap)

        y = img_y - 32
        y = _draw_wrapped(page, EXPLANATION_NOTE, margin, y, "Helvetica-Oblique", 7.2, content_w, 9.2, max_lines=2, color=SLATE)
        y -= 8
    elif is_no_face:
        page.setFillColor(LIGHT_BG)
        page.setStrokeColor(REVIEW_AMBER)
        page.roundRect(margin, y - 42, content_w, 38, 4, stroke=1, fill=1)
        page.setFont("Helvetica-Bold", 8.8)
        page.setFillColor(REVIEW_AMBER)
        page.drawString(margin + 12, y - 17, "Visual evidence omitted (NO_FACE)")
        page.setFont("Helvetica", 7.8)
        page.setFillColor(SLATE)
        page.drawString(
            margin + 12,
            y - 31,
            "No human face was detected in the submitted media; model inference was not executed.",
        )
        y -= 54

    # Metadata & Provenance Signals
    page.setFont("Helvetica-Bold", 9.8)
    page.setFillColor(NAVY)
    page.drawString(margin, y, "Metadata & Provenance Indicators (Unverified)")
    y -= 5
    page.setStrokeColor(BORDER)
    page.line(margin, y, page_w - margin, y)
    y -= 12

    safe_meta = metadata if isinstance(metadata, dict) else {}
    status_line = f"Status: {_clean_text(safe_meta.get('status'), 40)}   |   {metadata_description(safe_meta)}"
    y = _draw_wrapped(page, status_line, margin, y, "Helvetica-Bold", 7.8, content_w, 10, max_lines=2, color=NAVY)

    keywords = safe_meta.get("xmp_hits") or safe_meta.get("keywords") or []
    kw_text = ", ".join(_clean_text(k, 40) for k in keywords) if keywords else "None detected"
    y = _draw_wrapped(page, f"XMP / Keyword Hits: {kw_text}", margin, y - 2, "Helvetica", 7.8, content_w, 10, max_lines=2, color=SLATE)

    c2pa_status = (
        f"C2PA Marker Present: {'Yes (unverified)' if safe_meta.get('c2pa_marker_present') else 'No'}   |   "
        f"Cryptographic Verification: {'Not performed (offline unverified)' if not safe_meta.get('provenance_verified') else 'Verified'}"
    )
    y = _draw_wrapped(page, c2pa_status, margin, y - 2, "Helvetica", 7.8, content_w, 10, max_lines=2, color=SLATE)

    exif = safe_meta.get("exif") if isinstance(safe_meta.get("exif"), dict) else {}
    if exif:
        y -= 2
        for tag, value in list(exif.items())[:5]:
            if y < 105:
                break
            line = f"EXIF {_clean_text(tag, 24)}: {_clean_text(value, 95)}"
            y = _draw_wrapped(page, line, margin, y, "Helvetica", 7.6, content_w, 9.6, max_lines=1, color=SLATE)
    else:
        y -= 2
        page.setFont("Helvetica", 7.6)
        page.setFillColor(SLATE)
        page.drawString(margin, y, "EXIF Tags: None available (missing metadata does not imply manipulation).")

    # Score & Review-band note
    y = min(y - 14, 128)
    _draw_wrapped(
        page,
        f"{SCORE_DISCLOSURE} {REVIEW_BAND_DISCLOSURE}",
        margin,
        y,
        "Helvetica-Oblique",
        6.8,
        content_w,
        8.6,
        max_lines=3,
        color=MUTED,
    )

    # Footer disclaimer box
    disc_h = 42
    disc_y = 28
    page.setFillColor(LIGHT_BG)
    page.setStrokeColor(BORDER)
    page.roundRect(margin, disc_y, content_w, disc_h, 4, stroke=1, fill=1)
    page.setFont("Helvetica-Bold", 7.2)
    page.setFillColor(NAVY)
    page.drawString(margin + 10, disc_y + disc_h - 11, "ACADEMIC DISCLAIMER & LIMITATIONS")
    _draw_wrapped(
        page,
        DISCLAIMER,
        margin + 10,
        disc_y + disc_h - 21,
        "Helvetica",
        7.2,
        content_w - 20,
        9.0,
        max_lines=2,
        color=SLATE,
    )
    page.setFont("Helvetica", 6.7)
    page.setFillColor(MUTED)
    page.drawCentredString(page_w / 2.0, 15, "MEViT AI Face Forensics  |  Offline Local CPU Analysis  |  Page 1 of 1")

    page.showPage()
    page.save()
    return buf.getvalue()


def report(name, digest, metadata, verdict, confidence, images, detail):
    """Backward-compatible wrapper preserving legacy positional signature."""
    v = str(verdict).upper()
    score = None
    if v == "FAKE":
        score = float(confidence)
    elif v == "REAL":
        score = float(1.0 - float(confidence))
    return generate_forensic_pdf(
        filename=name,
        sha256=digest,
        metadata=metadata,
        verdict=v,
        fake_probability=score,
        images=images,
        detail=detail,
    )
