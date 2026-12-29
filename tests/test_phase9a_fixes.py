"""Phase 9A tests: honest verdict presentation, reliable PNG data-URI rendering,
explicit PDF UX, strict bundle receipts, cache invalidation, and Torch-free isolation."""

from __future__ import annotations

import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import socket
import sqlite3
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from src.db import db_helper
from src.explain.gradcam_ela import (
    generate_activation_cam_overlay,
    generate_ela_map,
    png,
    png_bytes_to_data_uri,
    validate_png_bytes,
)
from src.explain.verdict import DEFAULT_REVIEW_BAND, evaluate_score_presentation
from src.export import onnx_inference as inf
from src.report.pdf_generator import generate_forensic_pdf

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_LOCAL_IMPORTS = ("torch", "torchvision", "timm", "albumentations", "sklearn", "transformers")


def _sample_crop(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(224, 224, 3), dtype=np.uint8)


def _write_synthetic_bundle(bundle_dir: Path, *, drop_receipt_key: str | None = None) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    m_bytes = b"model-bytes"
    t_bytes = b"tail-bytes"
    (bundle_dir / "mevit_int8.onnx").write_bytes(m_bytes)
    (bundle_dir / "gradcam_tail.pt.gz").write_bytes(t_bytes)
    m_sha = sha256(m_bytes).hexdigest()
    t_sha = sha256(t_bytes).hexdigest()
    cal = {
        "schema_version": 1,
        "single_pass": {"image": {"optimal_threshold": 0.88}, "video": {"optimal_threshold": 0.48}},
        "flip_tta": {
            "image": {"optimal_threshold": 0.74, "low_fpr_threshold": None},
            "video": {"optimal_threshold": 0.58, "low_fpr_threshold": 0.79},
        },
        "deployment": {"tta_enabled": True},
    }
    cal_bytes = json.dumps(cal).encode("utf-8")
    (bundle_dir / "calibrated_threshold.json").write_bytes(cal_bytes)
    cal_sha = sha256(cal_bytes).hexdigest()
    meta = {
        "schema_version": 1,
        "model_version": "efficientnet_b4-srm-dynamic_linear",
        "artifacts": {
            "int8_onnx_sha256": m_sha,
            "gradcam_tail_sha256": t_sha,
            "calibration_sha256": cal_sha,
        },
        "thresholds": {
            "tta_enabled": True,
            "single_pass": cal["single_pass"],
            "flip_tta": cal["flip_tta"],
        },
        "status": {"production_approved": False, "numerical_validation_approved": True},
    }
    receipt = {
        "n": 3518,
        "sha256": m_sha,
        "tail_sha256": t_sha,
        "calibration_sha256": cal_sha,
        "fp32_auc": 0.7978,
        "int8_auc": 0.79777,
        "flip_fp32_auc": 0.8074,
        "flip_int8_auc": 0.807405,
        "fp32_parity_policy_version": "phase8b_v1",
        "fp32_phase8b_parity_passed": True,
        "fp32_active_policy_passed": True,
        "fp32_full_fidelity_completed": True,
        "fp32_full_fidelity_passed": True,
        "diagnostic": False,
        "numerical_validation_approved": True,
        "production_approved": False,
        "target_laptop_latency_approved": False,
    }
    if drop_receipt_key is not None:
        receipt.pop(drop_receipt_key, None)
    (bundle_dir / "model_bundle_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (bundle_dir / "validated.json").write_text(json.dumps(receipt), encoding="utf-8")
    return bundle_dir


# ---------------------------------------------------------------------------
# Honest Verdict Presentation & Review Band
# ---------------------------------------------------------------------------


def test_score_0_709_threshold_0_74_review_recommended():
    pres = evaluate_score_presentation(0.7090, 0.7400, review_band=DEFAULT_REVIEW_BAND)
    assert pres["binary_verdict"] == "REAL"
    assert pres["review_recommended"] is True
    assert pres["display_status"] == "REVIEW RECOMMENDED"
    assert pres["display_subtitle"] == "Close to decision threshold"
    assert pres["display_tone"] == "amber"
    assert pres["score_pct"] == pytest.approx(70.90)
    assert pres["threshold_pct"] == pytest.approx(74.00)
    assert pres["margin_pct_points"] == pytest.approx(3.10)
    assert pres["margin_direction"] == "below"
    assert pres["margin_text"] == "3.10 percentage points below"
    assert pres["score_label"] == "Manipulation Score"


def test_exact_threshold_boundary_and_outside_bands():
    # Exact boundary -> FAKE (>= threshold), amber review recommended, 0.00 pp
    at_thr = evaluate_score_presentation(0.74, 0.74)
    assert at_thr["binary_verdict"] == "FAKE"
    assert at_thr["review_recommended"] is True
    assert at_thr["display_tone"] == "amber"
    assert at_thr["margin_pct_points"] == pytest.approx(0.0)
    assert "At decision threshold" in at_thr["margin_text"]

    # Clearly below review band -> LOW RISK (REAL), green
    low = evaluate_score_presentation(0.315, 0.74)
    assert low["binary_verdict"] == "REAL"
    assert low["review_recommended"] is False
    assert low["display_status"] == "LOW RISK (REAL)"
    assert low["display_tone"] == "green"

    # Clearly above review band -> ELEVATED RISK (FAKE), red
    high = evaluate_score_presentation(0.9968, 0.74)
    assert high["binary_verdict"] == "FAKE"
    assert high["review_recommended"] is False
    assert high["display_status"] == "ELEVATED RISK (FAKE)"
    assert high["display_tone"] == "red"

    # Single-pass image (0.88), video (0.48), Flip-TTA video (0.58)
    assert evaluate_score_presentation(0.85, 0.88)["review_recommended"] is True
    assert evaluate_score_presentation(0.45, 0.48)["review_recommended"] is True
    assert evaluate_score_presentation(0.60, 0.58)["binary_verdict"] == "FAKE"
    assert evaluate_score_presentation(0.60, 0.58)["review_recommended"] is True

    # NO_FACE & legacy historical row without threshold (never guesses threshold!)
    nf = evaluate_score_presentation(None, None, verdict="NO_FACE")
    assert nf["binary_verdict"] == "NO_FACE"
    assert nf["display_status"] == "NO FACE"
    assert nf["display_tone"] == "amber"

    hist = evaluate_score_presentation(0.709, None, verdict="REAL")
    assert hist["threshold"] is None
    assert hist["review_recommended"] is False
    assert "not recorded" in hist["margin_text"].lower()


# ---------------------------------------------------------------------------
# Reliable Offline PNG Rendering & Validation
# ---------------------------------------------------------------------------


def test_png_validation_and_base64_data_uri_roundtrip():
    crop = _sample_crop(7)
    raw_png = png(crop)
    validated, w, h = validate_png_bytes(raw_png, expected_size=(224, 224))
    assert (w, h) == (224, 224)
    uri = png_bytes_to_data_uri(validated, expected_size=(224, 224))
    assert uri.startswith("data:image/png;base64,")
    decoded = base64.b64decode(uri.split(",", 1)[1])
    with Image.open(BytesIO(decoded)) as im:
        assert im.format == "PNG" and im.mode == "RGB" and im.size == (224, 224)

    # Invalid PNG inputs must raise clearly
    with pytest.raises(ValueError, match="empty|short"):
        validate_png_bytes(b"")
    with pytest.raises(ValueError, match="signature"):
        validate_png_bytes(b"not-a-png-payload-at-all")
    with pytest.raises(ValueError, match="Failed to decode"):
        validate_png_bytes(b"\x89PNG\r\n\x1a\ncorrupt-payload")
    with pytest.raises(ValueError, match="dimensions"):
        validate_png_bytes(png(np.zeros((100, 100, 3), dtype=np.uint8)), expected_size=(224, 224))


def test_three_evidence_panels_and_pdf_filename_and_html_escaping(tmp_path):
    crop = _sample_crop(9)
    act = generate_activation_cam_overlay(crop, np.random.default_rng(1).normal(size=(2, 448, 7, 7)).astype(np.float32))
    el = generate_ela_map(crop, jpeg_quality=90, out_size=224)
    imgs = [png(crop), png(act), png(el)]

    # PDF generated with 0.709 / 0.74 review status fits single A4 page
    digest = sha256(b"x").hexdigest()
    pdf = generate_forensic_pdf(
        filename="<script>alert(1)</script>_face.jpg",
        sha256=digest,
        metadata={"status": "metadata_stripped", "exif": {}, "xmp_hits": [], "c2pa_marker_present": False, "provenance_verified": False},
        verdict="REAL",
        fake_probability=0.7090,
        threshold_used=0.74,
        model_version="efficientnet_b4-srm-dynamic_linear",
        record_id=4,
        media_type="JPEG Image",
        tta_enabled=True,
        frames_analyzed=1,
        frames_sampled=1,
        inference_latency_ms=43.5,
        total_latency_ms=120.0,
        detector_backend="haar",
        images=imgs,
    )
    assert pdf.startswith(b"%PDF")
    assert len(re.findall(rb"/Type\s*/Page\b(?!s)", pdf)) == 1

    # Explicit preferred filename MEViT_Report_Scan_004.pdf persisted & SQLite updated
    rid = db_helper.save_maps("test.jpg", digest, "REAL", 0.7090, imgs[1], imgs[2], root=tmp_path, filename_suffix="_activation")
    rel = db_helper.save_pdf(rid, pdf, root=tmp_path, preferred_filename="MEViT_Report_Scan_004.pdf")
    assert rel.name == "MEViT_Report_Scan_004.pdf"
    assert (tmp_path / rel).read_bytes() == pdf
    with sqlite3.connect(tmp_path / "data/local_outputs.db") as db:
        assert db.execute("SELECT COUNT(*), pdf_path FROM saved_outputs").fetchone() == (1, str(rel))


# ---------------------------------------------------------------------------
# Strict Missing Mandatory Validation Receipt Fields & Cache Invalidation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "missing_key",
    [
        "fp32_parity_policy_version",
        "fp32_phase8b_parity_passed",
        "fp32_active_policy_passed",
        "fp32_full_fidelity_completed",
        "fp32_full_fidelity_passed",
        "numerical_validation_approved",
        "diagnostic",
    ],
)
def test_missing_mandatory_receipt_field_fails_validation(tmp_path, missing_key):
    bdir = _write_synthetic_bundle(tmp_path / f"drop_{missing_key}", drop_receipt_key=missing_key)
    res = inf.load_and_verify_deployment_bundle(bdir, verify_session=False)
    assert res["status"] == "invalid"
    assert res["ready"] is False
    assert res["errors"]


def test_bundle_artifact_fingerprint_invalidates_on_change(tmp_path):
    bdir = _write_synthetic_bundle(tmp_path / "fp_test")
    fp1 = inf.bundle_artifact_fingerprint(bdir)
    (bdir / "mevit_int8.onnx").write_bytes(b"different-length-model-bytes")
    fp2 = inf.bundle_artifact_fingerprint(bdir)
    assert fp1 != fp2


# ---------------------------------------------------------------------------
# Torch-free imports, offline startup & real deployment bundle inference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_name",
    [
        "app.streamlit_app",
        "src.explain.verdict",
        "src.explain.gradcam_ela",
        "src.report.pdf_generator",
        "src.export.onnx_inference",
    ],
)
def test_zero_forbidden_imports_in_phase9a_modules(module_name):
    code = (
        f"import importlib, sys; "
        f"importlib.import_module('{module_name}'); "
        f"bad = [m for m in {FORBIDDEN_LOCAL_IMPORTS!r} if m in sys.modules or any(k.startswith(m + '.') for k in sys.modules)]; "
        f"assert not bad, f'Forbidden imports: {{bad}}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"{module_name} imported forbidden packages:\n{proc.stderr}\n{proc.stdout}"


def test_offline_apptest_startup_no_network(monkeypatch):
    def _deny(*args, **kwargs):
        raise RuntimeError("External network forbidden")

    monkeypatch.setattr(socket, "create_connection", _deny)
    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"))
    at.run(timeout=45)
    assert not at.exception


def test_real_deployment_bundle_inference_and_evidence():
    bdir = inf.resolve_bundle_dir(REPO_ROOT)
    status = inf.load_and_verify_deployment_bundle(bdir, project_root=REPO_ROOT)
    if status["status"] == "missing":
        pytest.skip("Real deployment bundle not installed at checkpoints/onnx/")
    assert status["ready"] is True, status["errors"]
    assert status["production_approved"] is False
    assert status["academic_demo_mode"] is True

    with inf.ONNXDeepfakeEngine(status["model_path"], meta_path=status["meta_path"], intra_threads=4) as engine:
        crop = _sample_crop(42)
        pred = engine.predict_crop(crop, use_tta=True)
        assert pred["threshold_used"] == pytest.approx(0.74)
        assert pred["feature_maps"].shape == (2, 448, 7, 7)
        act_png = png(generate_activation_cam_overlay(crop, pred["feature_maps"]))
        ela_png = png(generate_ela_map(crop, 90, 224))
        for raw_img in (png(crop), act_png, ela_png):
            uri = png_bytes_to_data_uri(raw_img, expected_size=(224, 224))
            assert uri.startswith("data:image/png;base64,")
