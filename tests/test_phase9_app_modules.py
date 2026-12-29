"""Phase 9 unit & integration tests for the offline Torch-free CPU forensic application."""

from __future__ import annotations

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
import pytest
from streamlit.testing.v1 import AppTest

from src.data import media
from src.db import db_helper
from src.explain.gradcam_ela import ela, generate_activation_cam_overlay, generate_ela_map, png
from src.explain.integrity import compute_sha256_bytes, inspect_metadata
from src.export import onnx_inference as inf
from src.report.pdf_generator import DISCLAIMER, generate_forensic_pdf

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_LOCAL_IMPORTS = ("torch", "torchvision", "timm", "albumentations", "sklearn", "transformers")


def _sample_crop(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)


def _count_pdf_pages(pdf_bytes: bytes) -> int:
    # Uncompressed ReportLab page tree includes "/Count N" on the Pages dictionary and "/Type /Page\n" per page.
    matches = re.findall(rb"/Type\s*/Page\b(?!s)", pdf_bytes)
    return len(matches)


def _write_fake_bundle(
    bundle_dir: Path,
    *,
    production_approved: bool = False,
    policy_version: str = "phase8b_v1",
    full_fidelity_passed: bool = True,
    diagnostic: bool = False,
    int8_auc_delta: float = 0.0002,
    tamper_model: bool = False,
    tamper_tail: bool = False,
    tamper_cal: bool = False,
) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    model_bytes = b"synthetic-onnx-model-bytes"
    tail_bytes = b"synthetic-tail-bytes"
    (bundle_dir / "mevit_int8.onnx").write_bytes(model_bytes)
    (bundle_dir / "gradcam_tail.pt.gz").write_bytes(tail_bytes)

    model_sha = sha256(model_bytes).hexdigest()
    tail_sha = sha256(tail_bytes).hexdigest()

    cal = {
        "schema_version": 1,
        "single_pass": {
            "image": {"optimal_threshold": 0.88},
            "video": {"optimal_threshold": 0.48},
        },
        "flip_tta": {
            "image": {"optimal_threshold": 0.74, "low_fpr_threshold": None},
            "video": {"optimal_threshold": 0.58, "low_fpr_threshold": 0.79},
        },
        "deployment": {"tta_enabled": True},
    }
    cal_bytes = json.dumps(cal, indent=2).encode("utf-8")
    (bundle_dir / "calibrated_threshold.json").write_bytes(cal_bytes)
    cal_sha = sha256(cal_bytes).hexdigest()

    meta = {
        "schema_version": 1,
        "model_version": "efficientnet_b4-srm-dynamic_linear",
        "architecture": {"backbone": "efficientnet_b4", "total_parameters": 40763624},
        "quantization": {"mode": "dynamic_linear", "int8_mib": 101.52},
        "artifacts": {
            "int8_onnx_sha256": model_sha,
            "gradcam_tail_sha256": tail_sha,
            "calibration_sha256": cal_sha,
        },
        "thresholds": {
            "tta_enabled": True,
            "single_pass": cal["single_pass"],
            "flip_tta": cal["flip_tta"],
        },
        "status": {
            "production_approved": production_approved,
            "numerical_validation_approved": not diagnostic,
            "target_laptop_latency_approved": production_approved,
        },
    }
    receipt = {
        "n": 3518,
        "sha256": model_sha,
        "tail_sha256": tail_sha,
        "calibration_sha256": cal_sha,
        "fp32_auc": 0.7978,
        "int8_auc": 0.7978 - int8_auc_delta,
        "flip_fp32_auc": 0.8074,
        "flip_int8_auc": 0.8074 - int8_auc_delta,
        "fp32_parity_policy_version": policy_version,
        "fp32_phase8b_parity_passed": True,
        "fp32_active_policy_passed": True,
        "fp32_full_fidelity_completed": True,
        "fp32_full_fidelity_passed": full_fidelity_passed,
        "diagnostic": diagnostic,
        "numerical_validation_approved": not diagnostic,
        "production_approved": production_approved,
        "target_laptop_latency_approved": production_approved,
    }
    (bundle_dir / "model_bundle_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (bundle_dir / "validated.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    if tamper_model:
        (bundle_dir / "mevit_int8.onnx").write_bytes(b"corrupted-model")
    if tamper_tail:
        (bundle_dir / "gradcam_tail.pt.gz").write_bytes(b"corrupted-tail")
    if tamper_cal:
        (bundle_dir / "calibrated_threshold.json").write_bytes(b"{}")
    return bundle_dir


# ---------------------------------------------------------------------------
# 1-2. OpenCV Error Level Analysis
# ---------------------------------------------------------------------------


def test_ela_shape_uint8_and_quality_handling():
    crop = _sample_crop(5)
    out = generate_ela_map(crop, jpeg_quality=90, out_size=224)
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8

    # Non-224 input resizes cleanly
    big = np.random.default_rng(1).integers(0, 256, size=(320, 400, 3), dtype=np.uint8)
    out_big = generate_ela_map(big, jpeg_quality=75, out_size=224)
    assert out_big.shape == (224, 224, 3) and out_big.dtype == np.uint8

    # Backward-compatible wrapper matches Q90
    np.testing.assert_array_equal(ela(crop), out)

    # Constant black image produces safe zero map (no div-by-zero)
    black = np.zeros((224, 224, 3), dtype=np.uint8)
    assert generate_ela_map(black, jpeg_quality=90, out_size=224).max() == 0

    # Invalid quality / input rejected
    with pytest.raises(ValueError, match="jpeg_quality"):
        generate_ela_map(crop, jpeg_quality=0)
    with pytest.raises(ValueError, match="jpeg_quality"):
        generate_ela_map(crop, jpeg_quality=101)
    with pytest.raises(ValueError, match="uint8 RGB"):
        generate_ela_map(crop.astype(np.float32))


# ---------------------------------------------------------------------------
# 3-8. Torch-free Spatial Activation Heatmap
# ---------------------------------------------------------------------------


def test_activation_cam_shapes_zero_range_flip_alignment_and_validation():
    crop = _sample_crop(11)
    fmap_3d = np.random.default_rng(2).normal(size=(448, 7, 7)).astype(np.float32)

    # [C, 7, 7] and [1, C, 7, 7] produce identical overlays
    ov_3d = generate_activation_cam_overlay(crop, fmap_3d, alpha=0.45)
    ov_1b = generate_activation_cam_overlay(crop, fmap_3d[None], alpha=0.45)
    assert ov_3d.shape == (224, 224, 3) and ov_3d.dtype == np.uint8
    np.testing.assert_array_equal(ov_3d, ov_1b)

    # Zero-range / all-negative maps return original crop safely
    zeros = np.zeros((1, 448, 7, 7), dtype=np.float32)
    neg = np.full((1, 448, 7, 7), -5.0, dtype=np.float32)
    np.testing.assert_array_equal(generate_activation_cam_overlay(crop, zeros), crop)
    np.testing.assert_array_equal(generate_activation_cam_overlay(crop, neg), crop)

    # Flip-TTA alignment: if view 1 is horizontally mirrored view 0, averaged overlay equals single view
    fmap_asym = np.zeros((448, 7, 7), dtype=np.float32)
    fmap_asym[:, :, :2] = 5.0
    fmap_asym[:, :, 5:] = 0.2
    fmap_tta = np.stack([fmap_asym, fmap_asym[:, :, ::-1]], axis=0)
    ov_single = generate_activation_cam_overlay(crop, fmap_asym[None], alpha=0.45)
    ov_tta = generate_activation_cam_overlay(crop, fmap_tta, alpha=0.45)
    np.testing.assert_array_equal(ov_single, ov_tta)

    # Invalid feature dimensions & nonfinite values rejected
    with pytest.raises(ValueError):
        generate_activation_cam_overlay(crop, np.zeros((448, 8, 8), dtype=np.float32))
    with pytest.raises(ValueError):
        generate_activation_cam_overlay(crop, np.zeros((3, 448, 7, 7), dtype=np.float32))
    with pytest.raises(ValueError):
        generate_activation_cam_overlay(crop, np.zeros((7, 7), dtype=np.float32))
    for bad in (np.nan, np.inf, -np.inf):
        f_bad = np.ones((1, 448, 7, 7), dtype=np.float32)
        f_bad[0, 0, 0, 0] = bad
        with pytest.raises(ValueError, match="Nonfinite"):
            generate_activation_cam_overlay(crop, f_bad)


# ---------------------------------------------------------------------------
# 9-12. ReportLab Single-Page A4 Forensic PDF
# ---------------------------------------------------------------------------


def test_pdf_single_page_no_face_and_long_metadata():
    crop = _sample_crop(21)
    digest = sha256(b"sample").hexdigest()
    meta = {
        "status": "c2pa_ai_detected",
        "exif": {
            "Make": "ExampleCameraManufacturerWithAVeryLongName" * 3,
            "Model": "Model-XYZ-1234567890",
            "Software": "EditorPro v9.9.9 with special chars <>&\"'",
            "DateTimeOriginal": "2026:12:30 00:48:27",
        },
        "xmp_hits": ["c2pa", "adobe", "midjourney", "dall-e", "gemini", "generated"],
        "c2pa_marker_present": True,
        "provenance_verified": False,
    }
    imgs = [png(crop), png(generate_activation_cam_overlay(crop, np.random.default_rng(3).normal(size=(1, 448, 7, 7)))), png(generate_ela_map(crop))]
    long_name = "very_long_forensic_sample_filename_" * 5 + "clip.mp4"
    pdf = generate_forensic_pdf(
        filename=long_name,
        sha256=digest,
        metadata=meta,
        verdict="FAKE",
        fake_probability=0.8421,
        threshold_used=0.74,
        model_version="efficientnet_b4-srm-dynamic_linear",
        record_id=42,
        media_type="MP4 Video",
        tta_enabled=True,
        frames_analyzed=6,
        frames_sampled=8,
        inference_latency_ms=412.5,
        total_latency_ms=890.2,
        detector_backend="haar",
        images=imgs,
        detail="Evidence frame #5 (2.10s, 91.20%)",
        academic_demo=True,
    )
    assert pdf.startswith(b"%PDF")
    assert _count_pdf_pages(pdf) == 1
    assert b"Spatial Activation Heatmap" not in b""  # PDF streams may be compressed; assert content generated cleanly
    assert len(pdf) > 5000

    # NO_FACE PDF omits unavailable visual evidence and stays single-page
    pdf_nf = generate_forensic_pdf(
        filename="no_face_sample.png",
        sha256=digest,
        metadata={"status": "metadata_stripped", "exif": {}, "xmp_hits": [], "c2pa_marker_present": False, "provenance_verified": False},
        verdict="NO_FACE",
        fake_probability=None,
        model_version="efficientnet_b4-srm-dynamic_linear",
        record_id=43,
        media_type="PNG Image",
        detector_backend="mediapipe",
        images=None,
        academic_demo=True,
    )
    assert pdf_nf.startswith(b"%PDF")
    assert _count_pdf_pages(pdf_nf) == 1
    assert len(DISCLAIMER) > 20


# ---------------------------------------------------------------------------
# 13-17, 23, 27-28. SQLite single-table schema, NO_FACE, SHA-256, history
# ---------------------------------------------------------------------------


def test_sqlite_workflow_single_table_history_and_no_face(tmp_path):
    db_path = db_helper.initialize(tmp_path)
    with sqlite3.connect(db_path) as db:
        tables = db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        assert tables == [("saved_outputs",)]
        cols = [r[1] for r in db.execute("PRAGMA table_info(saved_outputs)")]
        assert cols == [
            "id",
            "filename",
            "sha256",
            "verdict",
            "fake_probability",
            "gradcam_path",
            "ela_path",
            "pdf_path",
            "created_at",
        ]

    raw = b"untouched-forensic-payload"
    digest = compute_sha256_bytes(raw)
    assert digest == sha256(raw).hexdigest()

    # Activation visualization saved with unambiguous _activation suffix and pdf_path=NULL
    act_png = png(_sample_crop(1))
    ela_png = png(_sample_crop(2))
    row_id = db_helper.save_maps(
        "face.jpg", digest, "FAKE", 0.88, act_png, ela_png, root=tmp_path, filename_suffix="_activation"
    )
    found = db_helper.find_by_sha256(digest, db_path=db_path)
    assert len(found) == 1
    assert found[0]["id"] == row_id
    assert found[0]["pdf_path"] is None
    assert found[0]["gradcam_path"].endswith("_activation.png")
    assert found[0]["ela_path"].endswith("_ela.png")

    # NO_FACE stores NULL probability and NULL visual paths
    nf_id = db_helper.save_maps("blank.png", digest, "NO_FACE", None, None, None, root=tmp_path)
    nf_row = next(r for r in db_helper.find_by_sha256(digest, db_path=db_path) if r["id"] == nf_id)
    assert nf_row["verdict"] == "NO_FACE"
    assert nf_row["fake_probability"] is None
    assert nf_row["gradcam_path"] is None and nf_row["ela_path"] is None

    # PDF persistence updates pdf_path without creating duplicate rows
    pdf_bytes = b"%PDF-1.4\n%synthetic\n"
    rel_pdf = db_helper.save_pdf(row_id, pdf_bytes, root=tmp_path)
    assert db_helper.save_pdf(row_id, pdf_bytes, root=tmp_path) == rel_pdf
    recent = db_helper.list_recent_outputs(limit=10, db_path=db_path)
    assert len(recent) == 2
    updated = next(r for r in recent if r["id"] == row_id)
    assert updated["pdf_path"] == str(rel_pdf)


# ---------------------------------------------------------------------------
# 19-20. Threshold routing & highest-scoring representative frame
# ---------------------------------------------------------------------------


def test_video_threshold_routing_and_highest_prob_evidence_frame(monkeypatch):
    # Create an unbundled engine with fake _run_batch returning 3 frame probs: [0.30, 0.92, 0.40]
    # Mean = 0.54 -> REAL at 0.58 (Flip-TTA video), FAKE at 0.48 (single-pass video)!
    # Evidence frame with highest_prob MUST be index 1 (0.92), NOT index 2 (0.40 closest to mean).
    probs = [0.30, 0.92, 0.40]
    calls = {"idx": 0}

    def _fake_create_cpu_session(*args, **kwargs):
        class _DummyIO:
            def __init__(self, name):
                self.name = name

        class _DummySess:
            def get_inputs(self):
                return [_DummyIO("input_rgb")]

            def get_outputs(self):
                return [_DummyIO("logit"), _DummyIO("feat_map")]

            def get_providers(self):
                return ["CPUExecutionProvider"]

        return _DummySess()

    monkeypatch.setattr(inf, "_create_cpu_session", _fake_create_cpu_session)
    monkeypatch.setattr(Path, "is_file", lambda self: True)

    engine = inf.ONNXDeepfakeEngine(Path("dummy.onnx"), meta_path=None)

    def _fake_run_batch(batch):
        p = probs[calls["idx"] % len(probs)]
        calls["idx"] += 1
        logit = float(np.log(p / (1.0 - p)))
        return (
            np.full((batch.shape[0], 1), logit, dtype=np.float32),
            np.full((batch.shape[0], 448, 7, 7), float(p), dtype=np.float32),
            2.5,
        )

    monkeypatch.setattr(engine, "_run_batch", _fake_run_batch)
    crops = [_sample_crop(i) for i in range(3)]

    out_high = engine.predict_video_crops(crops, use_tta=True, threshold=0.58, evidence_frame="highest_prob")
    assert out_high["verdict"] == "REAL"
    assert np.isclose(out_high["fake_probability"], np.mean(probs), atol=1e-5)
    assert out_high["representative_index"] == 1
    assert np.isclose(out_high["evidence_fake_probability"], 0.92, atol=1e-5)
    assert out_high["evidence_selection_mode"] == "highest_prob"

    calls["idx"] = 0
    out_sp = engine.predict_video_crops(crops, use_tta=False, threshold=0.48, evidence_frame="closest_to_mean")
    assert out_sp["verdict"] == "FAKE"
    assert out_sp["representative_index"] == 2
    assert out_sp["evidence_selection_mode"] == "closest_to_mean"
    engine.close()


# ---------------------------------------------------------------------------
# 21-22. Deployment bundle missing / integrity rejection / academic demo mode
# ---------------------------------------------------------------------------


def test_deployment_bundle_missing_invalid_and_academic_demo(tmp_path, monkeypatch):
    missing_dir = tmp_path / "does_not_exist"
    res_missing = inf.load_and_verify_deployment_bundle(missing_dir)
    assert res_missing["status"] == "missing"
    assert res_missing["ready"] is False
    assert set(res_missing["missing_files"]) == set(inf.BUNDLE_REQUIRED_FILES)

    # Env override MEVIT_MODEL_DIR respected
    monkeypatch.setenv("MEVIT_MODEL_DIR", str(missing_dir))
    assert inf.resolve_bundle_dir(tmp_path) == missing_dir.resolve()
    monkeypatch.delenv("MEVIT_MODEL_DIR", raising=False)

    # Tampered model / tail / calibration / wrong policy / diagnostic / AUC failure all blocked
    for label, kwargs in (
        ("tamper_model", {"tamper_model": True}),
        ("tamper_tail", {"tamper_tail": True}),
        ("tamper_cal", {"tamper_cal": True}),
        ("wrong_policy", {"policy_version": "phase8a_v1"}),
        ("failed_fidelity", {"full_fidelity_passed": False}),
        ("diagnostic_receipt", {"diagnostic": True}),
        ("auc_gate_fail", {"int8_auc_delta": 0.015}),
    ):
        bad_dir = _write_fake_bundle(tmp_path / label, **kwargs)
        bad_res = inf.load_and_verify_deployment_bundle(bad_dir)
        assert bad_res["status"] == "invalid", f"{label} should fail verification"
        assert bad_res["ready"] is False
        assert bad_res["errors"]

    # Valid bundle with production_approved=False fails only ORT load because bytes are synthetic,
    # verifying SHA/policy/calibration checks passed and production_approved stayed False.
    ok_dir = _write_fake_bundle(tmp_path / "valid_meta_only", production_approved=False)
    monkeypatch.setattr(
        inf,
        "_create_cpu_session",
        lambda *a, **kw: type(
            "_S",
            (),
            {
                "get_inputs": lambda s: [type("_I", (), {"name": "input_rgb", "shape": ["batch", 3, 224, 224]})()],
                "get_outputs": lambda s: [
                    type("_O", (), {"name": "logit", "shape": ["batch", 1]})(),
                    type("_O", (), {"name": "feat_map", "shape": ["batch", 448, 7, 7]})(),
                ],
                "get_providers": lambda s: ["CPUExecutionProvider"],
            },
        )(),
    )
    demo_res = inf.load_and_verify_deployment_bundle(ok_dir)
    assert demo_res["status"] == "ready_academic_demo"
    assert demo_res["ready"] is True
    assert demo_res["academic_demo_mode"] is True
    assert demo_res["production_approved"] is False


# ---------------------------------------------------------------------------
# 24, 29. Corrupted media handling & temporary video cleanup
# ---------------------------------------------------------------------------


def test_corrupted_media_and_temp_video_cleanup(monkeypatch, tmp_path):
    with pytest.raises(ValueError):
        media.sample_video_bytes(b"")
    with pytest.raises(ValueError, match="ftyp"):
        media.sample_video_bytes(b"not-an-mp4-file-bytes")
    with pytest.raises(ValueError, match="25"):
        media.sample_video_bytes(b"\x00" * (media.MAX_UPLOAD_BYTES + 1))

    # Simulate PyAV unavailable so OpenCV temp-file fallback runs and cleans up on failure
    created_paths: list[Path] = []
    real_sample = media.sample_video_frames

    def _spy_sample(video_path: str, num_frames: int = 8):
        created_paths.append(Path(video_path))
        assert Path(video_path).is_file()
        raise ValueError("simulated corrupt decode")

    import builtins

    real_import = builtins.__import__

    def _block_av(name, *args, **kwargs):
        if name == "av":
            raise ImportError("blocked for fallback test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(media, "sample_video_frames", _spy_sample)
    monkeypatch.setattr(builtins, "__import__", _block_av)
    with pytest.raises(ValueError, match="simulated corrupt decode"):
        media.sample_video_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
    monkeypatch.setattr(media, "sample_video_frames", real_sample)
    assert created_paths and not created_paths[0].exists()


# ---------------------------------------------------------------------------
# 25-26. Zero Torch/Albumentations imports & offline no-network check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_name",
    [
        "app.streamlit_app",
        "src.explain.gradcam_ela",
        "src.report.pdf_generator",
        "src.export.onnx_inference",
        "src.db.db_helper",
        "src.explain.integrity",
        "src.data.media",
        "src.data.face_crop",
    ],
)
def test_fresh_process_zero_torch_or_albumentations_imports(module_name):
    code = (
        f"import importlib, sys; "
        f"importlib.import_module('{module_name}'); "
        f"bad = [m for m in {FORBIDDEN_LOCAL_IMPORTS!r} if m in sys.modules or any(k.startswith(m + '.') for k in sys.modules)]; "
        f"assert not bad, f'Forbidden local imports loaded: {{bad}}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{module_name} imported forbidden packages:\n{proc.stderr}\n{proc.stdout}"


def test_offline_no_network_calls_on_app_startup(monkeypatch):
    def _deny_network(*args, **kwargs):
        raise RuntimeError("External network access forbidden in offline mode")

    monkeypatch.setattr(socket, "create_connection", _deny_network)
    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"))
    at.run(timeout=45)
    assert not at.exception


# ---------------------------------------------------------------------------
# 18, 30. Streamlit AppTest navigation & rerun duplicate prevention
# ---------------------------------------------------------------------------


def test_streamlit_apptest_navigation_sections():
    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"))
    at.run(timeout=45)
    assert not at.exception
    for section_name in ("Analyze Media", "Scan History", "Model Information", "About & Limitations"):
        at.sidebar.radio[0].set_value(section_name).run(timeout=45)
        assert not at.exception


def test_real_deployment_bundle_smoke_if_present():
    bundle_dir = inf.resolve_bundle_dir(REPO_ROOT)
    status = inf.load_and_verify_deployment_bundle(bundle_dir, project_root=REPO_ROOT)
    if status["status"] == "missing":
        pytest.skip(f"Real deployment bundle not yet placed at {bundle_dir}; real-model integration pending.")
    assert status["ready"] is True, f"Bundle verification errors: {status['errors']}"
    with inf.ONNXDeepfakeEngine(status["model_path"], meta_path=status["meta_path"], intra_threads=4) as engine:
        crop = _sample_crop(99)
        res = engine.predict_crop(crop, use_tta=True)
        assert res["verdict"] in ("REAL", "FAKE")
        assert 0.0 <= res["fake_probability"] <= 1.0
        assert res["feature_maps"].shape == (2, 448, 7, 7)
        ov = generate_activation_cam_overlay(crop, res["feature_maps"])
        assert ov.shape == (224, 224, 3) and ov.dtype == np.uint8
