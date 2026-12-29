"""Phase 10 final offline system acceptance test suite (Sections A–J).

Executes cleanly in the Torch-free CPU environment (%LOCALAPPDATA%\\MEViT-Phase9-CPU)
using isolated temporary directories/databases without altering real scan history.
"""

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
from PIL import Image, ImageOps
import pytest
from streamlit.testing.v1 import AppTest

from src.data import face_crop, media
from src.data.augmentations import preprocess_for_onnx, preprocess_tta_pair_for_onnx
from src.db import db_helper
from src.explain.gradcam_ela import (
    generate_activation_cam_overlay,
    generate_ela_map,
    png,
    png_bytes_to_data_uri,
    validate_png_bytes,
)
from src.explain.integrity import compute_sha256_bytes, inspect_metadata
from src.explain.verdict import evaluate_score_presentation
from src.export import onnx_inference as inf
from src.report.pdf_generator import generate_forensic_pdf

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_LOCAL_IMPORTS = ("torch", "torchvision", "timm", "albumentations", "transformers", "tensorflow")


def _crop(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (224, 224, 3), dtype=np.uint8)


def _img_bytes(arr: np.ndarray, fmt: str = "PNG", mode: str | None = None, exif: Image.Exif | None = None) -> bytes:
    im = Image.fromarray(arr)
    if mode is not None:
        im = im.convert(mode)
    buf = BytesIO()
    kwargs = {"exif": exif} if exif is not None else {}
    im.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# A. Application startup & offline config checks
# ---------------------------------------------------------------------------


def test_a_streamlit_config_offline_and_localhost():
    cfg = (REPO_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'address = "127.0.0.1"' in cfg
    assert "maxUploadSize = 25" in cfg
    assert "enableStaticServing = false" in cfg
    assert "gatherUsageStats = false" in cfg


def test_a_no_external_cdn_or_fonts_in_app_source():
    src = (REPO_ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert "https://" not in src and "http://" not in src
    assert "fonts.googleapis.com" not in src


def test_a_apptest_offline_startup(monkeypatch):
    def _block(*args, **kwargs):
        raise RuntimeError("External network forbidden")

    monkeypatch.setattr(socket, "create_connection", _block)
    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"))
    at.run(timeout=45)
    assert not at.exception


# ---------------------------------------------------------------------------
# B. Runtime dependency isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_name",
    [
        "app.streamlit_app",
        "src.export.onnx_inference",
        "src.explain.gradcam_ela",
        "src.explain.verdict",
        "src.report.pdf_generator",
        "src.db.db_helper",
    ],
)
def test_b_no_forbidden_imports_in_clean_subprocess(module_name):
    code = (
        f"import importlib, sys; "
        f"importlib.import_module('{module_name}'); "
        f"bad = [m for m in {FORBIDDEN_LOCAL_IMPORTS!r} if m in sys.modules or any(k.startswith(m + '.') for k in sys.modules)]; "
        f"assert not bad, f'Forbidden imports: {{bad}}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_b_real_bundle_cpu_only_provider():
    status = inf.load_and_verify_deployment_bundle(inf.resolve_bundle_dir(REPO_ROOT), project_root=REPO_ROOT)
    if status["status"] == "missing":
        pytest.skip("Real bundle not installed at checkpoints/onnx/")
    assert status["ready"] is True, status["errors"]
    assert status["io_info"]["providers"] == ["CPUExecutionProvider"]
    assert status["hashes"]["int8_onnx_sha256"] == "49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240"


# ---------------------------------------------------------------------------
# C. Image upload acceptance (formats, modes, EXIF, corrupt, oversized)
# ---------------------------------------------------------------------------


def test_c_image_formats_modes_and_exif():
    from app import streamlit_app as ui

    arr = _crop(1)
    for ext, fmt in (("jpg", "JPEG"), ("jpeg", "JPEG"), ("png", "PNG"), ("webp", "WEBP")):
        raw = _img_bytes(arr, fmt=fmt)
        ok, res = ui._validate_upload_bytes(raw, f"sample.{ext}")
        assert ok and res == ext
        decoded = ui._decode_image_bytes(raw)
        assert decoded.shape == (224, 224, 3) and decoded.dtype == np.uint8

    # Grayscale & RGBA converted safely to RGB
    for mode in ("L", "RGBA"):
        decoded = ui._decode_image_bytes(_img_bytes(arr, fmt="PNG", mode=mode))
        assert decoded.shape == (224, 224, 3) and decoded.dtype == np.uint8

    # EXIF orientation applied (orientation=6 rotates 90 deg)
    exif = Image.Exif()
    exif[274] = 6
    rect = np.zeros((100, 200, 3), dtype=np.uint8)
    raw_exif = _img_bytes(rect, fmt="JPEG", exif=exif)
    decoded_exif = ui._decode_image_bytes(raw_exif)
    assert decoded_exif.shape == (200, 100, 3)

    # Empty, unsupported, oversized, renamed corrupt, excessive dims
    assert ui._validate_upload_bytes(b"", "a.png")[0] is False
    assert ui._validate_upload_bytes(b"123", "a.bmp")[0] is False
    assert ui._validate_upload_bytes(b"x" * media.MAX_UPLOAD_BYTES, "a.png")[0] is True  # exact boundary
    assert ui._validate_upload_bytes(b"x" * (media.MAX_UPLOAD_BYTES + 1), "a.png")[0] is False
    with pytest.raises(Exception):
        ui._decode_image_bytes(b"not-really-a-jpeg")


# ---------------------------------------------------------------------------
# D. Face preprocessing (1.3x expansion, boundary clamping, NO_FACE)
# ---------------------------------------------------------------------------


def test_d_face_crop_expansion_clamping_and_no_face():
    assert face_crop.expand_and_clamp_bbox(50, 50, 150, 150, 200, 200, 1.3) == (35, 35, 165, 165)
    assert face_crop.expand_and_clamp_bbox(0, 0, 20, 20, 100, 100, 1.3) == (0, 0, 23, 23)
    assert face_crop.expand_and_clamp_bbox(80, 80, 100, 100, 100, 100, 1.3) == (77, 77, 100, 100)
    with pytest.raises(ValueError):
        face_crop.expand_and_clamp_bbox(300, 300, 350, 350, 200, 200, 1.3)

    blank = np.zeros((224, 224, 3), dtype=np.uint8)
    with face_crop.FaceCropper(backend="haar") as fc:
        res = fc.crop_face(blank, scale=1.3, out_size=224)
    assert res["face_detected"] is False and res["crop_rgb"] is None and res["confidence"] == 0.0


# ---------------------------------------------------------------------------
# E. ONNX inference (real bundle single-pass, Flip-TTA, dynamic batch, determinism)
# ---------------------------------------------------------------------------


def test_e_real_onnx_inference_contract():
    status = inf.load_and_verify_deployment_bundle(inf.resolve_bundle_dir(REPO_ROOT), project_root=REPO_ROOT)
    if status["status"] == "missing":
        pytest.skip("Real bundle not installed at checkpoints/onnx/")
    crop = _crop(17)
    x1 = preprocess_for_onnx(crop)
    x2 = preprocess_tta_pair_for_onnx(crop)
    assert x1.shape == (1, 3, 224, 224) and float(x1.min()) >= 0.0 and float(x1.max()) <= 1.0
    assert x2.shape == (2, 3, 224, 224)

    with inf.ONNXDeepfakeEngine(status["model_path"], meta_path=status["meta_path"], intra_threads=4) as engine:
        r_sp = engine.predict_crop(crop, use_tta=False)
        r_tta1 = engine.predict_crop(crop, use_tta=True)
        r_tta2 = engine.predict_crop(crop, use_tta=True)
        assert r_sp["threshold_used"] == pytest.approx(0.88)
        assert r_tta1["threshold_used"] == pytest.approx(0.74)
        assert r_sp["feature_maps"].shape == (1, 448, 7, 7)
        assert r_tta1["feature_maps"].shape == (2, 448, 7, 7)
        assert np.isclose(r_tta1["fake_probability"], r_tta2["fake_probability"], atol=1e-6)
        assert r_tta1["verdict"] == ("FAKE" if r_tta1["fake_probability"] >= 0.74 else "REAL")
        # Verify Flip-TTA uses mean(sigmoid(orig), sigmoid(flip))
        raw_logits = engine.session.run(["logit"], {engine.input_name: x2})[0][:, 0]
        expected = float(np.mean(inf.stable_sigmoid(raw_logits)))
        assert np.isclose(r_tta1["fake_probability"], expected, atol=1e-6)


# ---------------------------------------------------------------------------
# F. Video analysis (sampling <= 8, short clips, ordering, corrupt, cleanup)
# ---------------------------------------------------------------------------


def test_f_video_sampling_short_clips_and_cleanup():
    import av

    def _make_mp4(n_frames: int) -> bytes:
        buf = BytesIO()
        with av.open(buf, "w", format="mp4") as c:
            s = c.add_stream("mpeg4", rate=10)
            s.width = s.height = 64
            s.pix_fmt = "yuv420p"
            for i in range(n_frames):
                c.mux(s.encode(av.VideoFrame.from_ndarray(np.full((64, 64, 3), min(255, i * 20), np.uint8), format="rgb24")))
            c.mux(s.encode())
        return buf.getvalue()

    res_long = media.sample_video_bytes(_make_mp4(12), num_frames=8)
    assert len(res_long["frames"]) == 8
    idxs = [r["frame_index"] for r in res_long["frames"]]
    assert idxs == sorted(idxs) and idxs[0] == 0 and idxs[-1] == 11

    res_short = media.sample_video_bytes(_make_mp4(3), num_frames=8)
    assert len(res_short["frames"]) == 3

    with pytest.raises(ValueError):
        media.sample_video_bytes(b"corrupt-not-mp4")


# ---------------------------------------------------------------------------
# G. Metadata and integrity
# ---------------------------------------------------------------------------


def test_g_sha256_and_metadata_safety():
    a = _img_bytes(_crop(3), fmt="PNG")
    b = _img_bytes(_crop(4), fmt="PNG")
    assert compute_sha256_bytes(a) == compute_sha256_bytes(a)
    assert compute_sha256_bytes(a) != compute_sha256_bytes(b)
    meta = inspect_metadata(a, filename="<script>alert(1)</script>.png")
    assert meta["status"] == "metadata_stripped"
    assert meta["provenance_verified"] is False


# ---------------------------------------------------------------------------
# H. Explainability (Spatial Activation Heatmap + ELA + data URI)
# ---------------------------------------------------------------------------


def test_h_explainability_alignment_zero_map_and_ela():
    crop = _crop(22)
    fmap = np.zeros((448, 7, 7), dtype=np.float32)
    fmap[:, :, :2] = 4.0
    tta_fmap = np.stack([fmap, fmap[:, :, ::-1]], axis=0)
    ov1 = generate_activation_cam_overlay(crop, fmap[None])
    ov2 = generate_activation_cam_overlay(crop, tta_fmap)
    np.testing.assert_array_equal(ov1, ov2)
    np.testing.assert_array_equal(generate_activation_cam_overlay(crop, np.zeros((1, 448, 7, 7), np.float32)), crop)
    ela_out = generate_ela_map(crop, jpeg_quality=90, out_size=224)
    assert ela_out.shape == (224, 224, 3) and ela_out.dtype == np.uint8
    for arr in (crop, ov1, ela_out):
        raw_png, w, h = validate_png_bytes(png(arr), expected_size=(224, 224))
        assert (w, h) == (224, 224)
        assert png_bytes_to_data_uri(raw_png).startswith("data:image/png;base64,")


# ---------------------------------------------------------------------------
# I. SQLite single-table schema & integrity
# ---------------------------------------------------------------------------


def test_i_sqlite_schema_no_face_and_deferred_pdf(tmp_path):
    db_path = db_helper.initialize(tmp_path)
    with sqlite3.connect(db_path) as db:
        tables = db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
        assert tables == [("saved_outputs",)]

    d = sha256(b"payload").hexdigest()
    nf_id = db_helper.save_maps("blank.png", d, "NO_FACE", None, None, None, root=tmp_path)
    rows = db_helper.find_by_sha256(d, db_path=db_path)
    assert rows[0]["id"] == nf_id and rows[0]["fake_probability"] is None and rows[0]["pdf_path"] is None

    pdf_rel = db_helper.save_pdf(nf_id, b"%PDF-1.4\n", root=tmp_path, preferred_filename="MEViT_Report_Scan_001.pdf")
    assert pdf_rel.name == "MEViT_Report_Scan_001.pdf"
    assert db_helper.list_recent_outputs(10, db_path=db_path)[0]["pdf_path"] == str(pdf_rel)


# ---------------------------------------------------------------------------
# J. PDF reporting (signature, single page, review band, NO_FACE, long fields)
# ---------------------------------------------------------------------------


def test_j_pdf_single_page_review_band_and_no_face():
    crop = _crop(31)
    imgs = [png(crop), png(generate_activation_cam_overlay(crop, np.ones((1, 448, 7, 7), np.float32))), png(generate_ela_map(crop))]
    d = sha256(b"pdf").hexdigest()
    pres = evaluate_score_presentation(0.709, 0.74)
    assert pres["display_status"] == "REVIEW RECOMMENDED"

    pdf_ok = generate_forensic_pdf(
        filename="long_" * 30 + "sample.jpg",
        sha256=d,
        metadata={"status": "metadata_stripped", "exif": {"Make": "M" * 80}, "xmp_hits": ["c2pa", "adobe"], "c2pa_marker_present": True, "provenance_verified": False},
        verdict="REAL",
        fake_probability=0.709,
        threshold_used=0.74,
        model_version="efficientnet_b4-srm-dynamic_linear",
        record_id=4,
        images=imgs,
    )
    assert pdf_ok.startswith(b"%PDF")
    assert len(re.findall(rb"/Type\s*/Page\b(?!s)", pdf_ok)) == 1

    pdf_nf = generate_forensic_pdf(
        filename="blank.png",
        sha256=d,
        metadata={"status": "metadata_stripped", "exif": {}, "xmp_hits": []},
        verdict="NO_FACE",
        fake_probability=None,
        record_id=5,
        images=None,
    )
    assert pdf_nf.startswith(b"%PDF")
    assert len(re.findall(rb"/Type\s*/Page\b(?!s)", pdf_nf)) == 1
