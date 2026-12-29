from io import BytesIO
import sqlite3
import av
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from src.data.face_crop import bounds, crop_face, detector
from src.data.media import frames
from src.db.db_helper import save_maps, save_pdf
from src.explain.gradcam_ela import png, gradcam, ela
from src.explain.integrity import inspect_bytes
from src.report.pdf_generator import report


def test_bounds():
    assert bounds(200, 200, (50, 50, 100, 100)) == (35, 35, 165, 165)
    assert bounds(200, 200, (0, 0, 100, 100)) == (0, 0, 115, 115)
    assert bounds(200, 200, (300, 300, 10, 12)) is None


def test_blank():
    raw = png(np.zeros((224, 224, 3), np.uint8))
    with detector() as d:
        assert crop_face(next(frames(raw, False)), d) is None
    with pytest.raises(ValueError):
        list(frames(b"", False))


def test_video():
    output = BytesIO()
    with av.open(output, "w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        for n in range(10):
            frame = av.VideoFrame.from_ndarray(
                np.full((64, 64, 3), 20 * n, np.uint8), format="rgb24"
            )
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    samples = list(frames(output.getvalue(), True))
    assert len(samples) == 8 and samples[0].mean() < 5 and samples[-1].mean() > 170


def test_metadata():
    from PIL import Image
    from hashlib import sha256

    stream = BytesIO()
    exif = Image.Exif()
    for k, v in [
        (271, "Example"),
        (272, "A"),
        (305, "Editor"),
        (36867, "2026:12:27 10:00:00"),
    ]:
        exif[k] = v
    Image.new("RGB", (64, 64)).save(stream, "JPEG", exif=exif)
    raw = stream.getvalue() + b" C2PA adobe MiDJourney DALL-E GEMINI GENERATED"
    digest, meta = inspect_bytes(raw)
    assert digest == sha256(raw).hexdigest()
    assert meta["status"] == "c2pa_ai_detected" and len(meta["exif"]) == 4
    assert meta["ai_marker_present"] and not meta["provenance_verified"]
    assert len(meta["keywords"]) == 6 and "unverified" in meta["c2pa"]
    assert (
        inspect_bytes(png(np.zeros((20, 20, 3), np.uint8)))[1]["status"]
        == "metadata_stripped"
    )
    assert inspect_bytes(b"broken")[1]["status"] == "metadata_unavailable"


def test_report(tmp_path):
    rgb = np.zeros((224, 224, 3), np.uint8)
    digest, meta = inspect_bytes(png(rgb))
    images = [png(rgb), png(rgb), png(ela(rgb))]
    key = save_maps("face.png", digest, "REAL", 0.1, *images[1:], tmp_path)
    other = save_maps("two.png", digest, "REAL", 0.1, *images[1:], tmp_path)
    with sqlite3.connect(tmp_path / "data/local_outputs.db") as db:
        query = "SELECT gradcam_path,ela_path,pdf_path FROM saved_outputs WHERE id=?"
        paths = db.execute(query, (key,)).fetchone()
        assert paths[2] is None and not list((tmp_path / "outputs/pdf").iterdir())
        assert [(tmp_path / x).read_bytes() for x in paths[:2]] == images[1:]
        pdf = report("input.png", digest, meta, "REAL", 0.9, images, "Test")
        assert pdf.startswith(b"%PDF")
        out = save_pdf(key, pdf, tmp_path)
        assert save_pdf(key, pdf, tmp_path) == out
        assert (tmp_path / out).read_bytes() == pdf
        assert db.execute(query, (key,)).fetchone()[2] == str(out)
        assert db.execute(query, (other,)).fetchone()[2] is None
        assert db.execute("SELECT count(*) FROM saved_outputs").fetchone()[0] == 2
        with pytest.raises(LookupError):
            save_pdf(9000, pdf, tmp_path)
        assert len(list((tmp_path / "outputs/pdf").iterdir())) == 1
        with pytest.raises(sqlite3.IntegrityError):
            save_maps("bad", digest, "bad", 0.1, *images[1:], tmp_path)
        assert len(list((tmp_path / "outputs/ela").iterdir())) == 2


def test_cam():
    import torch

    def tail(x, features):
        return (features[:, 0].mean((1, 2))[:, None],)

    x = np.zeros((1, 3, 224, 224), np.float32)
    fmap = np.ones((1, 2, 7, 7), np.float32)
    rgb = np.zeros((224, 224, 3), np.uint8)
    assert gradcam(rgb, x, fmap, tail, True).any()
    assert not gradcam(rgb, x, fmap, tail, False).any()


def test_ui():
    assert not AppTest.from_file("app/streamlit_app.py").run(timeout=45).exception


def test_app_two_steps(monkeypatch, tmp_path):
    from app import streamlit_app as ui
    from unittest.mock import MagicMock

    class State(dict):
        __setattr__ = dict.__setitem__
        __getattr__ = dict.__getitem__

    api = MagicMock()
    api.session_state = State()
    api.radio.return_value = "Analyze Media"
    api.toggle.return_value = True
    api.selectbox.return_value = "auto"

    def _columns(spec):
        n = spec if isinstance(spec, int) else len(spec)
        return [MagicMock() for _ in range(n)]

    api.columns.side_effect = _columns
    # First call: Analyze Media clicked (True); sidebar Clear button is False
    api.button.side_effect = lambda label, *a, **kw: label == "Analyze Media"
    file = api.file_uploader.return_value
    file.name = "a.png"
    image = png(np.zeros((224, 224, 3), np.uint8))
    file.getvalue.return_value = image

    monkeypatch.setattr(ui, "st", api)
    monkeypatch.setattr(ui, "ROOT", tmp_path)
    monkeypatch.setattr(
        ui,
        "_load_bundle_status",
        lambda: {
            "bundle_dir": str(tmp_path / "checkpoints/onnx"),
            "status": "ready_academic_demo",
            "ready": True,
            "academic_demo_mode": True,
            "production_approved": False,
            "missing_files": [],
            "errors": [],
            "warnings": [],
            "metadata": {"model_version": "test-v1", "architecture": {"backbone": "efficientnet_b4"}, "quantization": {"mode": "dynamic_linear"}},
            "validated_receipt": {},
            "calibrated_thresholds": {
                "tta_enabled": True,
                "single_pass": {"image": 0.88, "video": 0.48},
                "flip_tta": {"image": 0.74, "video": 0.58},
            },
            "hashes": {"int8_onnx_sha256": "0" * 64},
            "io_info": {"providers": ["CPUExecutionProvider"]},
        },
    )

    calls = {"count": 0}

    def _fake_run_analysis(**kw):
        calls["count"] += 1
        row_id = save_maps(
            kw["filename"], kw["sha256_hex"], "FAKE", 0.82, image, image, root=tmp_path, filename_suffix="_activation"
        )
        return {
            "status": "ok",
            "verdict": "FAKE",
            "fake_probability": 0.82,
            "threshold_used": 0.74,
            "model_version": "test-v1",
            "tta_enabled": True,
            "media_type": "PNG Image",
            "is_video": False,
            "frames_sampled": 1,
            "frames_analyzed": 1,
            "inference_latency_ms": 12.0,
            "total_latency_ms": 25.0,
            "detector_backend": "haar",
            "detector_fallback_reason": None,
            "row_id": row_id,
            "images": (image, image, image),
            "frame_results": [],
            "evidence_frame": {"frame_index": 0, "timestamp_sec": None, "fake_probability": 0.82, "selection_mode": "single_image"},
            "sha256": kw["sha256_hex"],
            "metadata": kw["metadata"],
            "filename": kw["filename"],
        }

    monkeypatch.setattr(ui, "_run_analysis", _fake_run_analysis)
    monkeypatch.setattr(ui, "save_pdf", lambda *a, **kw: save_pdf(*a, root=tmp_path))

    # First run clicks Analyze Media -> inserts 1 row with pdf_path=NULL
    ui.main()
    assert calls["count"] == 1
    # Second rerun WITHOUT clicking Analyze Media -> must NOT re-run or duplicate row
    api.button.side_effect = lambda label, *a, **kw: False
    ui.main()
    assert calls["count"] == 1

    with sqlite3.connect(tmp_path / "data/local_outputs.db") as db:
        assert db.execute("SELECT pdf_path FROM saved_outputs").fetchall() == [(None,)]
        dl_kwargs = api.download_button.call_args.kwargs
        dl_kwargs["on_click"](*dl_kwargs["args"])
        ui.main()
        rows = db.execute("SELECT pdf_path FROM saved_outputs").fetchall()
        assert len(rows) == 1 and (tmp_path / rows[0][0]).read_bytes().startswith(b"%PDF")


def test_only_saved_outputs(tmp_path):
    from src.db.db_helper import initialize
    path = initialize(tmp_path)
    initialize(tmp_path)
    with sqlite3.connect(path) as db:
        tables = db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
        assert tables == [("saved_outputs",)]
        assert [r[1] for r in db.execute("PRAGMA table_info(saved_outputs)")] == [
            "id","filename","sha256","verdict","fake_probability","gradcam_path",
            "ela_path","pdf_path","created_at"]
