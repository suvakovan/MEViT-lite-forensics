"""Phase 13 FastAPI endpoint & authentication contract tests."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import secrets
import sys

from fastapi.testclient import TestClient
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.api_server import create_api_app
from src.api.config import APISettings
from src.api.key_manager import create_api_key


def _make_png_bytes(w=224, h=224, color=(120, 130, 140)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_settings(tmp_path: Path, *, env_key: str | None = None, bundle_dir: Path | None = None, rpm: int = 100, daily: int = 100) -> APISettings:
    return APISettings(
        env_api_key=env_key,
        api_db_path=tmp_path / "api_keys.db",
        bundle_dir=bundle_dir or (REPO_ROOT / "checkpoints" / "onnx"),
        onnx_path_override=None,
        cpu_threads=2,
        max_upload_mb=25,
        max_video_seconds=30,
        rate_limit_per_minute=rpm,
        unauth_rate_limit_per_minute=100,
        daily_limit=daily,
        max_concurrent_inference=1,
        max_queue_size=4,
        request_timeout_seconds=30,
    )


def test_root_redirect_health_and_offline_docs(tmp_path):
    app = create_api_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        r_root = client.get("/", follow_redirects=False)
        assert r_root.status_code == 307 and r_root.headers["location"] == "/docs"
        r_h = client.get("/v1/health")
        assert r_h.status_code == 200
        body = r_h.json()
        assert body["api_version"] == "1.0.0"
        assert body["execution_provider"] == "CPUExecutionProvider"
        r_docs = client.get("/docs")
        assert r_docs.status_code == 200 and "cdn" not in r_docs.text.lower() and "http://" not in r_docs.text.lower()
        r_redoc = client.get("/redoc")
        assert r_redoc.status_code == 200
        r_oa = client.get("/openapi.json")
        assert r_oa.status_code == 200 and "X-API-Key" in r_oa.text


def test_authentication_failures_and_env_key(tmp_path):
    temp_secret = "cfn_test_" + secrets.token_urlsafe(16)
    app = create_api_app(_make_settings(tmp_path, env_key=temp_secret))
    with TestClient(app) as client:
        # Missing, empty, invalid
        assert client.get("/v1/model").status_code == 401
        assert client.get("/v1/model", headers={"X-API-Key": ""}).status_code == 401
        r_bad = client.get("/v1/model", headers={"X-API-Key": "wrong_key"})
        assert r_bad.status_code == 401 and "wrong_key" not in r_bad.text
        # Query-param key must NOT authenticate
        assert client.get("/v1/model?api_key=" + temp_secret).status_code == 401
        # Valid env key
        r_ok = client.get("/v1/model", headers={"X-API-Key": temp_secret})
        assert r_ok.status_code == 200
        info = r_ok.json()
        assert info["image_thresholds"]["fast"] == pytest.approx(0.88)
        assert info["image_thresholds"]["balanced"] == pytest.approx(0.74)
        assert info["image_thresholds"]["conservative"] is None
        assert info["video_thresholds"]["conservative"] == pytest.approx(0.79)


def test_analyze_no_face_validation_and_conservative_image_rejected(tmp_path):
    cfg = _make_settings(tmp_path)
    k = create_api_key(cfg.api_db_path, label="API Test")
    hdr = {"X-API-Key": k["raw_key"]}
    app = create_api_app(cfg)
    with TestClient(app) as client:
        png_bytes = _make_png_bytes()
        # No-face image returns NO_FACE with null probability
        r_nf = client.post("/v1/analyze?mode=balanced", headers=hdr, files={"file": ("blank.png", png_bytes, "image/png")})
        assert r_nf.status_code == 200
        body = r_nf.json()
        assert body["verdict"] == "NO_FACE" and body["fake_probability"] is None
        assert body["detection_mode"] == "balanced" and body["tta_enabled"] is True

        # Conservative image mode rejected clearly (422)
        r_cons = client.post("/v1/analyze?mode=conservative", headers=hdr, files={"file": ("blank.png", png_bytes, "image/png")})
        assert r_cons.status_code == 422

        # Conflicting mode and use_tta rejected (422)
        r_conf = client.post("/v1/analyze?mode=fast&use_tta=true", headers=hdr, files={"file": ("blank.png", png_bytes, "image/png")})
        assert r_conf.status_code == 422

        # Unsupported extension (415) & corrupted image (400)
        assert client.post("/v1/analyze", headers=hdr, files={"file": ("bad.txt", b"hello", "text/plain")}).status_code == 415
        assert client.post("/v1/analyze", headers=hdr, files={"file": ("bad.jpg", b"not-jpeg", "image/jpeg")}).status_code == 400
        assert client.post("/v1/analyze", headers=hdr, files={"file": ("empty.png", b"", "image/png")}).status_code == 400

        # Usage reflects only authenticated key
        r_u = client.get("/v1/usage", headers=hdr)
        assert r_u.status_code == 200 and r_u.json()["today_requests"] == 1


def test_missing_model_returns_503_while_health_stays_available(tmp_path):
    cfg = _make_settings(tmp_path, bundle_dir=tmp_path / "nonexistent_bundle")
    k = create_api_key(cfg.api_db_path, label="NoModel")
    app = create_api_app(cfg)
    with TestClient(app) as client:
        r_h = client.get("/v1/health")
        assert r_h.status_code == 200 and r_h.json()["status"] == "degraded" and r_h.json()["model_ready"] is False
        assert client.get("/v1/model", headers={"X-API-Key": k["raw_key"]}).status_code == 503
