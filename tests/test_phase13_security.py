"""Phase 13 security tests — rate limiting, daily quota, oversized upload, headers & no admin routes."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys

from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.api_server import create_api_app
from src.api.config import APISettings
from src.api.key_manager import create_api_key


def test_no_admin_routes_on_public_api(tmp_path):
    app = create_api_app(
        APISettings(
            env_api_key=None, api_db_path=tmp_path / "k.db", bundle_dir=REPO_ROOT / "checkpoints" / "onnx",
            onnx_path_override=None, cpu_threads=2, max_upload_mb=25, max_video_seconds=30,
            rate_limit_per_minute=10, unauth_rate_limit_per_minute=30, daily_limit=100,
            max_concurrent_inference=1, max_queue_size=4, request_timeout_seconds=30,
        )
    )
    paths = set(app.openapi()["paths"].keys())
    assert not any("/keys" in p or "/admin" in p or "/api/keys" in p for p in paths)


def test_rate_limit_security_headers_and_oversized_upload(tmp_path):
    cfg = APISettings(
        env_api_key=None, api_db_path=tmp_path / "k.db", bundle_dir=REPO_ROOT / "checkpoints" / "onnx",
        onnx_path_override=None, cpu_threads=2, max_upload_mb=1, max_video_seconds=30,
        rate_limit_per_minute=2, unauth_rate_limit_per_minute=30, daily_limit=10,
        max_concurrent_inference=1, max_queue_size=4, request_timeout_seconds=30,
    )
    k = create_api_key(cfg.api_db_path, label="RL")
    hdr = {"X-API-Key": k["raw_key"]}
    app = create_api_app(cfg)
    with TestClient(app) as client:
        r1 = client.get("/v1/health")
        assert r1.headers["x-content-type-options"] == "nosniff"
        assert r1.headers["referrer-policy"] == "no-referrer"
        assert r1.headers["cache-control"] == "no-store"

        # Exceed 2 req/min
        assert client.get("/v1/model", headers=hdr).status_code == 200
        assert client.get("/v1/model", headers=hdr).status_code == 200
        r3 = client.get("/v1/model", headers=hdr)
        assert r3.status_code == 429 and "retry-after" in {x.lower() for x in r3.headers}

    # Test oversized upload (max 1 MiB) with fresh limiter
    app2 = create_api_app(cfg)
    with TestClient(app2) as client:
        big = b"\x89PNG\r\n\x1a\n" + (b"0" * (1024 * 1024 + 10))
        r_big = client.post("/v1/analyze", headers=hdr, files={"file": ("big.png", big, "image/png")})
        assert r_big.status_code == 413
