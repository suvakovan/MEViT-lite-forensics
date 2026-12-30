"""Phase 13 Developer Console tests — session, CSRF, key create/revoke/rotate & offline assets."""

from __future__ import annotations

from pathlib import Path
import sys

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.api_manager import create_manager_app
from src.api.config import APISettings


def test_dashboard_session_csrf_key_lifecycle_and_offline_assets(tmp_path):
    cfg = APISettings(
        env_api_key=None, api_db_path=tmp_path / "api_keys.db", bundle_dir=REPO_ROOT / "checkpoints" / "onnx",
        onnx_path_override=None, cpu_threads=2, max_upload_mb=25, max_video_seconds=30,
        rate_limit_per_minute=10, unauth_rate_limit_per_minute=30, daily_limit=100,
        max_concurrent_inference=1, max_queue_size=4, request_timeout_seconds=30,
    )
    app = create_manager_app(cfg)
    with TestClient(app, base_url="http://127.0.0.1:8001") as client:
        # Index loads offline with zero CDN links
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "fonts.googleapis" not in r_idx.text and "cdn." not in r_idx.text
        # Unauthenticated session denied
        assert client.get("/api/keys").status_code == 403
        # Bootstrap session cookie + CSRF token
        r_sess = client.get("/api/session")
        assert r_sess.status_code == 200
        csrf = r_sess.json()["csrf_token"]
        # Missing CSRF rejected on state-changing POST
        assert client.post("/api/keys", json={"label": "NoCSRF"}).status_code == 403
        # Valid create
        r_ck = client.post("/api/keys", headers={"X-CSRF-Token": csrf}, json={"label": "DashKey", "daily_limit": 42})
        assert r_ck.status_code == 200
        created = r_ck.json()["key"]
        assert created["raw_key"].startswith("cfn_live_")
        # List NEVER exposes raw_key or key_hash
        r_list = client.get("/api/keys")
        assert r_list.status_code == 200
        listed = r_list.json()["keys"][0]
        assert "raw_key" not in listed and "key_hash" not in listed
        # Rotate & revoke
        r_rot = client.post(f"/api/keys/{created['id']}/rotate", headers={"X-CSRF-Token": csrf})
        assert r_rot.status_code == 200
        new_id = r_rot.json()["key"]["id"]
        r_rev = client.post(f"/api/keys/{new_id}/revoke", headers={"X-CSRF-Token": csrf})
        assert r_rev.status_code == 200
        # Host header spoofing rejected
        assert client.get("/api/keys", headers={"Host": "evil.example.com"}).status_code == 403
