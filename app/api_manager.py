"""ConvFormer-Nano Local Developer Console & Key Management Server (127.0.0.1:8001).

Strictly separated from the public inference API (app/api_server.py).
Loopback-only binding, HttpOnly + SameSite=Strict session cookie, CSRF token
protection for state-changing requests, Host/Origin validation, zero CDN deps,
zero permanent secrets embedded in HTML or URLs.
"""

from __future__ import annotations

import hmac
from pathlib import Path
import secrets
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import httpx
from pydantic import BaseModel, Field
import uvicorn

from desktop import PRODUCT_NAME, PRODUCT_VERSION
from src.api import API_VERSION
from src.api.config import APISettings, REPO_ROOT, load_api_settings
from src.api.key_manager import (
    create_api_key,
    get_aggregate_usage_summary,
    list_api_keys,
    revoke_api_key,
    rotate_api_key,
)

DASHBOARD_DIR = REPO_ROOT / "api_dashboard"
SESSION_COOKIE = "cfn_mgr_session"
CSRF_HEADER = "X-CSRF-Token"
ALLOWED_HOSTS = {"127.0.0.1", "localhost"}


class CreateKeyPayload(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    daily_limit: int = Field(default=100, ge=1, le=100_000)
    expires_at: str | None = None


def create_manager_app(
    settings: APISettings | None = None,
    *,
    bootstrap_token: str | None = None,
) -> FastAPI:
    cfg = settings or load_api_settings()
    app = FastAPI(title="ConvFormer-Nano Developer Console", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = cfg
    app.state.session_secret = secrets.token_urlsafe(32)
    app.state.csrf_token = secrets.token_urlsafe(24)
    app.state.bootstrap_token = bootstrap_token or secrets.token_urlsafe(24)

    def _check_host_origin(request: Request) -> None:
        host_hdr = (request.headers.get("host") or "").split(":", 1)[0].strip().lower()
        if host_hdr and host_hdr not in ALLOWED_HOSTS:
            raise PermissionError("Loopback host required")
        origin = request.headers.get("origin")
        if origin:
            origin_host = origin.split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0].strip().lower()
            if origin_host not in ALLOWED_HOSTS:
                raise PermissionError("Loopback origin required")

    def require_session(request: Request) -> None:
        _check_host_origin(request)
        tok = request.cookies.get(SESSION_COOKIE, "")
        if not tok or not hmac.compare_digest(tok, app.state.session_secret):
            raise PermissionError("Invalid local management session")

    def require_csrf(request: Request) -> None:
        require_session(request)
        tok = request.headers.get(CSRF_HEADER, "")
        if not tok or not hmac.compare_digest(tok, app.state.csrf_token):
            raise PermissionError("Missing or invalid CSRF token")

    @app.middleware("http")
    async def mgmt_headers(request: Request, call_next):
        try:
            _check_host_origin(request)
        except PermissionError:
            return JSONResponse(status_code=403, content={"success": False, "error": "Loopback access only."})
        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.exception_handler(PermissionError)
    async def handle_perm(_req: Request, exc: PermissionError):
        return JSONResponse(status_code=403, content={"success": False, "error": str(exc)})

    @app.get("/api/session")
    def issue_local_session(request: Request, response: Response):
        """Establish loopback-only HttpOnly SameSite=Strict session & return CSRF token."""
        _check_host_origin(request)
        response.set_cookie(
            key=SESSION_COOKIE,
            value=app.state.session_secret,
            httponly=True,
            samesite="strict",
            path="/",
        )
        return {
            "ok": True,
            "csrf_token": app.state.csrf_token,
            "api_url": f"http://127.0.0.1:{cfg.api_port}",
            "product": PRODUCT_NAME,
            "desktop_version": PRODUCT_VERSION,
            "api_version": API_VERSION,
        }

    @app.get("/api/overview")
    def overview(request: Request):
        try:
            require_session(request)
        except PermissionError:
            return JSONResponse(status_code=403, content={"success": False, "error": "Session required"})
        usage = get_aggregate_usage_summary(cfg.api_db_path)
        api_health: dict[str, Any] = {"status": "offline", "model_ready": False}
        try:
            r = httpx.get(f"http://127.0.0.1:{cfg.api_port}/v1/health", timeout=1.5)
            if r.status_code == 200:
                api_health = r.json()
        except Exception:
            pass
        return {
            "product": PRODUCT_NAME,
            "desktop_version": PRODUCT_VERSION,
            "api_version": API_VERSION,
            "api_address": f"http://127.0.0.1:{cfg.api_port}",
            "execution_provider": "CPUExecutionProvider",
            "max_upload_mb": cfg.max_upload_mb,
            "rate_limit_per_minute": cfg.rate_limit_per_minute,
            "daily_limit_default": cfg.daily_limit,
            "health": api_health,
            "usage": usage,
        }

    @app.get("/api/keys")
    def keys_list(request: Request):
        require_session(request)
        return {"keys": list_api_keys(cfg.api_db_path)}

    @app.post("/api/keys")
    def keys_create(body: CreateKeyPayload, request: Request):
        require_csrf(request)
        try:
            created = create_api_key(
                cfg.api_db_path,
                label=body.label,
                daily_limit=body.daily_limit,
                expires_at=body.expires_at,
            )
            return {"key": created}
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"success": False, "error": str(exc)})

    @app.post("/api/keys/{key_id}/revoke")
    def keys_revoke(key_id: int, request: Request):
        require_csrf(request)
        ok = revoke_api_key(cfg.api_db_path, key_id)
        if not ok:
            return JSONResponse(status_code=404, content={"success": False, "error": "Key not found or already revoked."})
        return {"ok": True}

    @app.post("/api/keys/{key_id}/rotate")
    def keys_rotate(key_id: int, request: Request):
        require_csrf(request)
        new_key = rotate_api_key(cfg.api_db_path, key_id)
        if new_key is None:
            return JSONResponse(status_code=404, content={"success": False, "error": "Key not found."})
        return {"key": new_key}

    @app.post("/api/playground/analyze")
    async def playground_analyze(
        request: Request,
        file: UploadFile = File(...),
        mode: str = Form("balanced"),
        api_key: str = Form(""),
    ):
        """Loopback-only CSRF-protected proxy so Playground works without widening API CORS."""
        require_csrf(request)
        key = api_key.strip()
        if not key:
            return JSONResponse(status_code=401, content={"success": False, "error": {"code": "UNAUTHORIZED", "message": "Enter an API key."}})
        raw = await file.read()
        try:
            async with httpx.AsyncClient(timeout=90.0) as client:
                resp = await client.post(
                    f"http://127.0.0.1:{cfg.api_port}/v1/analyze",
                    params={"mode": mode},
                    headers={"X-API-Key": key},
                    files={"file": (file.filename or "upload", raw, file.content_type or "application/octet-stream")},
                )
            return Response(content=resp.content, status_code=resp.status_code, media_type="application/json")
        except Exception:
            return JSONResponse(status_code=503, content={"success": False, "error": {"code": "API_OFFLINE", "message": "Local inference API is not reachable on 127.0.0.1:8000."}})

    @app.get("/assets/logo.png")
    def lynx_logo():
        logo = REPO_ROOT / "desktop" / "assets" / "logo.png"
        if logo.is_file():
            return FileResponse(str(logo), media_type="image/png")
        return JSONResponse(status_code=404, content={"error": "logo missing"})

    @app.get("/")
    def index():
        return FileResponse(str(DASHBOARD_DIR / "index.html"), media_type="text/html")

    if DASHBOARD_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR)), name="static")
    return app


app = create_manager_app()


def main() -> None:
    cfg = load_api_settings()
    uvicorn.run(
        create_manager_app(cfg),
        host="127.0.0.1",
        port=cfg.dashboard_port,
        workers=1,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
