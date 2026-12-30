"""Header-only X-API-Key authentication dependency (zero query-param or log leaks)."""

from __future__ import annotations

import hmac
from typing import Any

from fastapi import Depends, Request
from fastapi.security import APIKeyHeader

from src.api.errors import APIError
from src.api.key_manager import ENV_KEY_ID, verify_api_key

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="API key issued via local Developer Console or CFN_API_KEY.")

UNAUTH_MSG = "A valid API key is required."


def require_api_key(
    request: Request,
    raw_key: str | None = Depends(api_key_header),
) -> dict[str, Any]:
    settings = request.app.state.settings
    # Unauthenticated request rate limit protects CPU/SQLite against brute force
    client_ip = request.client.host if request.client else "unknown"
    supplied = (raw_key or "").strip()
    if not supplied:
        ok, retry = request.app.state.unauth_limiter.check(client_ip)
        if not ok:
            raise APIError(429, "RATE_LIMITED", "Too many authentication attempts.", headers={"Retry-After": str(retry)})
        raise APIError(401, "UNAUTHORIZED", UNAUTH_MSG)

    # Method 1: Environment secret CFN_API_KEY (constant-time)
    if settings.env_api_key:
        if hmac.compare_digest(supplied.encode("utf-8"), settings.env_api_key.encode("utf-8")):
            principal = {
                "id": ENV_KEY_ID,
                "label": "Environment Key (CFN_API_KEY)",
                "key_prefix": "env_secret",
                "auth_source": "env_secret",
                "daily_limit": settings.daily_limit,
                "last_used_at": None,
                "expires_at": None,
            }
            _enforce_key_rate_limit(request, principal)
            return principal

    # Method 2: Local SQLite API key hash
    verified = verify_api_key(settings.api_db_path, supplied)
    if verified is None:
        ok, retry = request.app.state.unauth_limiter.check(client_ip)
        if not ok:
            raise APIError(429, "RATE_LIMITED", "Too many authentication attempts.", headers={"Retry-After": str(retry)})
        raise APIError(401, "UNAUTHORIZED", UNAUTH_MSG)

    _enforce_key_rate_limit(request, verified)
    return verified


def _enforce_key_rate_limit(request: Request, principal: dict[str, Any]) -> None:
    ident = f"key:{principal['id']}"
    ok, retry = request.app.state.rate_limiter.check(ident)
    if not ok:
        raise APIError(
            429,
            "RATE_LIMITED",
            "Per-minute rate limit exceeded.",
            headers={"Retry-After": str(retry)},
        )
