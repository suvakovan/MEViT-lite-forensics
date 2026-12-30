"""Authenticated model metadata & usage endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from src.api.authentication import require_api_key
from src.api.key_manager import get_api_key_usage
from src.api.schemas import ModelInfoResponse, UsageResponse

router = APIRouter(prefix="/v1", tags=["Model & Usage"])


@router.get("/model", response_model=ModelInfoResponse)
def model_info(
    request: Request,
    _principal: dict[str, Any] = Depends(require_api_key),
) -> ModelInfoResponse:
    return ModelInfoResponse(**request.app.state.inference_service.get_model_info())


@router.get("/usage", response_model=UsageResponse)
def my_usage(
    request: Request,
    principal: dict[str, Any] = Depends(require_api_key),
) -> UsageResponse:
    settings = request.app.state.settings
    usage = get_api_key_usage(
        settings.api_db_path,
        key_id=int(principal["id"]),
        label=str(principal["label"]),
        key_prefix=str(principal["key_prefix"]),
        auth_source=str(principal["auth_source"]),
        daily_limit=int(principal["daily_limit"]),
        last_used_at=principal.get("last_used_at"),
        expires_at=principal.get("expires_at"),
    )
    return UsageResponse(**usage)
