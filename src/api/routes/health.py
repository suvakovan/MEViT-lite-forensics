"""Public health endpoint (remains available even if model is unavailable)."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Request

from src.api import API_VERSION
from src.api.schemas import HealthResponse

router = APIRouter(prefix="/v1", tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    info = request.app.state.inference_service.get_health_info()
    return HealthResponse(
        status="ok" if info["model_ready"] else "degraded",
        api_version=API_VERSION,
        model_loaded=bool(info["model_loaded"]),
        model_version=info["model_version"],
        model_ready=bool(info["model_ready"]),
        threshold=info["threshold"],
        execution_provider=info["execution_provider"],
        academic_mode=bool(info["academic_mode"]),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
