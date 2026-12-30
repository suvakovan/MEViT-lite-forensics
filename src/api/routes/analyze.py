"""Authenticated image/video analysis, bounded evidence & PDF report endpoints."""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile
from fastapi.responses import Response

from src.api.authentication import require_api_key
from src.api.errors import APIError
from src.api.key_manager import check_and_consume_daily_quota, record_request_outcome
from src.api.media_validation import detect_media_kind, read_upload_bounded
from src.api.schemas import AnalyzeResponse, EvidenceResponse

router = APIRouter(prefix="/v1", tags=["Analysis"])


async def _handle_analysis(
    request: Request,
    file: UploadFile,
    mode: str,
    use_tta: bool | None,
    principal: dict[str, Any],
    *,
    include_evidence: bool = False,
    build_pdf: bool = False,
) -> tuple[dict[str, Any], bytes | None]:
    settings = request.app.state.settings
    request_id = str(uuid4())
    raw = await read_upload_bounded(file, settings.max_upload_bytes)
    media_kind, ext = detect_media_kind(file.filename, raw, file.content_type)

    # Validate mode before consuming quota so malformed parameters don't burn quota
    request.app.state.inference_service.resolve_mode(media_kind, mode, use_tta)

    ok_quota, _ = check_and_consume_daily_quota(
        settings.api_db_path,
        int(principal["id"]),
        int(principal["daily_limit"]),
    )
    if not ok_quota:
        raise APIError(429, "QUOTA_EXCEEDED", "Daily API request quota exceeded.")

    failed = False
    latency_ms = 0.0
    try:
        def _exec_sync() -> tuple[dict[str, Any], bytes | None]:
            with request.app.state.inference_queue.slot(settings.request_timeout_seconds):
                return request.app.state.inference_service.analyze(
                    raw=raw,
                    media_kind=media_kind,
                    ext=ext,
                    mode=mode,
                    use_tta=use_tta,
                    request_id=request_id,
                    include_evidence=include_evidence,
                    build_pdf=build_pdf,
                )

        payload, pdf_bytes = await asyncio.wait_for(
            asyncio.to_thread(_exec_sync),
            timeout=float(settings.request_timeout_seconds) + 2.0,
        )
        latency_ms = float(payload.get("latency_ms", 0.0))
        return payload, pdf_bytes
    except asyncio.TimeoutError:
        failed = True
        raise APIError(504, "PROCESSING_TIMEOUT", "Analysis timed out.")
    except APIError:
        failed = True
        raise
    except Exception:
        failed = True
        raise APIError(500, "INTERNAL_ERROR", "Analysis failed due to an internal processing error.")
    finally:
        record_request_outcome(
            settings.api_db_path,
            int(principal["id"]),
            media_kind=media_kind,
            latency_ms=latency_ms,
            failed=failed,
        )


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_media(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Query("balanced", description="Detection mode: fast, balanced, or conservative (video only)."),
    use_tta: bool | None = Query(None, description="Optional compatibility flag; must match mode."),
    principal: dict[str, Any] = Depends(require_api_key),
) -> AnalyzeResponse:
    payload, _ = await _handle_analysis(request, file, mode, use_tta, principal)
    return AnalyzeResponse(**payload)


@router.post("/analyze/evidence", response_model=EvidenceResponse)
async def analyze_evidence(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Query("balanced"),
    use_tta: bool | None = Query(None),
    principal: dict[str, Any] = Depends(require_api_key),
) -> EvidenceResponse:
    payload, _ = await _handle_analysis(request, file, mode, use_tta, principal, include_evidence=True)
    return EvidenceResponse(**payload)


@router.post("/analyze/report")
async def analyze_report(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Query("balanced"),
    use_tta: bool | None = Query(None),
    principal: dict[str, Any] = Depends(require_api_key),
) -> Response:
    payload, pdf_bytes = await _handle_analysis(request, file, mode, use_tta, principal, build_pdf=True)
    if pdf_bytes is None:
        raise APIError(400, "NO_FACE", "No human face detected; PDF report was not generated.")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="ConvFormer_Nano_Report.pdf"',
            "X-Request-ID": str(payload["request_id"]),
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )
