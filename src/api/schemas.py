"""Pydantic v2 response & request schemas for ConvFormer-Nano REST API v1.0.0."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorEnvelope(BaseModel):
    success: bool = False
    error: ErrorDetail
    request_id: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    api_version: str
    model_loaded: bool
    model_version: str | None = None
    model_ready: bool
    threshold: float | None = None
    execution_provider: str = "CPUExecutionProvider"
    academic_mode: bool = True
    timestamp: str


class ModelInfoResponse(BaseModel):
    product_name: str
    architecture_name: str
    software_version: str
    api_version: str
    model_version: str | None = None
    input_dimensions: list[int] = Field(default_factory=lambda: [3, 224, 224])
    supported_formats: list[str]
    available_detection_modes: list[dict[str, Any]]
    image_thresholds: dict[str, float | None]
    video_thresholds: dict[str, float | None]
    execution_provider: str = "CPUExecutionProvider"
    max_file_size_mb: int
    max_video_seconds: int
    academic_mode: bool
    production_approved: bool
    limitations: list[str]


class AnalyzeResponse(BaseModel):
    success: bool = True
    request_id: str
    media_type: str
    verdict: Literal["REAL", "FAKE", "NO_FACE"]
    fake_probability: float | None = None
    manipulation_score: float | None = None
    threshold_used: float | None = None
    threshold_margin: float | None = None
    review_recommended: bool = False
    sha256: str
    metadata_status: str
    frames_analyzed: int
    tta_enabled: bool
    detection_mode: str
    inference_latency_ms: float
    latency_ms: float
    model_version: str | None = None
    api_version: str
    execution_provider: str = "CPUExecutionProvider"
    academic_mode: bool = True
    disclaimer: str
    # Video-specific optional fields
    frames_sampled: int | None = None
    frames_without_face: int | None = None
    evidence_frame_index: int | None = None
    mean_manipulation_score: float | None = None
    maximum_frame_score: float | None = None
    video_duration_seconds: float | None = None


class EvidenceResponse(AnalyzeResponse):
    face_crop_png_b64: str | None = None
    spatial_activation_heatmap_png_b64: str | None = None
    ela_q90_png_b64: str | None = None
    explainability_note: str


class UsageResponse(BaseModel):
    label: str
    key_prefix: str
    auth_source: Literal["env_secret", "sqlite_key"]
    total_requests: int
    today_requests: int
    daily_limit: int
    remaining_daily_quota: int
    image_requests: int
    video_requests: int
    failed_requests: int
    average_latency_ms: float
    last_used_at: str | None = None
    expires_at: str | None = None
    expired: bool = False
