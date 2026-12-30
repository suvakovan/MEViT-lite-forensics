"""Environment-driven API configuration with safe local-first defaults."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

from src.export.onnx_inference import resolve_bundle_dir

REPO_ROOT = Path(__file__).resolve().parents[2]


def _parse_int_env(name: str, default: int, *, min_val: int = 1, max_val: int = 1_000_000) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    return max(min_val, min(max_val, val))


def _parse_origins(raw: str) -> tuple[str, ...]:
    if not raw.strip():
        return ()
    out: list[str] = []
    for item in raw.split(","):
        origin = item.strip().rstrip("/")
        if origin and origin != "*":  # Never permit wildcard credentialed CORS
            out.append(origin)
    return tuple(out)


@dataclass(frozen=True)
class APISettings:
    env_api_key: str | None
    api_db_path: Path
    bundle_dir: Path
    onnx_path_override: Path | None
    cpu_threads: int | None
    max_upload_mb: int
    max_video_seconds: int
    rate_limit_per_minute: int
    unauth_rate_limit_per_minute: int
    daily_limit: int
    max_concurrent_inference: int
    max_queue_size: int
    request_timeout_seconds: int
    allowed_origins: tuple[str, ...] = field(default_factory=tuple)
    review_band: float = 0.05
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = 8001

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def load_api_settings() -> APISettings:
    """Load settings dynamically from environment without caching secrets."""
    raw_key = os.environ.get("CFN_API_KEY", "").strip()
    env_key = raw_key if raw_key else None

    raw_db = os.environ.get("CFN_API_DB_PATH", "").strip()
    db_path = Path(raw_db).expanduser().resolve() if raw_db else (REPO_ROOT / "data" / "api_keys.db").resolve()

    raw_onnx = os.environ.get("CFN_ONNX_PATH", "").strip()
    onnx_override = Path(raw_onnx).expanduser().resolve() if raw_onnx else None
    bundle_dir = onnx_override.parent if onnx_override is not None else resolve_bundle_dir(REPO_ROOT)

    raw_threads = os.environ.get("CFN_CPU_THREADS", "").strip()
    cpu_threads: int | None = None
    if raw_threads.isdigit() and 1 <= int(raw_threads) <= 64:
        cpu_threads = int(raw_threads)

    return APISettings(
        env_api_key=env_key,
        api_db_path=db_path,
        bundle_dir=bundle_dir,
        onnx_path_override=onnx_override,
        cpu_threads=cpu_threads,
        max_upload_mb=_parse_int_env("CFN_MAX_UPLOAD_MB", 25, min_val=1, max_val=100),
        max_video_seconds=_parse_int_env("CFN_MAX_VIDEO_SECONDS", 30, min_val=1, max_val=300),
        rate_limit_per_minute=_parse_int_env("CFN_RATE_LIMIT_PER_MINUTE", 10, min_val=1, max_val=600),
        unauth_rate_limit_per_minute=_parse_int_env("CFN_UNAUTH_RATE_LIMIT_PER_MINUTE", 30, min_val=1, max_val=600),
        daily_limit=_parse_int_env("CFN_DAILY_LIMIT", 100, min_val=1, max_val=100_000),
        max_concurrent_inference=_parse_int_env("CFN_MAX_CONCURRENT_INFERENCE", 1, min_val=1, max_val=4),
        max_queue_size=_parse_int_env("CFN_MAX_QUEUE_SIZE", 4, min_val=0, max_val=32),
        request_timeout_seconds=_parse_int_env("CFN_REQUEST_TIMEOUT_SECONDS", 60, min_val=5, max_val=300),
        allowed_origins=_parse_origins(os.environ.get("CFN_ALLOWED_ORIGINS", "")),
        api_host="127.0.0.1",
        api_port=_parse_int_env("CFN_API_PORT", 8000, min_val=1024, max_val=65535),
        dashboard_host="127.0.0.1",
        dashboard_port=_parse_int_env("CFN_DASHBOARD_PORT", 8001, min_val=1024, max_val=65535),
    )
