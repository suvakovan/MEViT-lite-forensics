"""Phase 13 inference isolation, zero forbidden imports & real threshold parity tests."""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.config import APISettings
from src.api.inference_service import ForensicInferenceService
from src.export.onnx_inference import load_and_verify_deployment_bundle, resolve_bundle_dir


def test_zero_forbidden_imports_in_api_modules():
    forbidden = {"torch", "torchvision", "timm", "albumentations", "tensorflow", "transformers"}
    targets = [
        REPO_ROOT / "app" / "api_server.py",
        REPO_ROOT / "app" / "api_manager.py",
        *sorted((REPO_ROOT / "src" / "api").rglob("*.py")),
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert imported.isdisjoint(forbidden), f"Forbidden import in {path}: {imported & forbidden}"


def test_no_predict_batch_crops_used_in_api():
    src = (REPO_ROOT / "src" / "api" / "inference_service.py").read_text(encoding="utf-8")
    # Ensure predict_batch_crops is never called in inference_service
    assert ".predict_batch_crops(" not in src
    assert "predict_video_crops(" in src


def test_mode_threshold_routing_real_bundle(tmp_path):
    bundle = load_and_verify_deployment_bundle(resolve_bundle_dir(REPO_ROOT), project_root=REPO_ROOT, verify_session=False)
    if not bundle["ready"]:
        pytest.skip("Deployment bundle not available")
    cfg = APISettings(
        env_api_key=None, api_db_path=tmp_path / "k.db", bundle_dir=resolve_bundle_dir(REPO_ROOT),
        onnx_path_override=None, cpu_threads=2, max_upload_mb=25, max_video_seconds=30,
        rate_limit_per_minute=10, unauth_rate_limit_per_minute=30, daily_limit=100,
        max_concurrent_inference=1, max_queue_size=4, request_timeout_seconds=30,
    )
    svc = ForensicInferenceService(cfg)
    assert svc.resolve_mode("image", "fast", None) == ("fast", False, pytest.approx(0.88))
    assert svc.resolve_mode("image", "balanced", None) == ("balanced", True, pytest.approx(0.74))
    assert svc.resolve_mode("video", "fast", None) == ("fast", False, pytest.approx(0.48))
    assert svc.resolve_mode("video", "balanced", None) == ("balanced", True, pytest.approx(0.58))
    assert svc.resolve_mode("video", "conservative", None) == ("conservative", True, pytest.approx(0.79))
