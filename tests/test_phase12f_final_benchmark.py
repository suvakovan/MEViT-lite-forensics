"""Phase 12F automated tests — final benchmark isolation, stats & no fake target certification."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.benchmark_phase12_final as bf


def test_compute_stats():
    st = bf.compute_stats([10.0, 20.0, 30.0, 40.0], frames_per_call=8)
    assert st["runs"] == 4
    assert st["mean_ms"] == pytest.approx(25.0)
    assert st["median_ms"] == pytest.approx(25.0)
    assert st["throughput_fps"] == pytest.approx(320.0)


def test_zero_forbidden_imports_phase12f():
    forbidden = {"torch", "torchvision", "timm", "albumentations", "tensorflow", "transformers"}
    for rel in ("scripts/benchmark_phase12_final.py", "scripts/generate_phase12_reports.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert imported.isdisjoint(forbidden), f"Forbidden in {rel}: {imported & forbidden}"


def test_cpu_final_report_honest_target_flag():
    p = REPO_ROOT / "eval_outputs" / "phase12_final" / "cpu_final.json"
    if not p.is_file():
        pytest.skip("cpu_final.json not generated yet")
    rep = json.loads(p.read_text(encoding="utf-8"))
    assert rep["batch_inference_enabled"] is False
    assert rep["video_strategy"] == "sequential_predict_video_crops"
    assert rep["model_sha256"] == bf.EXPECTED_INT8_SHA256
    if not rep["is_target_i5_1135g7"]:
        assert rep["target_laptop_benchmark_passed"] is False
        assert rep["target_laptop_certification_status"] == "PENDING"
