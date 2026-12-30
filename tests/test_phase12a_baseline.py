"""Phase 12A automated tests for CPU baseline benchmarking (14 checks)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import psutil
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import benchmark_cpu_baseline as bcb
from src.export import onnx_inference as inf


class _FakeEngine:
    """Minimal mock of ONNXDeepfakeEngine for deterministic unit testing."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, bool, int]] = []

    def predict_crop(self, crop: np.ndarray, use_tta: bool = False) -> dict:
        self.calls.append(("crop", bool(use_tta), 1))
        return {
            "verdict": "REAL",
            "fake_probability": 0.25,
            "threshold_used": 0.74 if use_tta else 0.88,
            "latency_ms": 20.0 if use_tta else 10.0,
            "tta_enabled": bool(use_tta),
        }

    def predict_video_crops(self, crops, use_tta: bool = False) -> dict:
        self.calls.append(("video", bool(use_tta), len(crops)))
        return {
            "status": "ok",
            "verdict": "REAL",
            "fake_probability": 0.30,
            "threshold_used": 0.58 if use_tta else 0.48,
            "latency_ms": 160.0 if use_tta else 80.0,
            "tta_enabled": bool(use_tta),
        }


def test_01_benchmark_initialization_defaults():
    assert bcb.DEFAULT_SEED == 42
    assert bcb.DEFAULT_WARMUP == 3
    assert bcb.DEFAULT_RUNS == 20
    assert bcb.DEFAULT_THREADS == 4


def test_02_deterministic_dummy_crop_generation():
    c1 = bcb.make_synthetic_crops(8, seed=42)
    c2 = bcb.make_synthetic_crops(8, seed=42)
    assert len(c1) == 8
    for a, b in zip(c1, c2):
        assert a.shape == (224, 224, 3) and a.dtype == np.uint8
        np.testing.assert_array_equal(a, b)


def test_03_single_image_inference_mock():
    eng = _FakeEngine()
    crop = bcb.make_synthetic_crops(1)[0]
    res = bcb._benchmark_scenario(
        name="single_image_no_tta",
        fn=lambda: eng.predict_crop(crop, use_tta=False),
        frames_per_call=1,
        warmup=3,
        runs=5,
        proc=psutil.Process(),
    )
    assert res["runs"] == 5
    assert res["threshold_used"] == pytest.approx(0.88)
    assert len(eng.calls) == 8  # 3 warmup + 5 timed


def test_04_flip_tta_routing_mock():
    eng = _FakeEngine()
    crop = bcb.make_synthetic_crops(1)[0]
    res = bcb._benchmark_scenario(
        name="single_image_flip_tta",
        fn=lambda: eng.predict_crop(crop, use_tta=True),
        frames_per_call=1,
        warmup=1,
        runs=2,
        proc=psutil.Process(),
    )
    assert res["tta_enabled"] is True
    assert res["threshold_used"] == pytest.approx(0.74)


def test_05_eight_frame_sequential_video_mock():
    eng = _FakeEngine()
    crops = bcb.make_synthetic_crops(8)
    res = bcb._benchmark_scenario(
        name="video_8frames_flip_tta",
        fn=lambda: eng.predict_video_crops(crops, use_tta=True),
        frames_per_call=8,
        warmup=2,
        runs=3,
        proc=psutil.Process(),
    )
    assert res["frames_per_call"] == 8
    assert res["threshold_used"] == pytest.approx(0.58)
    assert all(c[0] == "video" and c[2] == 8 for c in eng.calls)


def test_06_warmup_exclusion():
    seq = iter([999.0, 888.0, 777.0, 10.0, 20.0, 30.0])
    def _fn():
        return {"threshold_used": 0.88, "tta_enabled": False, "latency_ms": next(seq)}
    res = bcb._benchmark_scenario(name="wu", fn=_fn, frames_per_call=1, warmup=3, runs=3, proc=psutil.Process())
    assert res["onnx_samples_ms"] == [10.0, 20.0, 30.0]
    assert res["first_onnx_ms"] == 999.0


def test_07_latency_and_08_statistical_calculations():
    st = bcb.compute_stats([10.0, 20.0, 30.0, 40.0], frames_per_call=2)
    assert st["runs"] == 4
    assert st["mean_ms"] == pytest.approx(25.0)
    assert st["median_ms"] == pytest.approx(25.0)
    assert st["min_ms"] == pytest.approx(10.0)
    assert st["max_ms"] == pytest.approx(40.0)
    assert st["std_ms"] == pytest.approx(float(np.std([10.0, 20.0, 30.0, 40.0])))
    assert st["p95_ms"] == pytest.approx(float(np.percentile([10.0, 20.0, 30.0, 40.0], 95)))
    assert st["throughput_fps"] == pytest.approx(2 * 1000.0 / 25.0)


def test_09_json_csv_md_generation(tmp_path):
    dummy_report = {
        "generated_at_utc": "2026-12-30T00:00:00+00:00",
        "hardware": {"cpu_model": "Test CPU", "physical_cores": 4, "logical_processors": 8, "total_ram_gib": 16.0, "os": "Windows"},
        "software": {"python": "3.12.10", "onnxruntime": "1.21.1", "numpy": "1.26.4", "psutil": "7.2.2"},
        "config": {"seed": 42, "warmup": 3, "runs": 2, "intra_threads": 4},
        "model": {"size_mib": 101.52, "sha256": bcb.EXPECTED_INT8_SHA256},
        "engine_init_ms": 123.4,
        "memory": {"before_load_rss_mib": 50.0, "after_load_rss_mib": 160.0, "load_delta_rss_mib": 110.0, "peak_process_mib": 200.0},
        "scenarios": [
            {
                "scenario": "single_image_no_tta",
                "runs": 2,
                "frames_per_call": 1,
                "tta_enabled": False,
                "threshold_used": 0.88,
                "first_inference_ms": 15.0,
                "mean_ms": 10.0,
                "median_ms": 10.0,
                "min_ms": 9.0,
                "max_ms": 11.0,
                "std_ms": 1.0,
                "p95_ms": 10.9,
                "onnx_mean_ms": 9.5,
                "onnx_p95_ms": 10.4,
                "throughput_fps": 100.0,
                "system_cpu_util_pct": 12.0,
                "process_cpu_util_pct": 40.0,
            }
        ],
    }
    jp, cp, mp = bcb.write_reports(dummy_report, tmp_path)
    assert json.loads(jp.read_text(encoding="utf-8"))["engine_init_ms"] == 123.4
    with cp.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["scenario"] == "single_image_no_tta"
    assert "Baseline Latency Comparison" in mp.read_text(encoding="utf-8")


def test_10_missing_model_handling(tmp_path):
    with pytest.raises(FileNotFoundError):
        bcb.verify_model_checksum(tmp_path / "missing.onnx")


def test_11_model_checksum_validation(tmp_path):
    fake = tmp_path / "bad.onnx"
    fake.write_bytes(b"wrong-model-bytes")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        bcb.verify_model_checksum(fake)


def test_12_cpu_only_execution_verified():
    st = inf.load_and_verify_deployment_bundle(inf.resolve_bundle_dir(REPO_ROOT), project_root=REPO_ROOT)
    assert st["io_info"]["providers"] == ["CPUExecutionProvider"]


def test_13_zero_torch_and_albumentations_imports():
    code = (
        "import sys; import scripts.benchmark_cpu_baseline; "
        "bad = [m for m in ('torch','torchvision','timm','albumentations') if m in sys.modules]; "
        "assert not bad, f'Forbidden imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_14_original_model_preserved():
    p = REPO_ROOT / "checkpoints" / "onnx" / "mevit_int8.onnx"
    info = bcb.verify_model_checksum(p, bcb.EXPECTED_INT8_SHA256)
    assert info["checksum_verified"] is True
    assert info["size_bytes"] == 106451222
