"""Phase 12A — CPU Inference Baseline Benchmark for ConvFormer-Nano (QuantaConvViT).

Reuses the existing unmodified ONNXDeepfakeEngine to establish baseline CPU performance
across four sequential inference scenarios before any Phase 12B optimization:
  1. Single image without Flip-TTA
  2. Single image with Flip-TTA
  3. Eight-frame sequential video without Flip-TTA
  4. Eight-frame sequential video with Flip-TTA

Generates:
  eval_outputs/cpu_baseline.json
  eval_outputs/cpu_baseline.csv
  eval_outputs/cpu_baseline.md
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.export.onnx_inference import (
    ONNXDeepfakeEngine,
    load_and_verify_deployment_bundle,
    resolve_bundle_dir,
)

EXPECTED_INT8_SHA256 = "49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240"
DEFAULT_SEED = 42
DEFAULT_WARMUP = 3
DEFAULT_RUNS = 20
DEFAULT_THREADS = 4
BUNDLE_FILES = (
    "mevit_int8.onnx",
    "model_bundle_meta.json",
    "calibrated_threshold.json",
    "validated.json",
    "gradcam_tail.pt.gz",
)


def sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_checksum(onnx_path: Path, expected_sha256: str = EXPECTED_INT8_SHA256) -> dict[str, Any]:
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    actual = sha256_file(onnx_path)
    if actual.lower() != expected_sha256.lower():
        raise RuntimeError(f"INT8 model SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    return {
        "sha256": actual,
        "size_bytes": onnx_path.stat().st_size,
        "size_mib": round(onnx_path.stat().st_size / (1024**2), 2),
        "checksum_verified": True,
    }


def make_synthetic_crops(count: int, seed: int = DEFAULT_SEED) -> list[np.ndarray]:
    """Generate deterministic uint8 RGB crops of shape (224, 224, 3)."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8) for _ in range(count)]


def compute_stats(samples_ms: list[float], *, frames_per_call: int = 1) -> dict[str, float]:
    if not samples_ms:
        raise ValueError("samples_ms must be non-empty")
    arr = np.asarray(samples_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    fps = (frames_per_call * 1000.0 / mean_ms) if mean_ms > 0 else 0.0
    return {
        "runs": int(arr.size),
        "frames_per_call": int(frames_per_call),
        "mean_ms": mean_ms,
        "median_ms": float(np.median(arr)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "std_ms": float(arr.std(ddof=0)),
        "p95_ms": float(np.percentile(arr, 95)),
        "throughput_fps": float(fps),
    }


def _cpu_model_name() -> str:
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"],
                text=True,
                timeout=10,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or "unknown"


def _process_rss_mib(proc: psutil.Process) -> float:
    return round(proc.memory_info().rss / (1024**2), 2)


def _process_peak_mib(proc: psutil.Process) -> float:
    mi = proc.memory_info()
    peak = getattr(mi, "peak_wset", mi.rss)
    return round(peak / (1024**2), 2)


def collect_hardware_info() -> dict[str, Any]:
    cpu_name = _cpu_model_name()
    vm = psutil.virtual_memory()
    return {
        "cpu_model": cpu_name,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_processors": psutil.cpu_count(logical=True),
        "total_ram_gib": round(vm.total / (1024**3), 2),
        "available_ram_gib": round(vm.available / (1024**3), 2),
        "os": platform.platform(),
        "is_target_i5_1135g7": "1135g7" in cpu_name.lower(),
    }


def _benchmark_scenario(
    *,
    name: str,
    fn,
    frames_per_call: int,
    warmup: int,
    runs: int,
    proc: psutil.Process,
) -> dict[str, Any]:
    # Capture first inference latency (also serves as warmup iteration 0)
    first_t0 = time.perf_counter_ns()
    first_res = fn()
    first_total_ms = (time.perf_counter_ns() - first_t0) / 1_000_000.0
    first_onnx_ms = float(first_res.get("latency_ms", 0.0))

    # Remaining warmup runs excluded from statistics
    for _ in range(max(0, warmup - 1)):
        _ = fn()

    total_samples: list[float] = []
    onnx_samples: list[float] = []
    proc.cpu_percent(interval=None)
    psutil.cpu_percent(interval=None)

    for _ in range(runs):
        t0 = time.perf_counter_ns()
        res = fn()
        dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        total_samples.append(float(dt_ms))
        onnx_samples.append(float(res.get("latency_ms", 0.0)))

    sys_cpu_pct = round(psutil.cpu_percent(interval=None), 2)
    proc_cpu_pct = round(proc.cpu_percent(interval=None), 2)
    stats = compute_stats(total_samples, frames_per_call=frames_per_call)
    onnx_stats = compute_stats(onnx_samples, frames_per_call=frames_per_call)

    return {
        "scenario": name,
        "frames_per_call": frames_per_call,
        "threshold_used": float(first_res["threshold_used"]),
        "tta_enabled": bool(first_res["tta_enabled"]),
        "warmup_runs": warmup,
        "first_inference_ms": first_total_ms,
        "first_onnx_ms": first_onnx_ms,
        **stats,
        "onnx_mean_ms": onnx_stats["mean_ms"],
        "onnx_median_ms": onnx_stats["median_ms"],
        "onnx_p95_ms": onnx_stats["p95_ms"],
        "system_cpu_util_pct": sys_cpu_pct,
        "process_cpu_util_pct": proc_cpu_pct,
        "samples_ms": total_samples,
        "onnx_samples_ms": onnx_samples,
    }


def write_reports(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "cpu_baseline.json"
    csv_path = out_dir / "cpu_baseline.csv"
    md_path = out_dir / "cpu_baseline.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    csv_fields = [
        "scenario",
        "runs",
        "frames_per_call",
        "tta_enabled",
        "threshold_used",
        "first_inference_ms",
        "mean_ms",
        "median_ms",
        "min_ms",
        "max_ms",
        "std_ms",
        "p95_ms",
        "onnx_mean_ms",
        "onnx_p95_ms",
        "throughput_fps",
        "system_cpu_util_pct",
        "process_cpu_util_pct",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in report["scenarios"]:
            writer.writerow({k: row[k] for k in csv_fields})

    hw = report["hardware"]
    mem = report["memory"]
    mdl = report["model"]
    sw = report["software"]
    cfg = report["config"]

    md_lines = [
        "# ConvFormer-Nano — Phase 12A CPU Inference Baseline",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Hardware:** `{hw['cpu_model']}` ({hw['physical_cores']} cores / {hw['logical_processors']} logical, `{hw['total_ram_gib']} GiB` RAM, `{hw['os']}`)",
        f"- **Software:** Python `{sw['python']}`, ONNX Runtime `{sw['onnxruntime']}`, NumPy `{sw['numpy']}`, psutil `{sw['psutil']}`",
        f"- **Provider & Threads:** `CPUExecutionProvider` only, `intra_op_num_threads={cfg['intra_threads']}`, `inter_op_num_threads=1`",
        f"- **Model:** `mevit_int8.onnx` (`{mdl['size_mib']} MiB`, SHA-256 `{mdl['sha256']}`)",
        f"- **Benchmark Config:** seed `{cfg['seed']}`, warmup `{cfg['warmup']}` (excluded), timed `{cfg['runs']}` per scenario, `time.perf_counter_ns()`",
        "",
        "## Baseline Latency Comparison",
        "",
        "| Scenario | Threshold | Mean (ms) | Median (ms) | P95 (ms) | Min–Max (ms) | Std (ms) | ONNX Mean (ms) | Throughput (FPS) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["scenarios"]:
        md_lines.append(
            f"| `{r['scenario']}` | `{r['threshold_used']:.2f}` | {r['mean_ms']:.2f} | {r['median_ms']:.2f} | "
            f"{r['p95_ms']:.2f} | {r['min_ms']:.2f}–{r['max_ms']:.2f} | {r['std_ms']:.2f} | "
            f"{r['onnx_mean_ms']:.2f} | {r['throughput_fps']:.2f} |"
        )
    md_lines += [
        "",
        "## Memory & Initialization",
        "",
        f"- **Engine initialization:** `{report['engine_init_ms']:.2f} ms`",
        f"- **RAM before model load:** `{mem['before_load_rss_mib']:.2f} MiB`",
        f"- **RAM after model load:** `{mem['after_load_rss_mib']:.2f} MiB` (delta: `{mem['load_delta_rss_mib']:.2f} MiB`)",
        f"- **Peak process memory:** `{mem['peak_process_mib']:.2f} MiB`",
        "",
        "## Scope & Limitations",
        "",
        "- Measures **inference + preprocessing only** using deterministic synthetic `(224, 224, 3)` uint8 crops — excludes media decoding, face detection, heatmap/ELA rendering, SQLite writes, and PDF generation.",
        f"- Measured on **`{hw['cpu_model']}`**. Does **NOT** certify `Intel Core i5-1135G7` target hardware.",
        "- Unmodified `ONNXDeepfakeEngine` executes 8-frame video crops sequentially (one `session.run` per frame).",
    ]
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_path, csv_path, md_path


def run_baseline(
    *,
    runs: int = DEFAULT_RUNS,
    warmup: int = DEFAULT_WARMUP,
    seed: int = DEFAULT_SEED,
    intra_threads: int = DEFAULT_THREADS,
    out_dir: Path = REPO_ROOT / "eval_outputs",
    bundle_dir: Path | None = None,
) -> dict[str, Any]:
    if runs < 1 or warmup < 1:
        raise ValueError("runs and warmup must be >= 1")

    proc = psutil.Process(os.getpid())
    bdir = bundle_dir or resolve_bundle_dir(REPO_ROOT)
    bundle = load_and_verify_deployment_bundle(bdir, project_root=REPO_ROOT, verify_session=False)
    if not bundle["ready"]:
        raise RuntimeError(f"Deployment bundle not ready: {bundle['errors']}")

    model_path = Path(bundle["model_path"])
    meta_path = Path(bundle["meta_path"])
    model_info = verify_model_checksum(model_path, EXPECTED_INT8_SHA256)

    mem_before = _process_rss_mib(proc)
    t_init = time.perf_counter_ns()
    engine = ONNXDeepfakeEngine(model_path, meta_path=meta_path, intra_threads=intra_threads)
    init_ms = (time.perf_counter_ns() - t_init) / 1_000_000.0
    mem_after = _process_rss_mib(proc)

    try:
        providers = list(engine.session.get_providers()) if engine.session is not None else []
        if providers != ["CPUExecutionProvider"]:
            raise RuntimeError(f"Expected CPUExecutionProvider only, got {providers}")

        crops_8 = make_synthetic_crops(8, seed=seed)
        single_crop = crops_8[0]

        scenarios = [
            _benchmark_scenario(
                name="single_image_no_tta",
                fn=lambda: engine.predict_crop(single_crop, use_tta=False),
                frames_per_call=1,
                warmup=warmup,
                runs=runs,
                proc=proc,
            ),
            _benchmark_scenario(
                name="single_image_flip_tta",
                fn=lambda: engine.predict_crop(single_crop, use_tta=True),
                frames_per_call=1,
                warmup=warmup,
                runs=runs,
                proc=proc,
            ),
            _benchmark_scenario(
                name="video_8frames_no_tta",
                fn=lambda: engine.predict_video_crops(crops_8, use_tta=False),
                frames_per_call=8,
                warmup=warmup,
                runs=runs,
                proc=proc,
            ),
            _benchmark_scenario(
                name="video_8frames_flip_tta",
                fn=lambda: engine.predict_video_crops(crops_8, use_tta=True),
                frames_per_call=8,
                warmup=warmup,
                runs=runs,
                proc=proc,
            ),
        ]
    finally:
        engine.close()

    peak_mib = _process_peak_mib(proc)
    hw = collect_hardware_info()

    report: dict[str, Any] = {
        "schema_version": 1,
        "phase": "12A",
        "benchmark_type": "cpu_inference_baseline_synthetic",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hw,
        "software": {
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
            "psutil": psutil.__version__,
            "providers_used": ["CPUExecutionProvider"],
        },
        "config": {
            "seed": seed,
            "warmup": warmup,
            "runs": runs,
            "intra_threads": intra_threads,
            "inter_threads": 1,
            "input_shape": [224, 224, 3],
            "input_dtype": "uint8",
        },
        "model": {
            "filename": model_path.name,
            **model_info,
            "model_version": bundle["metadata"].get("model_version"),
            "production_approved": bool(bundle.get("production_approved", False)),
        },
        "engine_init_ms": round(init_ms, 3),
        "memory": {
            "before_load_rss_mib": mem_before,
            "after_load_rss_mib": mem_after,
            "load_delta_rss_mib": round(mem_after - mem_before, 2),
            "peak_process_mib": peak_mib,
        },
        "scenarios": scenarios,
        "limitations": [
            "Synthetic (224,224,3) uint8 crops only; excludes decode, face detection, heatmap/ELA, SQLite, and PDF generation.",
            f"Measured on {hw['cpu_model']}; does NOT certify Intel Core i5-1135G7.",
            "8-frame video runs sequentially inside unmodified ONNXDeepfakeEngine.",
        ],
    }
    write_reports(report, out_dir)
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    p.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "eval_outputs")
    args = p.parse_args()

    rep = run_baseline(
        runs=args.runs,
        warmup=args.warmup,
        seed=args.seed,
        intra_threads=args.threads,
        out_dir=args.out_dir,
    )
    summary = {
        "hardware": rep["hardware"]["cpu_model"],
        "model_sha256": rep["model"]["sha256"],
        "engine_init_ms": rep["engine_init_ms"],
        "memory": rep["memory"],
        "scenarios": [
            {
                "scenario": s["scenario"],
                "mean_ms": round(s["mean_ms"], 2),
                "median_ms": round(s["median_ms"], 2),
                "p95_ms": round(s["p95_ms"], 2),
                "throughput_fps": round(s["throughput_fps"], 2),
            }
            for s in rep["scenarios"]
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
