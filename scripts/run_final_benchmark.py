"""Final offline CPU benchmark measuring all 15 pipeline stages and peak process RAM.

Never certifies Intel Core i5-1135G7 target performance from another CPU.
Generates:
    benchmark_outputs/cpu_benchmark.json
    benchmark_outputs/cpu_benchmark.csv
    benchmark_outputs/latency_breakdown.png
    benchmark_outputs/memory_usage.png
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import gc
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.augmentations import preprocess_for_onnx, preprocess_tta_pair_for_onnx
from src.data.face_crop import FaceCropper
from src.db.db_helper import save_maps
from src.explain.gradcam_ela import generate_activation_cam_overlay, generate_ela_map, png
from src.explain.integrity import compute_sha256_bytes, inspect_metadata
from src.export.onnx_inference import (
    ONNXDeepfakeEngine,
    load_and_verify_deployment_bundle,
    resolve_bundle_dir,
)
from src.report.pdf_generator import generate_forensic_pdf

TARGET_CPU = "Intel Core i5-1135G7"
TARGET_LATENCY_MS = 1000.0


def _get_windows_memory_info() -> dict[str, Any]:
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        ms = MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(ms)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return {
            "total_ram_gib": round(ms.ullTotalPhys / (1024**3), 2),
            "available_ram_gib": round(ms.ullAvailPhys / (1024**3), 2),
        }
    except Exception:
        return {"total_ram_gib": None, "available_ram_gib": None}


def _get_process_peak_rss_mib() -> float | None:
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        proc = ctypes.windll.kernel32.GetCurrentProcess()
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        ok = psapi.GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb)
        if ok:
            return round(pmc.PeakWorkingSetSize / (1024**2), 2)
    except Exception:
        pass
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 2)
    except Exception:
        return None


def _get_cpu_hardware_info() -> dict[str, Any]:
    cpu_name = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown")
    phys = None
    logical = os.cpu_count()
    try:
        import subprocess

        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json)"],
            text=True,
            timeout=10,
        )
        data = json.loads(out)
        cpu_name = str(data.get("Name", cpu_name)).strip()
        phys = data.get("NumberOfCores")
        logical = data.get("NumberOfLogicalProcessors", logical)
    except Exception:
        pass
    return {
        "cpu_model": cpu_name,
        "physical_cores": phys,
        "logical_processors": logical,
        **_get_windows_memory_info(),
        "os": platform.platform(),
        "is_target_i5_1135g7": "1135g7" in cpu_name.lower(),
    }


def _stats(samples: list[float]) -> dict[str, float]:
    arr = np.asarray(samples, dtype=np.float64)
    mean_v = float(arr.mean())
    return {
        "runs": int(arr.size),
        "mean_ms": mean_v,
        "median_ms": float(np.median(arr)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "std_ms": float(arr.std(ddof=0)),
        "p95_ms": float(np.percentile(arr, 95)),
        "throughput_per_sec": (1000.0 / mean_v) if mean_v > 0 else 0.0,
    }


def _plot_charts(out_dir: Path, stage_stats: dict[str, dict[str, float]], mem_samples: list[tuple[str, float]]) -> None:
    try:
        os.environ.setdefault("MPLBACKEND", "Agg")
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError:
        return

    # Latency breakdown
    labels = list(stage_stats.keys())
    means = [stage_stats[k]["mean_ms"] for k in labels]
    p95s = [stage_stats[k]["p95_ms"] for k in labels]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(y - 0.18, means, height=0.35, label="Mean (ms)", color="#0d9488")
    ax.barh(y + 0.18, p95s, height=0.35, label="P95 (ms)", color="#0b192c")
    ax.set_yticks(y, labels=labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Latency (ms)")
    ax.set_title("MEViT Offline CPU Stage Latency Breakdown (Synthetic Probe)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "latency_breakdown.png", dpi=150)
    plt.close(fig)

    # Memory usage
    if mem_samples:
        m_labels = [m[0] for m in mem_samples]
        m_vals = [m[1] for m in mem_samples]
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        ax.plot(range(len(m_vals)), m_vals, marker="o", color="#1d4ed8", linewidth=2)
        ax.set_xticks(range(len(m_vals)), labels=m_labels, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Peak Working Set RAM (MiB)")
        ax.set_title("Process Peak Memory Usage Across Pipeline Stages")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_dir / "memory_usage.png", dpi=150)
        plt.close(fig)


def run_benchmark(
    *,
    out_dir: Path,
    warmup_runs: int = 3,
    measured_runs: int = 20,
    detector_backend: str = "haar",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_and_verify_deployment_bundle(resolve_bundle_dir(ROOT), project_root=ROOT)
    if not bundle["ready"]:
        raise RuntimeError(f"Deployment bundle not ready: {bundle['errors']}")

    mem_timeline: list[tuple[str, float]] = []
    def _rec_mem(stage: str) -> None:
        v = _get_process_peak_rss_mib()
        if v is not None:
            mem_timeline.append((stage, v))

    _rec_mem("baseline")

    # 1. Cold model loading (bundle verify + ORT session)
    t0 = time.perf_counter()
    eng = ONNXDeepfakeEngine(bundle["model_path"], meta_path=bundle["meta_path"], intra_threads=4)
    cold_model_ms = (time.perf_counter() - t0) * 1000.0
    _rec_mem("model_loaded")

    # 2. Warm model loading (second session load into OS page cache)
    warm_loads: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter()
        tmp_eng = ONNXDeepfakeEngine(bundle["model_path"], meta_path=bundle["meta_path"], intra_threads=4)
        warm_loads.append((time.perf_counter() - t0) * 1000.0)
        tmp_eng.close()

    # 3. Face detector initialization
    det_inits: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter()
        with FaceCropper(backend=detector_backend):
            pass
        det_inits.append((time.perf_counter() - t0) * 1000.0)
    cropper = FaceCropper(backend=detector_backend)
    _rec_mem("detector_loaded")

    rng = np.random.default_rng(42)
    crop = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(crop).save(buf, "JPEG", quality=92)
    raw_jpg = buf.getvalue()
    sha_hex = compute_sha256_bytes(raw_jpg)
    meta = inspect_metadata(raw_jpg, "bench.jpg")

    # Warm-up
    for _ in range(warmup_runs):
        _ = eng.predict_crop(crop, use_tta=False)
        _ = eng.predict_crop(crop, use_tta=True)
        _ = cropper.crop_face(crop, 1.3, 224)

    stages: dict[str, list[float]] = {
        "decode": [],
        "face_detection": [],
        "crop_preprocess_tta": [],
        "single_pass_inference": [],
        "flip_tta_inference": [],
        "activation_heatmap": [],
        "ela_q90": [],
        "sqlite_insert": [],
        "pdf_generation": [],
        "end_to_end_image_tta": [],
        "eight_frame_video_tta": [],
    }

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        for _ in range(measured_runs):
            t_e2e = time.perf_counter()

            t0 = time.perf_counter()
            rgb = np.ascontiguousarray(np.asarray(Image.open(BytesIO(raw_jpg)).convert("RGB"), dtype=np.uint8))
            stages["decode"].append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            _ = cropper.crop_face(rgb, 1.3, 224)
            stages["face_detection"].append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            _ = preprocess_tta_pair_for_onnx(crop)
            stages["crop_preprocess_tta"].append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            sp_pred = eng.predict_crop(crop, use_tta=False)
            stages["single_pass_inference"].append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            tta_pred = eng.predict_crop(crop, use_tta=True)
            stages["flip_tta_inference"].append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            act = generate_activation_cam_overlay(crop, tta_pred["feature_maps"])
            stages["activation_heatmap"].append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            el = generate_ela_map(crop, 90, 224)
            stages["ela_q90"].append((time.perf_counter() - t0) * 1000.0)

            imgs = [png(crop), png(act), png(el)]

            t0 = time.perf_counter()
            rid = save_maps("bench.jpg", sha_hex, tta_pred["verdict"], tta_pred["fake_probability"], imgs[1], imgs[2], root=tp, filename_suffix="_activation")
            stages["sqlite_insert"].append((time.perf_counter() - t0) * 1000.0)

            stages["end_to_end_image_tta"].append((time.perf_counter() - t_e2e) * 1000.0 - stages["single_pass_inference"][-1])

            _ = sp_pred

        _rec_mem("after_image_loop")

        # PDF generation (separate explicit stage, 20 measured runs)
        for i in range(measured_runs):
            t0 = time.perf_counter()
            _ = generate_forensic_pdf(
                filename="bench.jpg",
                sha256=sha_hex,
                metadata=meta,
                verdict=tta_pred["verdict"],
                fake_probability=tta_pred["fake_probability"],
                threshold_used=tta_pred["threshold_used"],
                model_version=tta_pred["model_version"],
                record_id=i + 1,
                media_type="JPEG Image",
                tta_enabled=True,
                frames_analyzed=1,
                frames_sampled=1,
                inference_latency_ms=stages["flip_tta_inference"][-1],
                total_latency_ms=stages["end_to_end_image_tta"][-1],
                detector_backend=detector_backend,
                images=imgs,
            )
            stages["pdf_generation"].append((time.perf_counter() - t0) * 1000.0)

        # 8-frame video Flip-TTA analysis (5 measured runs for bounded duration)
        vid_crops = [crop] * 8
        for _ in range(5):
            t0 = time.perf_counter()
            _ = eng.predict_video_crops(vid_crops, use_tta=True, evidence_frame="highest_prob")
            stages["eight_frame_video_tta"].append((time.perf_counter() - t0) * 1000.0)

        _rec_mem("after_video_and_pdf")

    cropper.close()
    eng.close()
    gc.collect()

    hw = _get_cpu_hardware_info()
    stage_stats = {
        "cold_model_load": _stats([cold_model_ms]),
        "warm_model_load": _stats(warm_loads),
        "face_detector_init": _stats(det_inits),
        **{k: _stats(v) for k, v in stages.items()},
    }
    e2e_mean = stage_stats["end_to_end_image_tta"]["mean_ms"]
    e2e_p95 = stage_stats["end_to_end_image_tta"]["p95_ms"]
    is_target = bool(hw.get("is_target_i5_1135g7"))

    report = {
        "schema_version": 1,
        "benchmark_type": "synthetic_end_to_end_pipeline_cpu",
        "hardware": hw,
        "runtime": {
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "execution_provider": "CPUExecutionProvider",
            "intra_op_num_threads": 4,
            "inter_op_num_threads": 1,
            "graph_optimization_level": "ORT_ENABLE_ALL",
            "detector_backend": detector_backend,
            "warmup_runs": warmup_runs,
            "measured_runs": measured_runs,
        },
        "model": {
            "model_path": bundle["model_path"],
            "int8_onnx_sha256": bundle["hashes"]["int8_onnx_sha256"],
            "int8_size_bytes": Path(bundle["model_path"]).stat().st_size,
            "int8_size_mib": round(Path(bundle["model_path"]).stat().st_size / (1024**2), 2),
        },
        "peak_process_ram_mib": _get_process_peak_rss_mib(),
        "memory_timeline_mib": [{"stage": s, "peak_ram_mib": v} for s, v in mem_timeline],
        "target_cpu": TARGET_CPU,
        "target_latency_ms": TARGET_LATENCY_MS,
        "host_e2e_mean_under_1000ms": bool(e2e_mean < TARGET_LATENCY_MS),
        "host_e2e_p95_under_1000ms": bool(e2e_p95 < TARGET_LATENCY_MS),
        "target_i5_1135g7_certified": bool(is_target and e2e_p95 < TARGET_LATENCY_MS),
        "certification_note": (
            f"Measured on {hw['cpu_model']}. This does NOT certify {TARGET_CPU}."
            if not is_target
            else f"Measured on target {TARGET_CPU}."
        ),
        "stages": stage_stats,
    }

    (out_dir / "cpu_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (out_dir / "cpu_benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["stage", "runs", "mean_ms", "median_ms", "min_ms", "max_ms", "std_ms", "p95_ms", "throughput_per_sec"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for name, st_vals in stage_stats.items():
            w.writerow({"stage": name, **st_vals})
    _plot_charts(out_dir, stage_stats, mem_timeline)
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", type=Path, default=ROOT / "benchmark_outputs")
    p.add_argument("--warmup_runs", type=int, default=3)
    p.add_argument("--measured_runs", type=int, default=20)
    p.add_argument("--detector", choices=["auto", "haar", "mediapipe"], default="haar")
    args = p.parse_args()
    rep = run_benchmark(
        out_dir=args.out_dir,
        warmup_runs=args.warmup_runs,
        measured_runs=args.measured_runs,
        detector_backend=args.detector,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
