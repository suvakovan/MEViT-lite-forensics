"""Phase 12F — Final Consolidated CPU Benchmark for ConvFormer-Nano v1.1.0.

Reuses existing ONNXDeepfakeEngine, EngineResourceManager, FaceCropperManager,
spatial activation heatmap, ELA (Q90), and ReportLab PDF utilities without modifying
model weights, frozen thresholds, or user databases.

Benchmarks on the actual host CPU (explicitly identifies host vs target i5-1135G7):
  - Cold init, warm reuse, first inference latency
  - Profiles: original_baseline_4t, automatic, power_saver (2t), balanced (4t), performance (8t)
  - Scenarios: single_image_no_tta, single_image_flip_tta, video_8frames_no_tta, video_8frames_flip_tta
  - End-to-end pipeline stage timings (heatmap, ELA, PNG, isolated SQLite, PDF)
  - Saves eval_outputs/phase12_final/cpu_final.{json,csv,md}, cpu_latency.png, cpu_memory.png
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
import tempfile
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.db.db_helper import initialize as init_local_storage, save_maps, save_pdf
from src.explain.gradcam_ela import generate_activation_cam_overlay, generate_ela_map, png
from src.export.onnx_inference import (
    ONNXDeepfakeEngine,
    load_and_verify_deployment_bundle,
    resolve_bundle_dir,
)
from src.report.pdf_generator import generate_forensic_pdf
from src.runtime import (
    EngineResourceManager,
    FaceCropperManager,
    get_cpu_hardware_info,
    resolve_effective_threads,
)

EXPECTED_INT8_SHA256 = "49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240"
DEFAULT_OUT_DIR = REPO_ROOT / "eval_outputs" / "phase12_final"

# Verified Phase 12A historical baseline reference (same i5-13450HX dev CPU)
PHASE12A_HISTORICAL_MS = {
    "engine_init_ms": 843.12,
    "single_image_no_tta": 37.92,
    "single_image_flip_tta": 59.64,
    "video_8frames_no_tta": 329.88,
    "video_8frames_flip_tta": 645.47,
    "peak_process_mib": 284.06,
}


def sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_synthetic_crops(count: int, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8) for _ in range(count)]


def compute_stats(samples_ms: list[float], frames_per_call: int) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    fps = (frames_per_call * 1000.0 / mean_ms) if mean_ms > 0 else 0.0
    return {
        "runs": int(arr.size),
        "mean_ms": mean_ms,
        "median_ms": float(np.median(arr)),
        "std_ms": float(arr.std(ddof=0)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "throughput_fps": float(fps),
    }


def _rss_mib(proc: psutil.Process) -> float:
    return round(proc.memory_info().rss / (1024**2), 2)


def _peak_mib(proc: psutil.Process) -> float:
    mi = proc.memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / (1024**2), 2)


def _render_charts(rows: list[dict[str, Any]], out_dir: Path, cpu_name: str) -> None:
    plt.rcParams.update({"figure.dpi": 260, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    profiles = []
    seen = set()
    for r in rows:
        if r["profile"] not in seen:
            profiles.append(r["profile"])
            seen.add(r["profile"])

    scenarios = ("single_image_no_tta", "single_image_flip_tta", "video_8frames_no_tta", "video_8frames_flip_tta")
    labels = ("Img SP", "Img TTA", "Vid-8 SP", "Vid-8 TTA")
    x = np.arange(len(scenarios))
    width = 0.8 / max(1, len(profiles))
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2"]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for idx, prof in enumerate(profiles):
        vals = [next(r["median_ms"] for r in rows if r["profile"] == prof and r["scenario"] == sc) for sc in scenarios]
        ax.bar(x + (idx - len(profiles) / 2 + 0.5) * width, vals, width, label=prof, color=colors[idx % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Median Inference Latency (ms)")
    ax.set_title(f"Phase 12F CPU Inference Latency by Profile ({cpu_name})")
    ax.legend(fontsize=8, ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "cpu_latency.png", dpi=260)
    plt.close(fig)

    mem_vals = [next(r["peak_ram_mib"] for r in rows if r["profile"] == prof) for prof in profiles]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(profiles, mem_vals, color=colors[: len(profiles)])
    ax.axhline(PHASE12A_HISTORICAL_MS["peak_process_mib"], linestyle="--", color="#333333", linewidth=1.1, label="Phase 12A Historical Peak (284.1 MiB)")
    for b, v in zip(bars, mem_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Peak Process RSS (MiB)")
    ax.set_title(f"Phase 12F Peak Process Memory by Profile ({cpu_name})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "cpu_memory.png", dpi=260)
    plt.close(fig)


def _worker_profile_bench(payload_json: str, out_path: Path) -> int:
    payload = json.loads(payload_json)
    profile = payload["profile"]
    threads = int(payload["threads"])
    runs = int(payload["runs"])
    warmups = int(payload["warmups"])
    seed = int(payload["seed"])
    model_path = payload["model_path"]
    meta_path = payload["meta_path"]

    crops_8 = make_synthetic_crops(8, seed=seed)
    crop_1 = crops_8[0]
    proc = psutil.Process(os.getpid())
    rss_before = _rss_mib(proc)
    t_init = time.perf_counter_ns()
    eng = ONNXDeepfakeEngine(model_path, meta_path=meta_path, intra_threads=threads)
    init_ms = (time.perf_counter_ns() - t_init) / 1_000_000.0
    rss_after = _rss_mib(proc)

    scenario_defs = (
        ("single_image_no_tta", lambda: eng.predict_crop(crop_1, use_tta=False), 1),
        ("single_image_flip_tta", lambda: eng.predict_crop(crop_1, use_tta=True), 1),
        ("video_8frames_no_tta", lambda: eng.predict_video_crops(crops_8, use_tta=False, evidence_frame="highest_prob"), 8),
        ("video_8frames_flip_tta", lambda: eng.predict_video_crops(crops_8, use_tta=True, evidence_frame="highest_prob"), 8),
    )
    out_rows: list[dict[str, Any]] = []
    try:
        for sc_name, fn, fpc in scenario_defs:
            t_f = time.perf_counter_ns()
            res_f = fn()
            first_ms = (time.perf_counter_ns() - t_f) / 1_000_000.0
            for _ in range(max(0, warmups - 1)):
                _ = fn()
            samples: list[float] = []
            proc.cpu_percent(interval=None)
            for _ in range(runs):
                t0 = time.perf_counter_ns()
                _ = fn()
                samples.append((time.perf_counter_ns() - t0) / 1_000_000.0)
            cpu_pct = round(proc.cpu_percent(interval=None), 1)
            st = compute_stats(samples, fpc)
            out_rows.append(
                {
                    "profile": profile,
                    "threads": threads,
                    "scenario": sc_name,
                    "frames_per_call": fpc,
                    "threshold_used": float(res_f["threshold_used"]),
                    "init_ms": round(init_ms, 2),
                    "first_inference_ms": round(first_ms, 2),
                    **{k: round(v, 3) if isinstance(v, float) else v for k, v in st.items()},
                    "cpu_pct": cpu_pct,
                    "rss_before_mib": rss_before,
                    "rss_after_mib": rss_after,
                    "peak_ram_mib": _peak_mib(proc),
                }
            )
    finally:
        eng.close()

    out_path.write_text(json.dumps({"rows": out_rows, "peak_ram_mib": _peak_mib(proc)}, indent=2), encoding="utf-8")
    return 0


def run_final_benchmark(*, out_dir: Path, runs: int = 20, warmups: int = 3, seed: int = 42) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_and_verify_deployment_bundle(resolve_bundle_dir(REPO_ROOT), project_root=REPO_ROOT, verify_session=False)
    if not bundle["ready"]:
        raise RuntimeError(f"Deployment bundle not ready: {bundle['errors']}")

    model_path = str(bundle["model_path"])
    meta_path = str(bundle["meta_path"])
    model_sha = bundle["hashes"]["int8_onnx_sha256"]
    hw = get_cpu_hardware_info()
    logical = int(hw["logical_cpus"])

    profile_specs = [
        ("original_baseline_4t", 4),
        ("automatic", int(resolve_effective_threads({"profile": "automatic"}, logical_cpus=logical)["effective_threads"])),
        ("power_saver_2t", int(resolve_effective_threads({"profile": "power_saver"}, logical_cpus=logical)["effective_threads"])),
        ("balanced_4t", int(resolve_effective_threads({"profile": "balanced"}, logical_cpus=logical)["effective_threads"])),
        ("performance_8t", int(resolve_effective_threads({"profile": "performance"}, logical_cpus=logical)["effective_threads"])),
    ]

    all_rows: list[dict[str, Any]] = []
    for pname, thr in profile_specs:
        print(f"  [BENCH] {pname} (threads={thr}, runs={runs}, warmups={warmups})", flush=True)
        with tempfile.TemporaryDirectory(prefix="cfn_p12f_") as tmp:
            out_json = Path(tmp) / "res.json"
            payload = {
                "profile": pname,
                "threads": thr,
                "runs": runs,
                "warmups": warmups,
                "seed": seed,
                "model_path": model_path,
                "meta_path": meta_path,
            }
            p = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker-json", json.dumps(payload), "--worker-out", str(out_json)],
                capture_output=True,
                text=True,
                check=False,
            )
            if p.returncode != 0 or not out_json.is_file():
                raise RuntimeError(f"Worker failed for {pname}: {p.stdout}\n{p.stderr}")
            data = json.loads(out_json.read_text(encoding="utf-8"))
            all_rows.extend(data["rows"])

    # Isolated end-to-end evidence + PDF pipeline stage check (synthetic crop, temp DB)
    e2e_stages: dict[str, float] = {}
    crops_1 = make_synthetic_crops(1, seed=seed)[0]
    with tempfile.TemporaryDirectory(prefix="cfn_p12f_e2e_") as tmp:
        troot = Path(tmp)
        init_local_storage(troot)
        crop_mgr = FaceCropperManager()
        canvas = np.full((320, 320, 3), 128, dtype=np.uint8)
        t0 = time.perf_counter_ns()
        crop_mgr.crop_face("haar", canvas, scale=1.3, out_size=224)
        e2e_stages["detector_cold_init_plus_scan_ms"] = round((time.perf_counter_ns() - t0) / 1_000_000.0, 2)
        t0 = time.perf_counter_ns()
        crop_mgr.crop_face("haar", canvas, scale=1.3, out_size=224)
        e2e_stages["detector_warm_scan_ms"] = round((time.perf_counter_ns() - t0) / 1_000_000.0, 2)

        with EngineResourceManager().acquire(model_path=model_path, meta_path=meta_path, model_sha=model_sha, intra_threads=min(8, logical)) as (eng, ims, _):
            e2e_stages["engine_cold_init_ms"] = round(ims, 2)
            pred = eng.predict_crop(crops_1, use_tta=True)
            e2e_stages["single_image_tta_onnx_ms"] = round(float(pred["latency_ms"]), 2)
        t0 = time.perf_counter_ns()
        act_rgb = generate_activation_cam_overlay(crops_1, pred["feature_maps"], alpha=0.45)
        e2e_stages["activation_cam_ms"] = round((time.perf_counter_ns() - t0) / 1_000_000.0, 2)
        t0 = time.perf_counter_ns()
        ela_rgb = generate_ela_map(crops_1, jpeg_quality=90, out_size=224)
        e2e_stages["ela_q90_ms"] = round((time.perf_counter_ns() - t0) / 1_000_000.0, 2)
        t0 = time.perf_counter_ns()
        crop_png, act_png, ela_png = png(crops_1), png(act_rgb), png(ela_rgb)
        e2e_stages["png_encode_3x_ms"] = round((time.perf_counter_ns() - t0) / 1_000_000.0, 2)
        t0 = time.perf_counter_ns()
        rid = save_maps("bench.png", "0" * 64, pred["verdict"], float(pred["fake_probability"]), act_png, ela_png, root=troot, filename_suffix="_activation")
        e2e_stages["sqlite_write_ms"] = round((time.perf_counter_ns() - t0) / 1_000_000.0, 2)
        t0 = time.perf_counter_ns()
        pdf_b = generate_forensic_pdf(
            filename="bench.png",
            sha256="0" * 64,
            metadata={"status": "metadata_unavailable"},
            verdict=pred["verdict"],
            fake_probability=float(pred["fake_probability"]),
            threshold_used=float(pred["threshold_used"]),
            review_band=0.05,
            model_version=pred["model_version"],
            record_id=rid,
            media_type="PNG Image",
            tta_enabled=True,
            frames_analyzed=1,
            frames_sampled=1,
            inference_latency_ms=float(pred["latency_ms"]),
            total_latency_ms=float(pred["latency_ms"]),
            detector_backend="synthetic",
            images=(crop_png, act_png, ela_png),
            detail="Phase 12F final CPU benchmark",
            academic_demo=True,
        )
        save_pdf(rid, pdf_b, root=troot, preferred_filename="bench.pdf")
        e2e_stages["pdf_gen_and_save_ms"] = round((time.perf_counter_ns() - t0) / 1_000_000.0, 2)

    is_target = "1135g7" in hw["cpu_name"].lower()
    single_img_best = min(r["mean_ms"] for r in all_rows if r["scenario"] == "single_image_no_tta")
    single_img_tta_best = min(r["mean_ms"] for r in all_rows if r["scenario"] == "single_image_flip_tta")

    _render_charts(all_rows, out_dir, hw["cpu_name"])

    with (out_dir / "cpu_final.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    report = {
        "schema_version": 1,
        "phase": "12F",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hw,
        "is_target_i5_1135g7": is_target,
        "target_laptop_benchmark_passed": False,
        "target_laptop_certification_status": "PASS" if (is_target and single_img_tta_best < 1000.0) else "PENDING",
        "software": {
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
            "psutil": psutil.__version__,
        },
        "model_sha256": model_sha,
        "model_sha_matches_expected": model_sha.lower() == EXPECTED_INT8_SHA256.lower(),
        "video_strategy": "sequential_predict_video_crops",
        "batch_inference_enabled": False,
        "config": {"seed": seed, "runs": runs, "warmups": warmups},
        "under_1000ms_dev_host_single_image_sp": single_img_best < 1000.0,
        "under_1000ms_dev_host_single_image_tta": single_img_tta_best < 1000.0,
        "phase12a_historical_baseline_ms": PHASE12A_HISTORICAL_MS,
        "rows": all_rows,
        "end_to_end_synthetic_stages_ms": e2e_stages,
        "limitations": [
            f"Measured on {hw['cpu_name']}; does NOT certify Intel Core i5-1135G7 target hardware.",
            "Inference benchmarks use synthetic (224,224,3) uint8 crops; real authorized face-media timing remains pending.",
            "Cross-frame video batching remains rejected and disabled.",
        ],
    }
    (out_dir / "cpu_final.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# ConvFormer-Nano v1.1.0 — Phase 12F Final CPU Benchmark",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Host CPU:** `{hw['cpu_name']}` ({hw['physical_cores']}c / {hw['logical_cpus']}t, `is_target_i5_1135g7={is_target}`)",
        f"- **Target `i5-1135G7` Certification:** `{report['target_laptop_certification_status']}` (`target_laptop_benchmark_passed=false`)",
        f"- **Model SHA-256:** `{model_sha}` (matches expected: `{report['model_sha_matches_expected']}`)",
        f"- **Config:** seed `{seed}`, warmups `{warmups}`, timed `{runs}` per scenario, isolated worker processes, `sequential_predict_video_crops`",
        "",
        "## Inference Latency by Profile",
        "",
        "| Profile | Threads | Scenario | Mean (ms) | Median (ms) | P95 (ms) | Std (ms) | Min–Max (ms) | FPS | CPU% | Peak RAM (MiB) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in all_rows:
        md.append(
            f"| `{r['profile']}` | {r['threads']} | `{r['scenario']}` | {r['mean_ms']:.2f} | {r['median_ms']:.2f} | "
            f"{r['p95_ms']:.2f} | {r['std_ms']:.2f} | {r['min_ms']:.2f}–{r['max_ms']:.2f} | {r['throughput_fps']:.2f} | {r['cpu_pct']:.1f} | {r['peak_ram_mib']:.1f} |"
        )
    md += [
        "",
        "## End-to-End Synthetic Pipeline Stages (Isolated Temp DB)",
        "",
        "| Stage | Latency (ms) |",
        "| --- | ---: |",
        *[f"| `{k}` | {v:.2f} |" for k, v in e2e_stages.items()],
        "",
        "## Phase 12A Historical Baseline Context (`i5-13450HX`)",
        "",
        f"- Engine init: `{PHASE12A_HISTORICAL_MS['engine_init_ms']} ms` | Single-pass mean: `{PHASE12A_HISTORICAL_MS['single_image_no_tta']} ms` | Flip-TTA mean: `{PHASE12A_HISTORICAL_MS['single_image_flip_tta']} ms` | Video-8 SP: `{PHASE12A_HISTORICAL_MS['video_8frames_no_tta']} ms` | Video-8 TTA: `{PHASE12A_HISTORICAL_MS['video_8frames_flip_tta']} ms` | Peak RSS: `{PHASE12A_HISTORICAL_MS['peak_process_mib']} MiB`",
        "",
        "## Limitations",
        "",
        *[f"- {lim}" for lim in report["limitations"]],
    ]
    (out_dir / "cpu_final.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--worker-json", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker_json is not None:
        if args.worker_out is None:
            raise ValueError("--worker-out required")
        return _worker_profile_bench(args.worker_json, args.worker_out)
    rep = run_final_benchmark(out_dir=args.out_dir.resolve(), runs=args.runs, warmups=args.warmups, seed=args.seed)
    print(json.dumps({"target_status": rep["target_laptop_certification_status"], "under_1000ms_tta": rep["under_1000ms_dev_host_single_image_tta"], "out_dir": str(args.out_dir.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
