"""Phase 12D — Desktop CPU Runtime Integration & Pipeline Performance Benchmark.

Benchmarks inside isolated temporary directories (NEVER touches user SQLite DB or settings):
  - Cold engine initialization
  - Warm engine reuse & resource cache hit/miss verification
  - Profile switching (automatic, balanced, performance)
  - Repeated synthetic image scans (Flip-TTA)
  - Repeated sequential 8-frame video scans (Flip-TTA, predict_video_crops only)
  - FaceCropper reuse (real Haar/auto detector on synthetic canvas; real-face end-to-end marked pending if unavailable)
  - Activation heatmap, ELA (Q90), PNG encode, SQLite write (temp DB), and PDF generation
  - Memory growth across repeated scans
  - Numerical preservation check (4-thread vs 8-thread, zero verdict/rep-frame disagreements)

Generates under eval_outputs/phase12d/:
  desktop_performance.json
  desktop_performance.csv
  desktop_performance.md
  resource_cache_report.json
  runtime_integration_report.json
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
import sys
import tempfile
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.db.db_helper import initialize as init_local_storage, save_maps, save_pdf
from src.explain.gradcam_ela import generate_activation_cam_overlay, generate_ela_map, png
from src.export.onnx_inference import load_and_verify_deployment_bundle, resolve_bundle_dir
from src.report.pdf_generator import generate_forensic_pdf
from src.runtime import (
    EngineResourceManager,
    FaceCropperManager,
    get_cpu_hardware_info,
    resolve_effective_threads,
)

EXPECTED_INT8_SHA256 = "49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240"
DEFAULT_OUT_DIR = REPO_ROOT / "eval_outputs" / "phase12d"


def sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_synthetic_crops(count: int, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8) for _ in range(count)]


def _rss_mib(proc: psutil.Process) -> float:
    return round(proc.memory_info().rss / (1024**2), 2)


def run_benchmark(*, out_dir: Path, repeats: int = 5, seed: int = 42) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_and_verify_deployment_bundle(resolve_bundle_dir(REPO_ROOT), project_root=REPO_ROOT, verify_session=False)
    if not bundle["ready"]:
        raise RuntimeError(f"Deployment bundle not ready: {bundle['errors']}")

    model_path = str(bundle["model_path"])
    meta_path = str(bundle["meta_path"])
    model_sha = bundle["hashes"]["int8_onnx_sha256"]
    cal_sha = bundle["hashes"]["calibration_sha256"]
    hw = get_cpu_hardware_info()
    proc = psutil.Process(os.getpid())
    crops_8 = make_synthetic_crops(8, seed=seed)
    crop_1 = crops_8[0]

    profiles_to_test = ("automatic", "balanced", "performance")
    engine_mgr = EngineResourceManager()
    cropper_mgr = FaceCropperManager()
    mem_start = _rss_mib(proc)

    perf_rows: list[dict[str, Any]] = []
    cache_events: list[dict[str, Any]] = []
    ref_img_out: dict[str, Any] | None = None
    ref_vid_out: dict[str, Any] | None = None
    fidelity_checks: list[dict[str, Any]] = []
    pdf_ms_samples: list[float] = []
    detector_reuse_ms: list[float] = []

    with tempfile.TemporaryDirectory(prefix="cfn_p12d_bench_") as tmp:
        tmp_root = Path(tmp)
        init_local_storage(tmp_root)

        # FaceCropper reuse test on synthetic canvas (clearly labeled non-real-media)
        canvas = np.full((320, 320, 3), 120, dtype=np.uint8)
        for i in range(3):
            t0 = time.perf_counter_ns()
            _, active_backend, _ = cropper_mgr.crop_face("haar", canvas, scale=1.3, out_size=224)
            detector_reuse_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
            cache_events.append(
                {
                    "resource": "FaceCropper",
                    "iteration": i,
                    "backend": active_backend,
                    "hits": cropper_mgr.cache_hits,
                    "misses": cropper_mgr.cache_misses,
                }
            )

        for profile in profiles_to_test:
            res_cfg = resolve_effective_threads({"schema_version": 1, "profile": profile, "custom_threads": None}, logical_cpus=hw["logical_cpus"])
            eff_threads = int(res_cfg["effective_threads"])

            img_onnx_ms: list[float] = []
            img_total_ms: list[float] = []
            vid_onnx_ms: list[float] = []
            vid_total_ms: list[float] = []
            init_ms_first = 0.0
            warm_hits = 0
            rss_before = _rss_mib(proc)

            for r in range(repeats):
                # Image scan (synthetic crop -> inference -> heatmap -> ELA -> PNG -> temp SQLite)
                t_tot = time.perf_counter_ns()
                with engine_mgr.acquire(model_path=model_path, meta_path=meta_path, model_sha=model_sha, intra_threads=eff_threads) as (eng, ims, was_hit):
                    if r == 0:
                        init_ms_first = ims
                    if was_hit:
                        warm_hits += 1
                    pred_i = eng.predict_crop(crop_1, use_tta=True)
                t_cam = time.perf_counter_ns()
                act_rgb = generate_activation_cam_overlay(crop_1, pred_i["feature_maps"], alpha=0.45)
                cam_ms = (time.perf_counter_ns() - t_cam) / 1_000_000.0
                t_ela = time.perf_counter_ns()
                ela_rgb = generate_ela_map(crop_1, jpeg_quality=90, out_size=224)
                ela_ms = (time.perf_counter_ns() - t_ela) / 1_000_000.0
                crop_png = png(crop_1)
                act_png = png(act_rgb)
                ela_png = png(ela_rgb)
                t_db = time.perf_counter_ns()
                row_id = save_maps(
                    f"bench_{profile}_{r}.png",
                    "0" * 64,
                    pred_i["verdict"],
                    float(pred_i["fake_probability"]),
                    act_png,
                    ela_png,
                    root=tmp_root,
                    filename_suffix="_activation",
                )
                db_ms = (time.perf_counter_ns() - t_db) / 1_000_000.0
                tot_i_ms = (time.perf_counter_ns() - t_tot) / 1_000_000.0
                img_onnx_ms.append(float(pred_i["latency_ms"]))
                img_total_ms.append(float(tot_i_ms - (init_ms_first if r == 0 else 0.0)))

                # Video scan (sequential predict_video_crops ONLY — never predict_batch_crops)
                t_vt = time.perf_counter_ns()
                with engine_mgr.acquire(model_path=model_path, meta_path=meta_path, model_sha=model_sha, intra_threads=eff_threads) as (eng, _, was_hit_v):
                    if was_hit_v:
                        warm_hits += 1
                    pred_v = eng.predict_video_crops(crops_8, use_tta=True, evidence_frame="highest_prob")
                vid_onnx_ms.append(float(pred_v["latency_ms"]))
                vid_total_ms.append((time.perf_counter_ns() - t_vt) / 1_000_000.0)

                if r == 0:
                    if ref_img_out is None:
                        ref_img_out = pred_i
                        ref_vid_out = pred_v
                    else:
                        fidelity_checks.append(
                            {
                                "profile": profile,
                                "threads": eff_threads,
                                "img_prob_diff": abs(float(ref_img_out["fake_probability"]) - float(pred_i["fake_probability"])),
                                "vid_prob_diff": abs(float(ref_vid_out["fake_probability"]) - float(pred_v["fake_probability"])),
                                "img_verdict_match": ref_img_out["verdict"] == pred_i["verdict"],
                                "vid_verdict_match": ref_vid_out["verdict"] == pred_v["verdict"],
                                "vid_rep_match": ref_vid_out["representative_index"] == pred_v["representative_index"],
                                "img_thr_match": ref_img_out["threshold_used"] == pred_i["threshold_used"],
                                "vid_thr_match": ref_vid_out["threshold_used"] == pred_v["threshold_used"],
                            }
                        )

                    # PDF generation timing once per profile
                    t_pdf = time.perf_counter_ns()
                    pdf_bytes = generate_forensic_pdf(
                        filename=f"bench_{profile}.png",
                        sha256="0" * 64,
                        metadata={"status": "metadata_unavailable"},
                        verdict=pred_i["verdict"],
                        fake_probability=float(pred_i["fake_probability"]),
                        threshold_used=float(pred_i["threshold_used"]),
                        review_band=0.05,
                        model_version=pred_i["model_version"],
                        record_id=row_id,
                        media_type="PNG Image",
                        tta_enabled=True,
                        frames_analyzed=1,
                        frames_sampled=1,
                        inference_latency_ms=float(pred_i["latency_ms"]),
                        total_latency_ms=float(tot_i_ms),
                        detector_backend="synthetic_crop",
                        images=(crop_png, act_png, ela_png),
                        detail=f"Phase 12D benchmark ({profile}, threads={eff_threads})",
                        academic_demo=True,
                    )
                    save_pdf(row_id, pdf_bytes, root=tmp_root, preferred_filename=f"bench_{profile}.pdf")
                    pdf_ms_samples.append((time.perf_counter_ns() - t_pdf) / 1_000_000.0)

            rss_after = _rss_mib(proc)
            perf_rows.append(
                {
                    "profile": profile,
                    "effective_threads": eff_threads,
                    "repeats": repeats,
                    "engine_init_ms": round(init_ms_first, 2),
                    "warm_cache_hits": warm_hits,
                    "img_tta_onnx_median_ms": round(float(np.median(img_onnx_ms)), 2),
                    "img_tta_pipeline_median_ms": round(float(np.median(img_total_ms)), 2),
                    "vid8_tta_onnx_median_ms": round(float(np.median(vid_onnx_ms)), 2),
                    "vid8_tta_total_median_ms": round(float(np.median(vid_total_ms)), 2),
                    "cam_ms_last": round(cam_ms, 2),
                    "ela_ms_last": round(ela_ms, 2),
                    "sqlite_write_ms_last": round(db_ms, 2),
                    "pdf_gen_ms": round(pdf_ms_samples[-1], 2),
                    "rss_before_mib": rss_before,
                    "rss_after_mib": rss_after,
                    "rss_delta_mib": round(rss_after - rss_before, 2),
                    "real_face_end_to_end": "pending_no_authorized_local_media",
                }
            )

    engine_mgr.close_all()
    mem_end = _rss_mib(proc)
    peak_mib = round(getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / (1024**2), 2)

    with (out_dir / "desktop_performance.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(perf_rows[0].keys()))
        w.writeheader()
        w.writerows(perf_rows)

    perf_report = {
        "phase": "12D",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hw,
        "os": platform.platform(),
        "onnxruntime": ort.__version__,
        "model_sha256": model_sha,
        "calibration_sha256": cal_sha,
        "video_strategy": "sequential_predict_video_crops",
        "memory_start_mib": mem_start,
        "memory_end_mib": mem_end,
        "memory_growth_mib": round(mem_end - mem_start, 2),
        "peak_process_mib": peak_mib,
        "profiles": perf_rows,
        "real_face_end_to_end_status": "pending_no_authorized_local_media",
    }
    (out_dir / "desktop_performance.json").write_text(json.dumps(perf_report, indent=2), encoding="utf-8")

    cache_report = {
        "phase": "12D",
        "engine_cache_hits": engine_mgr.cache_hits,
        "engine_cache_misses": engine_mgr.cache_misses,
        "face_cropper_cache_hits": cropper_mgr.cache_hits,
        "face_cropper_cache_misses": cropper_mgr.cache_misses,
        "detector_reuse_ms": [round(x, 2) for x in detector_reuse_ms],
        "events": cache_events,
    }
    (out_dir / "resource_cache_report.json").write_text(json.dumps(cache_report, indent=2), encoding="utf-8")

    integration_report = {
        "phase": "12D",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_sha256": model_sha,
        "model_sha_matches_expected": model_sha.lower() == EXPECTED_INT8_SHA256.lower(),
        "calibration_sha256": cal_sha,
        "calibrated_thresholds": bundle["calibrated_thresholds"],
        "video_strategy": "sequential_predict_video_crops",
        "batch_inference_activated": False,
        "production_approved": bool(bundle.get("production_approved", False)),
        "fidelity_checks": fidelity_checks,
        "all_fidelity_checks_exact_match": all(
            c["img_prob_diff"] == 0.0
            and c["vid_prob_diff"] == 0.0
            and c["img_verdict_match"]
            and c["vid_verdict_match"]
            and c["vid_rep_match"]
            and c["img_thr_match"]
            and c["vid_thr_match"]
            for c in fidelity_checks
        ),
    }
    (out_dir / "runtime_integration_report.json").write_text(json.dumps(integration_report, indent=2), encoding="utf-8")

    md = [
        "# ConvFormer-Nano — Phase 12D Desktop Pipeline Benchmark",
        "",
        f"- **Generated (UTC):** `{perf_report['generated_at_utc']}`",
        f"- **Hardware:** `{hw['cpu_name']}` ({hw['physical_cores']}c / {hw['logical_cpus']}t)",
        f"- **ONNX Runtime:** `{ort.__version__}` (`CPUExecutionProvider`, `sequential_predict_video_crops`)",
        f"- **Model SHA-256:** `{model_sha}` (matches expected: `{integration_report['model_sha_matches_expected']}`)",
        f"- **Memory:** start `{mem_start} MiB` → end `{mem_end} MiB` (peak `{peak_mib} MiB`)",
        f"- **Engine Cache:** hits `{engine_mgr.cache_hits}`, misses `{engine_mgr.cache_misses}` | **FaceCropper Cache:** hits `{cropper_mgr.cache_hits}`, misses `{cropper_mgr.cache_misses}`",
        "",
        "| Profile | Threads | Init (ms) | Img TTA ONNX (ms) | Img TTA Pipeline (ms) | Vid-8 TTA ONNX (ms) | Vid-8 TTA Total (ms) | PDF (ms) | RSS After (MiB) | Warm Hits |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in perf_rows:
        md.append(
            f"| `{r['profile']}` | {r['effective_threads']} | {r['engine_init_ms']:.2f} | "
            f"{r['img_tta_onnx_median_ms']:.2f} | {r['img_tta_pipeline_median_ms']:.2f} | "
            f"{r['vid8_tta_onnx_median_ms']:.2f} | {r['vid8_tta_total_median_ms']:.2f} | "
            f"{r['pdf_gen_ms']:.2f} | {r['rss_after_mib']:.1f} | {r['warm_cache_hits']} |"
        )
    md += [
        "",
        "## Scope & Disclosure",
        "",
        "- Inference and pipeline stages use **synthetic 224×224 crops** and a temporary isolated SQLite DB.",
        "- Real authorized face-media end-to-end latency is marked **`pending_no_authorized_local_media`**.",
        "- Experimental `predict_batch_crops()` is **disabled** and never invoked.",
    ]
    (out_dir / "desktop_performance.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"perf": perf_report, "cache": cache_report, "integration": integration_report}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    res = run_benchmark(out_dir=args.out_dir.resolve(), repeats=args.repeats, seed=args.seed)
    print(json.dumps({"integration_ok": res["integration"]["all_fidelity_checks_exact_match"], "peak_mib": res["perf"]["peak_process_mib"], "out_dir": str(args.out_dir.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
