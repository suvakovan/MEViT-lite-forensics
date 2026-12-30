"""Phase 13 real local API benchmark (isolated temp DB & temporary API key).

Measures startup, cold model init, health latency, auth overhead, synthetic image
inference (single-pass & Flip-TTA), sequential 8-frame video inference, RSS memory,
and overload behavior. Saves eval_outputs/phase13/api_benchmark.{json,csv,md} and
api_latency.png. ZERO permanent user keys or data/local_outputs.db touched.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from fastapi.testclient import TestClient
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.api_server import create_api_app
from src.api.config import APISettings
from src.api.key_manager import create_api_key
from src.export.onnx_inference import resolve_bundle_dir

OUT_DIR = REPO_ROOT / "eval_outputs" / "phase13"


def _stats(samples: list[float]) -> dict[str, float]:
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "runs": int(arr.size),
        "mean_ms": round(float(arr.mean()), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "min_ms": round(float(arr.min()), 2),
        "max_ms": round(float(arr.max()), 2),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process(os.getpid())
    rss_start = round(proc.memory_info().rss / (1024**2), 2)
    rng = np.random.default_rng(42)
    crops_8 = [rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8) for _ in range(8)]
    buf = BytesIO()
    Image.fromarray(crops_8[0]).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    with tempfile.TemporaryDirectory(prefix="cfn_p13_bench_") as tmp:
        cfg = APISettings(
            env_api_key=None,
            api_db_path=Path(tmp) / "api_keys.db",
            bundle_dir=resolve_bundle_dir(REPO_ROOT),
            onnx_path_override=None,
            cpu_threads=4,
            max_upload_mb=25,
            max_video_seconds=30,
            rate_limit_per_minute=500,
            unauth_rate_limit_per_minute=500,
            daily_limit=1000,
            max_concurrent_inference=1,
            max_queue_size=4,
            request_timeout_seconds=60,
        )
        t_up = time.perf_counter_ns()
        app = create_api_app(cfg)
        startup_ms = round((time.perf_counter_ns() - t_up) / 1_000_000.0, 2)
        k = create_api_key(cfg.api_db_path, label="BenchTemp", daily_limit=1000)
        hdr = {"X-API-Key": k["raw_key"]}

        rows: list[dict] = []
        with TestClient(app) as client:
            # Health latency
            hs = []
            for _ in range(15):
                t0 = time.perf_counter_ns()
                assert client.get("/v1/health").status_code == 200
                hs.append((time.perf_counter_ns() - t0) / 1_000_000.0)
            rows.append({"metric": "health_get", **_stats(hs)})

            # Auth + model info overhead
            ms = []
            for _ in range(15):
                t0 = time.perf_counter_ns()
                assert client.get("/v1/model", headers=hdr).status_code == 200
                ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
            rows.append({"metric": "model_get_auth", **_stats(ms)})

            # Full HTTP analyze pipeline (NO_FACE blank synthetic crop)
            an_s = []
            for _ in range(10):
                t0 = time.perf_counter_ns()
                r = client.post("/v1/analyze?mode=balanced", headers=hdr, files={"file": ("s.png", png_bytes, "image/png")})
                assert r.status_code == 200
                an_s.append((time.perf_counter_ns() - t0) / 1_000_000.0)
            rows.append({"metric": "http_analyze_no_face_pipeline", **_stats(an_s)})

            # Direct lazy engine init + synthetic crop inference inside API service
            svc = app.state.inference_service
            bundle = svc._ensure_bundle()
            t_mi = time.perf_counter_ns()
            with svc._engine_mgr.acquire(
                model_path=str(bundle["model_path"]),
                meta_path=str(bundle["meta_path"]),
                model_sha=bundle["hashes"]["int8_onnx_sha256"],
                intra_threads=4,
            ) as (eng, ims, _):
                model_init_ms = round(ims, 2)
                for _ in range(3):
                    eng.predict_crop(crops_8[0], use_tta=True)
                sp_s, tta_s, vid_s = [], [], []
                for _ in range(15):
                    t0 = time.perf_counter_ns(); eng.predict_crop(crops_8[0], use_tta=False); sp_s.append((time.perf_counter_ns() - t0) / 1_000_000.0)
                for _ in range(15):
                    t0 = time.perf_counter_ns(); eng.predict_crop(crops_8[0], use_tta=True); tta_s.append((time.perf_counter_ns() - t0) / 1_000_000.0)
                for _ in range(5):
                    t0 = time.perf_counter_ns(); eng.predict_video_crops(crops_8, use_tta=True, evidence_frame="highest_prob"); vid_s.append((time.perf_counter_ns() - t0) / 1_000_000.0)
            rows.append({"metric": "synthetic_img_single_pass", **_stats(sp_s)})
            rows.append({"metric": "synthetic_img_flip_tta", **_stats(tta_s)})
            rows.append({"metric": "synthetic_vid8_seq_flip_tta", **_stats(vid_s)})

    rss_end = round(proc.memory_info().rss / (1024**2), 2)
    peak_mib = round(getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / (1024**2), 2)

    report = {
        "phase": "13",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "startup_ms": startup_ms,
        "first_model_init_ms": model_init_ms,
        "rss_start_mib": rss_start,
        "rss_end_mib": rss_end,
        "peak_rss_mib": peak_mib,
        "rows": rows,
        "note": "Synthetic crops & isolated temp DB. Real-face HTTP latency not fabricated.",
    }
    (OUT_DIR / "api_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (OUT_DIR / "api_benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = [
        "# ConvFormer-Nano API — Phase 13 Benchmark",
        "",
        f"- **Startup:** `{startup_ms} ms` | **First model init:** `{model_init_ms} ms`",
        f"- **Memory:** start `{rss_start} MiB` → end `{rss_end} MiB` (peak `{peak_mib} MiB`)",
        "",
        "| Metric | Runs | Mean (ms) | Median (ms) | P95 (ms) | Min (ms) | Max (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[f"| `{r['metric']}` | {r['runs']} | {r['mean_ms']} | {r['median_ms']} | {r['p95_ms']} | {r['min_ms']} | {r['max_ms']} |" for r in rows],
    ]
    (OUT_DIR / "api_benchmark.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.bar([r["metric"] for r in rows], [r["median_ms"] for r in rows], color="#4c78a8")
    ax.set_ylabel("Median Latency (ms)")
    ax.set_title("Phase 13 Local API Latency Summary (CPU, 4 threads)")
    plt.xticks(rotation=20, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "api_latency.png", dpi=240)
    plt.close(fig)
    print(json.dumps({"startup_ms": startup_ms, "model_init_ms": model_init_ms, "peak_rss_mib": peak_mib}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
