"""Standalone Torch-free CPU latency benchmark CLI for FP32 and INT8 ONNX models."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile
import time
from typing import Any

import numpy as np
import onnxruntime as ort

from src.data.augmentations import preprocess_for_onnx, preprocess_tta_pair_for_onnx
from src.export.onnx_inference import SUPPORTED_INPUT_NAMES, _create_cpu_session

TARGET_LATENCY_MS = 1000.0
TARGET_DEVICE = "Intel Core i5-1135G7 (16GB RAM, Windows, no CUDA GPU)"


def _strict_json(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite float in benchmark JSON: {value!r}")
        return value
    if isinstance(value, np.floating):
        num = float(value)
        if not math.isfinite(num):
            raise ValueError(f"Nonfinite NumPy float in benchmark JSON: {value!r}")
        return num
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (list, tuple)):
        return [_strict_json(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _strict_json(v) for k, v in value.items()}
    raise TypeError(f"Unsupported JSON type: {type(value).__name__}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_strict_json(payload), indent=2, allow_nan=False)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp", encoding="utf-8", newline="") as stream:
        tmp = Path(stream.name)
        stream.write(text)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model_label",
        "model_path",
        "model_size_mib",
        "mode",
        "batch_size",
        "warmup_runs",
        "timed_runs",
        "mean_ms",
        "median_ms",
        "p90_ms",
        "p95_ms",
        "min_ms",
        "max_ms",
        "std_ms",
        "images_per_sec",
        "preprocess_mean_ms",
        "total_mean_ms",
        "execution_provider",
    ]
    with NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp", encoding="utf-8", newline="") as stream:
        tmp = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def summarize_timings(samples_ms: list[float], *, batch_size: int) -> dict[str, float]:
    """Compute strict summary statistics from timed latency samples in milliseconds."""
    if not samples_ms:
        raise ValueError("samples_ms must be non-empty")
    arr = np.asarray(samples_ms, dtype=np.float64)
    if not np.isfinite(arr).all() or (arr < 0.0).any():
        raise ValueError("Timing samples must be finite and nonnegative")
    mean_ms = float(arr.mean())
    if mean_ms <= 0.0:
        ips = 0.0
    else:
        # Note: in both single-pass (batch 1) and Flip-TTA (batch 2), one call scores 1 logical image.
        ips = float(1000.0 / mean_ms)
    return {
        "mean_ms": mean_ms,
        "median_ms": float(np.median(arr)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "std_ms": float(arr.std(ddof=0)),
        "images_per_sec": ips,
        "effective_batch_size": int(batch_size),
    }


def _discover_input_name(session: ort.InferenceSession) -> str:
    inputs = session.get_inputs()
    if len(inputs) != 1 or inputs[0].name not in SUPPORTED_INPUT_NAMES:
        raise ValueError(f"Unsupported ONNX inputs {[i.name for i in inputs]}; expected one of {SUPPORTED_INPUT_NAMES}")
    return inputs[0].name


def _get_cpu_model() -> str:
    proc = platform.processor()
    if proc:
        return proc
    return os.environ.get("PROCESSOR_IDENTIFIER", "unknown")


def benchmark_model(
    model_path: Path,
    *,
    model_label: str,
    warmup_runs: int = 3,
    benchmark_runs: int = 20,
    intra_threads: int = 4,
    inter_threads: int = 1,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Benchmark one ONNX model in single-pass (batch 1) and Flip-TTA (batch 2) on CPU."""
    if warmup_runs < 0 or benchmark_runs < 1:
        raise ValueError("Require warmup_runs >= 0 and benchmark_runs >= 1")
    model_path = Path(model_path)
    model_size_mib = float(model_path.stat().st_size / (1024 * 1024))
    rng = np.random.default_rng(seed)
    crop = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)

    session = _create_cpu_session(model_path, intra_threads=intra_threads, inter_threads=inter_threads)
    try:
        input_name = _discover_input_name(session)
        output_names = [o.name for o in session.get_outputs()]
        provider = session.get_providers()[0]
        rows: list[dict[str, Any]] = []

        for mode, batch_size, prep_fn in (
            ("single_pass", 1, preprocess_for_onnx),
            ("flip_tta", 2, preprocess_tta_pair_for_onnx),
        ):
            for _ in range(warmup_runs):
                warm_batch = prep_fn(crop)
                warm_out = session.run(output_names, {input_name: warm_batch})
                for arr in warm_out:
                    if not np.isfinite(arr).all():
                        raise ValueError(f"Nonfinite output during warmup for {model_label}/{mode}")

            prep_times: list[float] = []
            cls_times: list[float] = []
            for _ in range(benchmark_runs):
                t_p0 = time.perf_counter()
                batch = prep_fn(crop)
                t_p1 = time.perf_counter()
                out = session.run(output_names, {input_name: batch})
                t_p2 = time.perf_counter()
                if not all(np.isfinite(a).all() for a in out):
                    raise ValueError(f"Nonfinite output during benchmark for {model_label}/{mode}")
                prep_times.append((t_p1 - t_p0) * 1000.0)
                cls_times.append((t_p2 - t_p1) * 1000.0)

            stats = summarize_timings(cls_times, batch_size=batch_size)
            prep_mean = float(np.mean(prep_times))
            rows.append(
                {
                    "model_label": model_label,
                    "model_path": model_path.as_posix(),
                    "model_size_mib": round(model_size_mib, 4),
                    "mode": mode,
                    "batch_size": batch_size,
                    "warmup_runs": warmup_runs,
                    "timed_runs": benchmark_runs,
                    "mean_ms": stats["mean_ms"],
                    "median_ms": stats["median_ms"],
                    "p90_ms": stats["p90_ms"],
                    "p95_ms": stats["p95_ms"],
                    "min_ms": stats["min_ms"],
                    "max_ms": stats["max_ms"],
                    "std_ms": stats["std_ms"],
                    "images_per_sec": stats["images_per_sec"],
                    "preprocess_mean_ms": prep_mean,
                    "total_mean_ms": float(stats["mean_ms"] + prep_mean),
                    "execution_provider": provider,
                    "raw_classification_ms": cls_times,
                    "raw_preprocess_ms": prep_times,
                }
            )
        return rows
    finally:
        del session
        gc.collect()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--fp32_onnx", type=Path, default=None, help="Path to mevit_fp32.onnx")
    p.add_argument("--int8_onnx", type=Path, default=None, help="Path to mevit_int8.onnx")
    p.add_argument("--out_dir", type=Path, default=Path("eval_outputs/cpu_benchmark"), help="Output directory")
    p.add_argument("--warmup_runs", type=int, default=3, help="Excluded warmup runs per mode (default: 3)")
    p.add_argument("--benchmark_runs", type=int, default=20, help="Timed runs per mode (default: 20)")
    p.add_argument("--intra_threads", type=int, default=4, help="ORT intra-op threads (default: 4)")
    p.add_argument("--inter_threads", type=int, default=1, help="ORT inter-op threads (default: 1)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic synthetic input seed (default: 42)")
    args = p.parse_args(argv)
    if args.fp32_onnx is None and args.int8_onnx is None:
        p.error("Provide at least one of --fp32_onnx or --int8_onnx")
    if args.fp32_onnx is not None and not args.fp32_onnx.is_file():
        p.error(f"--fp32_onnx not found: {args.fp32_onnx}")
    if args.int8_onnx is not None and not args.int8_onnx.is_file():
        p.error(f"--int8_onnx not found: {args.int8_onnx}")
    if args.warmup_runs < 0:
        p.error("--warmup_runs must be nonnegative")
    if args.benchmark_runs < 1:
        p.error("--benchmark_runs must be positive")
    if args.intra_threads < 1 or args.inter_threads < 1:
        p.error("Thread counts must be positive")
    return args


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    if args.fp32_onnx is not None:
        rows.extend(
            benchmark_model(
                args.fp32_onnx,
                model_label="fp32",
                warmup_runs=args.warmup_runs,
                benchmark_runs=args.benchmark_runs,
                intra_threads=args.intra_threads,
                inter_threads=args.inter_threads,
                seed=args.seed,
            )
        )
    if args.int8_onnx is not None:
        rows.extend(
            benchmark_model(
                args.int8_onnx,
                model_label="int8",
                warmup_runs=args.warmup_runs,
                benchmark_runs=args.benchmark_runs,
                intra_threads=args.intra_threads,
                inter_threads=args.inter_threads,
                seed=args.seed,
            )
        )

    int8_single = next((r for r in rows if r["model_label"] == "int8" and r["mode"] == "single_pass"), None)
    meets_host_target = bool(int8_single["mean_ms"] < TARGET_LATENCY_MS) if int8_single else None

    report = {
        "schema_version": 1,
        "execution_provider": "CPUExecutionProvider",
        "intra_op_num_threads": args.intra_threads,
        "inter_op_num_threads": args.inter_threads,
        "warmup_runs": args.warmup_runs,
        "timed_runs": args.benchmark_runs,
        "target_latency_ms": TARGET_LATENCY_MS,
        "target_device": TARGET_DEVICE,
        "host_hardware": {
            "cpu_model": _get_cpu_model(),
            "logical_cpus": os.cpu_count(),
            "os": platform.platform(),
            "machine": platform.machine(),
        },
        "runtime_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
        },
        "host_int8_single_pass_under_target": meets_host_target,
        "target_laptop_certified": False,
        "scope_note": (
            "Model-only preprocessing + ONNX Runtime classification latency. "
            "Does not represent full end-to-end app latency (media decode, face crop, Grad-CAM, ELA, PDF). "
            f"Results on this host do NOT certify {TARGET_DEVICE}."
        ),
        "results": [
            {k: v for k, v in r.items() if not k.startswith("raw_")}
            for r in rows
        ],
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.out_dir / "cpu_benchmark.json", report)
    _write_csv(args.out_dir / "cpu_benchmark.csv", report["results"])
    return report


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = run_benchmark(args)
    print(json.dumps(_strict_json(report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
