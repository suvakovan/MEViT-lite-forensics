"""Phase 12B — ONNX Runtime CPU Optimization & Hardware-Aware Thread Benchmark.

Benchmarks isolated ONNX Runtime CPU session configurations (intra-op thread sweep,
memory arena, memory pattern, spinning entries, and graph optimization levels)
against the Phase 12A baseline using identical deterministic inputs and isolated
worker subprocesses so memory arenas cannot bleed across configurations.

Does NOT implement single-call video batching, does NOT modify model weights or
calibrated thresholds, and has ZERO torch/torchvision/timm/albumentations imports.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import subprocess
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

from src.data.augmentations import preprocess_for_onnx, preprocess_tta_pair_for_onnx
from src.export.onnx_inference import (
    ONNXDeepfakeEngine,
    get_ort_default_session_options,
    load_and_verify_deployment_bundle,
    resolve_bundle_dir,
    stable_sigmoid,
)

EXPECTED_INT8_SHA256 = "49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240"
DEFAULT_SEED = 42
DEFAULT_RUNS = 20
DEFAULT_WARMUPS = 3
DEFAULT_THREAD_CANDIDATES = (1, 2, 4, 6, 8, 10)
DEFAULT_OUT_DIR = REPO_ROOT / "eval_outputs" / "phase12b"
BASELINE_THREADS = 4

SCENARIO_ORDER = (
    "single_image_no_tta",
    "single_image_flip_tta",
    "video_8frames_no_tta",
    "video_8frames_flip_tta",
)

# Phase 8B-aligned numerical fidelity gates for runtime configuration comparison.
FIDELITY_LIMITS = {
    "max_logit_abs_err": 5e-4,
    "max_prob_abs_err": 1e-4,
    "max_feat_abs_err": 2e-2,
    "min_feat_cos_sim": 0.99999,
    "max_verdict_disagreements": 0,
    "max_representative_frame_disagreements": 0,
    "max_nonfinite_outputs": 0,
    "max_threshold_changes": 0,
}

# Meaningful improvement selection policy thresholds.
MIN_OVERALL_SPEEDUP = 1.03  # >= 3% speedup
MAX_ALLOWED_SCENARIO_REGRESSION_PCT = 5.0  # allow at most 5% slower in any single scenario
MIN_FASTER_ROUNDS = 2  # at least 2 of 3 alternating rounds faster


@dataclass(frozen=True)
class RuntimeConfig:
    config_id: str
    stage: str
    label: str
    intra_threads: int
    inter_threads: int = 1
    graph_optimization_level: str = "ORT_ENABLE_ALL"
    execution_mode: str = "ORT_SEQUENTIAL"
    enable_mem_pattern: bool = True
    enable_cpu_mem_arena: bool = True
    intra_op_allow_spinning: bool | None = None
    inter_op_allow_spinning: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def identity_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True)
        return sha256(payload.encode("utf-8")).hexdigest()[:16]


def sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_synthetic_crops(count: int, seed: int = DEFAULT_SEED) -> list[np.ndarray]:
    """Reuse Phase 12A deterministic uint8 RGB crops of shape (224, 224, 3)."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8) for _ in range(count)]


def make_fidelity_inputs(seed: int = DEFAULT_SEED) -> list[tuple[str, np.ndarray]]:
    """Build deterministic synthetic image suite covering edge and structured patterns."""
    rng = np.random.default_rng(seed + 1000)
    items: list[tuple[str, np.ndarray]] = []

    # 8 Phase 12A random crops (including original & horizontally flipped checks below)
    for idx, crop in enumerate(make_synthetic_crops(8, seed=seed)):
        items.append((f"random_seed42_{idx}", crop))

    items.append(("black", np.zeros((224, 224, 3), dtype=np.uint8)))
    items.append(("white", np.full((224, 224, 3), 255, dtype=np.uint8)))
    items.append(("uniform_gray_128", np.full((224, 224, 3), 128, dtype=np.uint8)))

    # Horizontal & vertical RGB gradients
    lin = np.linspace(0, 255, 224, dtype=np.uint8)
    hgrad = np.zeros((224, 224, 3), dtype=np.uint8)
    hgrad[:, :, 0] = lin[None, :]
    hgrad[:, :, 1] = lin[::-1][None, :]
    hgrad[:, :, 2] = np.linspace(32, 224, 224, dtype=np.uint8)[:, None]
    items.append(("rgb_gradient_hv", hgrad))

    # 8x8 checkerboard pattern
    yy, xx = np.indices((224, 224))
    board = (((yy // 14) + (xx // 14)) % 2).astype(np.uint8) * 255
    checker = np.stack([board, 255 - board, board], axis=-1)
    items.append(("checkerboard", checker))

    # Deterministic independent noise
    items.append(("noise_seed123", rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)))

    # Explicitly flipped variants of the first random crop and gradient
    items.append(("random_seed42_0_hflip", np.ascontiguousarray(items[0][1][:, ::-1, :])))
    items.append(("rgb_gradient_hv_hflip", np.ascontiguousarray(hgrad[:, ::-1, :])))
    return items


def compute_stats(samples_ms: list[float], *, frames_per_call: int = 1) -> dict[str, float]:
    if not samples_ms:
        raise ValueError("samples_ms must be non-empty")
    arr = np.asarray(samples_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    fps = (frames_per_call * 1000.0 / mean_ms) if mean_ms > 0.0 else 0.0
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


def compute_speedup(baseline_ms: float, optimized_ms: float) -> float:
    """Compute speedup multiplier = baseline / optimized."""
    if not (math.isfinite(baseline_ms) and math.isfinite(optimized_ms)) or baseline_ms <= 0.0 or optimized_ms <= 0.0:
        raise ValueError(f"Latencies must be finite and > 0, got baseline={baseline_ms}, optimized={optimized_ms}")
    return float(baseline_ms / optimized_ms)


def compute_latency_reduction_pct(baseline_ms: float, optimized_ms: float) -> float:
    """Compute ((baseline - optimized) / baseline) * 100; preserves negative values for regressions."""
    if not (math.isfinite(baseline_ms) and math.isfinite(optimized_ms)) or baseline_ms <= 0.0:
        raise ValueError(f"Baseline latency must be finite and > 0, got baseline={baseline_ms}, optimized={optimized_ms}")
    return float(((baseline_ms - optimized_ms) / baseline_ms) * 100.0)


def safe_cosine_similarity(ref: np.ndarray, cand: np.ndarray) -> dict[str, Any]:
    """Compute float64 cosine similarity handling zero-norm feature maps safely."""
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(cand, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch in cosine similarity: {a.shape} vs {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return {"cosine": None, "degenerate": True, "both_zero": False, "one_zero": False, "nonfinite": True}
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 and norm_b == 0.0:
        return {"cosine": 1.0, "degenerate": True, "both_zero": True, "one_zero": False, "nonfinite": False}
    if norm_a == 0.0 or norm_b == 0.0:
        return {"cosine": 0.0, "degenerate": True, "both_zero": False, "one_zero": True, "nonfinite": False}
    cos = float(np.dot(a, b) / (norm_a * norm_b))
    cos = max(-1.0, min(1.0, cos))
    return {"cosine": cos, "degenerate": False, "both_zero": False, "one_zero": False, "nonfinite": False}


def evaluate_fidelity_gates(metrics: dict[str, Any], limits: dict[str, Any] = FIDELITY_LIMITS) -> dict[str, Any]:
    """Evaluate Phase 8B-aligned fidelity gates on measured comparison metrics."""
    failures: list[str] = []

    if int(metrics.get("nonfinite_outputs", 0)) > int(limits["max_nonfinite_outputs"]):
        failures.append(f"nonfinite_outputs={metrics.get('nonfinite_outputs')} > {limits['max_nonfinite_outputs']}")

    max_logit = metrics.get("max_logit_abs_err")
    if max_logit is None or not math.isfinite(float(max_logit)) or float(max_logit) > float(limits["max_logit_abs_err"]):
        failures.append(f"max_logit_abs_err={max_logit} > {limits['max_logit_abs_err']}")

    max_prob = metrics.get("max_prob_abs_err")
    if max_prob is None or not math.isfinite(float(max_prob)) or float(max_prob) > float(limits["max_prob_abs_err"]):
        failures.append(f"max_prob_abs_err={max_prob} > {limits['max_prob_abs_err']}")

    max_feat = metrics.get("max_feat_abs_err")
    if max_feat is None or not math.isfinite(float(max_feat)) or float(max_feat) > float(limits["max_feat_abs_err"]):
        failures.append(f"max_feat_abs_err={max_feat} > {limits['max_feat_abs_err']}")

    if int(metrics.get("one_sided_zero_norm_count", 0)) > 0:
        failures.append(f"one_sided_zero_norm_count={metrics.get('one_sided_zero_norm_count')} > 0")

    non_deg_count = int(metrics.get("non_degenerate_feature_comparisons", 0))
    min_cos = metrics.get("min_feat_cos_sim")
    if non_deg_count > 0:
        if min_cos is None or not math.isfinite(float(min_cos)) or float(min_cos) < float(limits["min_feat_cos_sim"]):
            failures.append(f"min_feat_cos_sim={min_cos} < {limits['min_feat_cos_sim']}")

    if int(metrics.get("verdict_disagreements", 0)) > int(limits["max_verdict_disagreements"]):
        failures.append(f"verdict_disagreements={metrics.get('verdict_disagreements')} > 0")

    if int(metrics.get("representative_frame_disagreements", 0)) > int(limits["max_representative_frame_disagreements"]):
        failures.append(
            f"representative_frame_disagreements={metrics.get('representative_frame_disagreements')} > 0"
        )

    if int(metrics.get("threshold_changes", 0)) > int(limits["max_threshold_changes"]):
        failures.append(f"threshold_changes={metrics.get('threshold_changes')} > 0")

    return {"passed": len(failures) == 0, "failures": failures}


def _cpu_model_name() -> str:
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                ],
                text=True,
                timeout=10,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or "unknown"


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


def _parse_threads_arg(raw: str | None, logical_cpus: int) -> tuple[list[int], list[int]]:
    if raw is None or not raw.strip():
        requested = list(DEFAULT_THREAD_CANDIDATES)
    else:
        requested = []
        for token in raw.split(","):
            tok = token.strip()
            if not tok or not tok.isdigit():
                raise ValueError(f"Invalid --threads entry {token!r}; expected comma-separated positive integers")
            val = int(tok)
            if val < 1:
                raise ValueError(f"Thread count must be >= 1, got {val}")
            if val not in requested:
                requested.append(val)
    supported = [t for t in requested if t <= logical_cpus]
    skipped = [t for t in requested if t > logical_cpus]
    return supported, skipped


def build_stage_b_configs(top_threads: list[int], *, quick: bool) -> list[RuntimeConfig]:
    configs: list[RuntimeConfig] = []
    for t in top_threads:
        prefix = f"t{t}"
        configs.append(
            RuntimeConfig(
                config_id=f"{prefix}_baseline_default",
                stage="B",
                label=f"T={t} baseline default (ORT_ENABLE_ALL, ORT_SEQUENTIAL, arena=1, pattern=1, spin=default)",
                intra_threads=t,
            )
        )
        configs.append(
            RuntimeConfig(
                config_id=f"{prefix}_arena_off",
                stage="B",
                label=f"T={t} cpu_mem_arena=False",
                intra_threads=t,
                enable_cpu_mem_arena=False,
            )
        )
        configs.append(
            RuntimeConfig(
                config_id=f"{prefix}_pattern_off",
                stage="B",
                label=f"T={t} mem_pattern=False",
                intra_threads=t,
                enable_mem_pattern=False,
            )
        )
        if not quick:
            configs.append(
                RuntimeConfig(
                    config_id=f"{prefix}_arena_pattern_off",
                    stage="B",
                    label=f"T={t} arena=False, pattern=False",
                    intra_threads=t,
                    enable_cpu_mem_arena=False,
                    enable_mem_pattern=False,
                )
            )
            configs.append(
                RuntimeConfig(
                    config_id=f"{prefix}_spin_intra_on_inter_off",
                    stage="B",
                    label=f"T={t} intra_spin=1, inter_spin=0",
                    intra_threads=t,
                    intra_op_allow_spinning=True,
                    inter_op_allow_spinning=False,
                )
            )
        configs.append(
            RuntimeConfig(
                config_id=f"{prefix}_spin_both_off",
                stage="B",
                label=f"T={t} intra_spin=0, inter_spin=0",
                intra_threads=t,
                intra_op_allow_spinning=False,
                inter_op_allow_spinning=False,
            )
        )
        configs.append(
            RuntimeConfig(
                config_id=f"{prefix}_spin_both_on",
                stage="B",
                label=f"T={t} intra_spin=1, inter_spin=1",
                intra_threads=t,
                intra_op_allow_spinning=True,
                inter_op_allow_spinning=True,
            )
        )
        configs.append(
            RuntimeConfig(
                config_id=f"{prefix}_graph_extended",
                stage="B",
                label=f"T={t} ORT_ENABLE_EXTENDED",
                intra_threads=t,
                graph_optimization_level="ORT_ENABLE_EXTENDED",
            )
        )
        if not quick:
            configs.append(
                RuntimeConfig(
                    config_id=f"{prefix}_graph_basic",
                    stage="B",
                    label=f"T={t} ORT_ENABLE_BASIC",
                    intra_threads=t,
                    graph_optimization_level="ORT_ENABLE_BASIC",
                )
            )
            configs.append(
                RuntimeConfig(
                    config_id=f"{prefix}_graph_disable_all",
                    stage="B",
                    label=f"T={t} ORT_DISABLE_ALL",
                    intra_threads=t,
                    graph_optimization_level="ORT_DISABLE_ALL",
                )
            )
    return configs


def _scenario_median_ratio(result: dict[str, Any], baseline: dict[str, Any]) -> float:
    """Geometric mean of (candidate_median / baseline_median) across the 4 scenarios (<1.0 is faster)."""
    bmap = {s["scenario"]: s["median_ms"] for s in baseline["scenarios"]}
    ratios = [s["median_ms"] / bmap[s["scenario"]] for s in result["scenarios"]]
    return float(np.exp(np.mean(np.log(ratios))))


def _aggregate_median_ms(result: dict[str, Any]) -> float:
    return float(sum(s["median_ms"] for s in result["scenarios"]))


def _aggregate_p95_ms(result: dict[str, Any]) -> float:
    return float(sum(s["p95_ms"] for s in result["scenarios"]))


def select_best_configuration(
    candidates: list[dict[str, Any]],
    *,
    baseline_id: str,
    fidelity_by_id: dict[str, dict[str, Any]],
    round_comparisons: dict[str, list[dict[str, Any]]] | None = None,
    min_overall_speedup: float = MIN_OVERALL_SPEEDUP,
    max_scenario_regression_pct: float = MAX_ALLOWED_SCENARIO_REGRESSION_PCT,
    min_faster_rounds: int = MIN_FASTER_ROUNDS,
) -> dict[str, Any]:
    """Select the best eligible runtime configuration or preserve baseline honestly.

    Rejects any candidate whose numerical fidelity check did not pass.
    """
    by_id = {c["config"]["config_id"]: c for c in candidates}
    if baseline_id not in by_id:
        raise ValueError(f"Baseline config_id {baseline_id!r} missing from candidates")
    baseline = by_id[baseline_id]
    bmap = {s["scenario"]: s for s in baseline["scenarios"]}

    rejected: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []

    for cand in candidates:
        cid = cand["config"]["config_id"]
        if cid == baseline_id:
            continue
        fid = fidelity_by_id.get(cid)
        if fid is None or not fid.get("passed", False):
            rejected.append({"config_id": cid, "reason": "fidelity_failed_or_missing"})
            continue

        # Check worst per-scenario regression based on median latency
        worst_red_pct = min(
            compute_latency_reduction_pct(bmap[s["scenario"]]["median_ms"], s["median_ms"])
            for s in cand["scenarios"]
        )
        if worst_red_pct < -max_scenario_regression_pct:
            rejected.append(
                {
                    "config_id": cid,
                    "reason": f"scenario_regression_{worst_red_pct:.2f}pct_exceeds_-{max_scenario_regression_pct:.1f}pct",
                }
            )
            continue

        # Compute overall median speedup (geometric mean across scenarios)
        ratio = _scenario_median_ratio(cand, baseline)
        speedup = 1.0 / ratio if ratio > 0 else 0.0
        faster_rounds = None
        if round_comparisons is not None:
            if cid not in round_comparisons:
                rejected.append({"config_id": cid, "reason": "not_evaluated_in_stage_c"})
                continue
            rounds = round_comparisons[cid]
            faster_rounds = sum(1 for r in rounds if r.get("candidate_faster", False))
            if faster_rounds < min_faster_rounds:
                rejected.append(
                    {
                        "config_id": cid,
                        "reason": f"inconsistent_across_rounds_{faster_rounds}/{len(rounds)}",
                    }
                )
                continue
            # Use median speedup from Stage C alternating rounds when available
            round_speedups = [float(r["overall_median_speedup"]) for r in rounds]
            speedup = float(np.median(round_speedups))
            worst_red_pct = float(min(r["worst_scenario_reduction_pct"] for r in rounds))
            if worst_red_pct < -max_scenario_regression_pct:
                rejected.append(
                    {
                        "config_id": cid,
                        "reason": f"stage_c_scenario_regression_{worst_red_pct:.2f}pct",
                    }
                )
                continue

        if speedup < min_overall_speedup:
            rejected.append(
                {
                    "config_id": cid,
                    "reason": f"speedup_{speedup:.4f}x_below_min_{min_overall_speedup:.2f}x",
                }
            )
            continue

        eligible.append(
            {
                "config_id": cid,
                "config": cand["config"],
                "overall_median_speedup": speedup,
                "overall_latency_reduction_pct": (1.0 - 1.0 / speedup) * 100.0,
                "worst_scenario_reduction_pct": worst_red_pct,
                "aggregate_p95_ms": _aggregate_p95_ms(cand),
                "peak_process_mib": cand["memory"]["peak_process_mib"],
                "faster_rounds": faster_rounds,
            }
        )

    if not eligible:
        return {
            "selected_config_id": baseline_id,
            "selected_config": baseline["config"],
            "baseline_preserved": True,
            "reason": "no_meaningful_improvement_preserve_baseline",
            "eligible_count": 0,
            "rejected": rejected,
        }

    # Rank by highest median speedup, tie-break by lower aggregate P95 then lower peak RAM
    eligible.sort(key=lambda e: (-e["overall_median_speedup"], e["aggregate_p95_ms"], e["peak_process_mib"]))
    winner = eligible[0]
    return {
        "selected_config_id": winner["config_id"],
        "selected_config": winner["config"],
        "baseline_preserved": False,
        "reason": "repeatable_improvement_with_passed_fidelity",
        "overall_median_speedup": round(winner["overall_median_speedup"], 4),
        "overall_latency_reduction_pct": round(winner["overall_latency_reduction_pct"], 2),
        "worst_scenario_reduction_pct": round(winner["worst_scenario_reduction_pct"], 2),
        "eligible_count": len(eligible),
        "rejected": rejected,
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
    first_t0 = time.perf_counter_ns()
    first_res = fn()
    first_total_ms = (time.perf_counter_ns() - first_t0) / 1_000_000.0
    first_onnx_ms = float(first_res.get("latency_ms", 0.0))

    for _ in range(max(0, warmup - 1)):
        _ = fn()

    total_samples: list[float] = []
    onnx_samples: list[float] = []
    preprocess_samples: list[float] = []
    proc.cpu_percent(interval=None)
    psutil.cpu_percent(interval=None)

    for _ in range(runs):
        t0 = time.perf_counter_ns()
        res = fn()
        dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        onnx_ms = float(res.get("latency_ms", 0.0))
        total_samples.append(float(dt_ms))
        onnx_samples.append(onnx_ms)
        preprocess_samples.append(max(0.0, float(dt_ms - onnx_ms)))

    sys_cpu_pct = round(psutil.cpu_percent(interval=None), 2)
    proc_cpu_pct = round(proc.cpu_percent(interval=None), 2)
    stats = compute_stats(total_samples, frames_per_call=frames_per_call)
    onnx_stats = compute_stats(onnx_samples, frames_per_call=frames_per_call)
    prep_stats = compute_stats(preprocess_samples, frames_per_call=frames_per_call)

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
        "preprocess_mean_ms": prep_stats["mean_ms"],
        "preprocess_median_ms": prep_stats["median_ms"],
        "system_cpu_util_pct": sys_cpu_pct,
        "process_cpu_util_pct": proc_cpu_pct,
        "samples_ms": total_samples,
        "onnx_samples_ms": onnx_samples,
    }


def _run_benchmark_worker(payload_json: str, out_path: Path) -> int:
    """Execute exactly one RuntimeConfig in an isolated process."""
    payload = json.loads(payload_json)
    cfg = RuntimeConfig(**payload["config"])
    model_path = Path(payload["model_path"])
    meta_path = Path(payload["meta_path"]) if payload.get("meta_path") else None
    runs = int(payload["runs"])
    warmups = int(payload["warmups"])
    seed = int(payload["seed"])

    proc = psutil.Process(os.getpid())
    mem_before = round(proc.memory_info().rss / (1024**2), 2)
    t_init = time.perf_counter_ns()
    engine = ONNXDeepfakeEngine(
        model_path,
        meta_path=meta_path,
        intra_threads=cfg.intra_threads,
        inter_threads=cfg.inter_threads,
        graph_optimization_level=cfg.graph_optimization_level,
        execution_mode=cfg.execution_mode,
        enable_mem_pattern=cfg.enable_mem_pattern,
        enable_cpu_mem_arena=cfg.enable_cpu_mem_arena,
        intra_op_allow_spinning=cfg.intra_op_allow_spinning,
        inter_op_allow_spinning=cfg.inter_op_allow_spinning,
    )
    init_ms = (time.perf_counter_ns() - t_init) / 1_000_000.0
    mem_after = round(proc.memory_info().rss / (1024**2), 2)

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
                warmup=warmups,
                runs=runs,
                proc=proc,
            ),
            _benchmark_scenario(
                name="single_image_flip_tta",
                fn=lambda: engine.predict_crop(single_crop, use_tta=True),
                frames_per_call=1,
                warmup=warmups,
                runs=runs,
                proc=proc,
            ),
            _benchmark_scenario(
                name="video_8frames_no_tta",
                fn=lambda: engine.predict_video_crops(crops_8, use_tta=False),
                frames_per_call=8,
                warmup=warmups,
                runs=runs,
                proc=proc,
            ),
            _benchmark_scenario(
                name="video_8frames_flip_tta",
                fn=lambda: engine.predict_video_crops(crops_8, use_tta=True),
                frames_per_call=8,
                warmup=warmups,
                runs=runs,
                proc=proc,
            ),
        ]
    finally:
        engine.close()

    mi = proc.memory_info()
    peak_mib = round(getattr(mi, "peak_wset", mi.rss) / (1024**2), 2)

    result = {
        "config": cfg.to_dict(),
        "providers_used": providers,
        "engine_init_ms": round(init_ms, 3),
        "memory": {
            "before_load_rss_mib": mem_before,
            "after_load_rss_mib": mem_after,
            "load_delta_rss_mib": round(mem_after - mem_before, 2),
            "peak_process_mib": peak_mib,
        },
        "scenarios": scenarios,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


def _collect_fidelity_outputs(engine: ONNXDeepfakeEngine, seed: int) -> dict[str, Any]:
    suite = make_fidelity_inputs(seed=seed)
    images: dict[str, Any] = {}
    for name, crop in suite:
        for tta_flag in (False, True):
            key = f"{name}|tta={int(tta_flag)}"
            batch = preprocess_tta_pair_for_onnx(crop) if tta_flag else preprocess_for_onnx(crop)
            logits, fmaps, _ = engine._run_batch(batch)
            probs = stable_sigmoid(logits[:, 0])
            fake_prob = float(np.mean(probs))
            thr = engine._resolve_threshold(use_tta=tta_flag, kind="image", explicit=None)
            images[key] = {
                "logits": logits,
                "fmaps": fmaps,
                "fake_prob": fake_prob,
                "threshold": thr,
                "verdict": "FAKE" if fake_prob >= thr else "REAL",
            }

    crops_8 = make_synthetic_crops(8, seed=seed)
    videos: dict[str, Any] = {}
    for tta_flag in (False, True):
        vres = engine.predict_video_crops(crops_8, use_tta=tta_flag)
        videos[f"video_8frames|tta={int(tta_flag)}"] = {
            "fake_prob": float(vres["fake_probability"]),
            "threshold": float(vres["threshold_used"]),
            "verdict": vres["verdict"],
            "representative_index": int(vres["representative_index"]),
            "frame_probs": [float(p) for p in vres["frame_probabilities"]],
            "fmaps": np.asarray(vres["feature_maps"], dtype=np.float32),
        }
    return {"images": images, "videos": videos}


def _run_fidelity_worker(payload_json: str, out_path: Path) -> int:
    """Compare baseline config vs a candidate config on identical inputs inside an isolated process."""
    payload = json.loads(payload_json)
    base_cfg = RuntimeConfig(**payload["baseline_config"])
    cand_cfg = RuntimeConfig(**payload["candidate_config"])
    model_path = Path(payload["model_path"])
    meta_path = Path(payload["meta_path"]) if payload.get("meta_path") else None
    seed = int(payload["seed"])

    with ONNXDeepfakeEngine(
        model_path,
        meta_path=meta_path,
        intra_threads=base_cfg.intra_threads,
        inter_threads=base_cfg.inter_threads,
        graph_optimization_level=base_cfg.graph_optimization_level,
        execution_mode=base_cfg.execution_mode,
        enable_mem_pattern=base_cfg.enable_mem_pattern,
        enable_cpu_mem_arena=base_cfg.enable_cpu_mem_arena,
        intra_op_allow_spinning=base_cfg.intra_op_allow_spinning,
        inter_op_allow_spinning=base_cfg.inter_op_allow_spinning,
    ) as ref_engine:
        ref = _collect_fidelity_outputs(ref_engine, seed=seed)

    with ONNXDeepfakeEngine(
        model_path,
        meta_path=meta_path,
        intra_threads=cand_cfg.intra_threads,
        inter_threads=cand_cfg.inter_threads,
        graph_optimization_level=cand_cfg.graph_optimization_level,
        execution_mode=cand_cfg.execution_mode,
        enable_mem_pattern=cand_cfg.enable_mem_pattern,
        enable_cpu_mem_arena=cand_cfg.enable_cpu_mem_arena,
        intra_op_allow_spinning=cand_cfg.intra_op_allow_spinning,
        inter_op_allow_spinning=cand_cfg.inter_op_allow_spinning,
    ) as cand_engine:
        cand = _collect_fidelity_outputs(cand_engine, seed=seed)

    max_logit_err = 0.0
    max_prob_err = 0.0
    max_feat_err = 0.0
    min_feat_cos = 1.0
    non_deg_count = 0
    both_zero_count = 0
    one_zero_count = 0
    nonfinite_count = 0
    verdict_disagreements = 0
    rep_frame_disagreements = 0
    threshold_changes = 0

    for key, r in ref["images"].items():
        c = cand["images"][key]
        if not (np.isfinite(c["logits"]).all() and np.isfinite(c["fmaps"]).all() and math.isfinite(c["fake_prob"])):
            nonfinite_count += 1
            continue
        logit_diff = float(np.max(np.abs(r["logits"].astype(np.float64) - c["logits"].astype(np.float64))))
        prob_diff = abs(float(r["fake_prob"]) - float(c["fake_prob"]))
        feat_diff = float(np.max(np.abs(r["fmaps"].astype(np.float64) - c["fmaps"].astype(np.float64))))
        max_logit_err = max(max_logit_err, logit_diff)
        max_prob_err = max(max_prob_err, prob_diff)
        max_feat_err = max(max_feat_err, feat_diff)
        cos_info = safe_cosine_similarity(r["fmaps"], c["fmaps"])
        if cos_info.get("nonfinite"):
            nonfinite_count += 1
        elif cos_info["both_zero"]:
            both_zero_count += 1
        elif cos_info["one_zero"]:
            one_zero_count += 1
        else:
            non_deg_count += 1
            min_feat_cos = min(min_feat_cos, float(cos_info["cosine"]))
        if r["verdict"] != c["verdict"]:
            verdict_disagreements += 1
        if abs(float(r["threshold"]) - float(c["threshold"])) > 0.0:
            threshold_changes += 1

    for key, r in ref["videos"].items():
        c = cand["videos"][key]
        if not (np.isfinite(c["fmaps"]).all() and math.isfinite(c["fake_prob"])):
            nonfinite_count += 1
            continue
        prob_diff = max(
            abs(float(r["fake_prob"]) - float(c["fake_prob"])),
            max(abs(a - b) for a, b in zip(r["frame_probs"], c["frame_probs"])),
        )
        max_prob_err = max(max_prob_err, prob_diff)
        feat_diff = float(np.max(np.abs(r["fmaps"].astype(np.float64) - c["fmaps"].astype(np.float64))))
        max_feat_err = max(max_feat_err, feat_diff)
        cos_info = safe_cosine_similarity(r["fmaps"], c["fmaps"])
        if cos_info.get("nonfinite"):
            nonfinite_count += 1
        elif cos_info["both_zero"]:
            both_zero_count += 1
        elif cos_info["one_zero"]:
            one_zero_count += 1
        else:
            non_deg_count += 1
            min_feat_cos = min(min_feat_cos, float(cos_info["cosine"]))
        if r["verdict"] != c["verdict"]:
            verdict_disagreements += 1
        if r["representative_index"] != c["representative_index"]:
            rep_frame_disagreements += 1
        if abs(float(r["threshold"]) - float(c["threshold"])) > 0.0:
            threshold_changes += 1

    metrics = {
        "config_id": cand_cfg.config_id,
        "baseline_config_id": base_cfg.config_id,
        "image_cases": len(ref["images"]),
        "video_cases": len(ref["videos"]),
        "real_validation_crops_tested": 0,
        "real_dataset_parity": "not_run_synthetic_only",
        "max_logit_abs_err": max_logit_err,
        "max_prob_abs_err": max_prob_err,
        "max_feat_abs_err": max_feat_err,
        "min_feat_cos_sim": min_feat_cos if non_deg_count > 0 else None,
        "non_degenerate_feature_comparisons": non_deg_count,
        "both_zero_norm_count": both_zero_count,
        "one_sided_zero_norm_count": one_zero_count,
        "nonfinite_outputs": nonfinite_count,
        "verdict_disagreements": verdict_disagreements,
        "representative_frame_disagreements": rep_frame_disagreements,
        "threshold_changes": threshold_changes,
    }
    gate = evaluate_fidelity_gates(metrics)
    metrics["passed"] = gate["passed"]
    metrics["failures"] = gate["failures"]
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return 0


def _invoke_worker(flag: str, payload: dict[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="cfn_p12b_") as tmp:
        out_path = Path(tmp) / "out.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            flag,
            json.dumps(payload),
            "--worker-out",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_path.is_file():
            raise RuntimeError(
                f"Worker {flag} failed (exit={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return json.loads(out_path.read_text(encoding="utf-8"))


def _save_progress(path: Path, progress: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    progress["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(progress, indent=2), encoding="utf-8")


def _load_progress(path: Path, identity: dict[str, Any], resume: bool) -> dict[str, Any]:
    if resume and path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("identity") == identity:
                return data
        except Exception:
            pass
    return {
        "identity": identity,
        "stage_a": {},
        "stage_b": {},
        "fidelity": {},
        "stage_c": {},
        "failed": [],
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _rows_for_csv(
    results: list[dict[str, Any]],
    baseline: dict[str, Any],
    fidelity_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    bmap = {s["scenario"]: s for s in baseline["scenarios"]}
    rows: list[dict[str, Any]] = []
    for res in results:
        cfg = res["config"]
        cid = cfg["config_id"]
        fid = fidelity_by_id.get(cid)
        fid_status = "BASELINE" if cid == baseline["config"]["config_id"] else (
            "PASS" if (fid and fid.get("passed")) else ("FAIL" if fid else "NOT_RUN")
        )
        for s in res["scenarios"]:
            b_med = bmap[s["scenario"]]["median_ms"]
            rows.append(
                {
                    "config_id": cid,
                    "stage": cfg["stage"],
                    "scenario": s["scenario"],
                    "intra_threads": cfg["intra_threads"],
                    "inter_threads": cfg["inter_threads"],
                    "graph_optimization_level": cfg["graph_optimization_level"],
                    "execution_mode": cfg["execution_mode"],
                    "enable_cpu_mem_arena": cfg["enable_cpu_mem_arena"],
                    "enable_mem_pattern": cfg["enable_mem_pattern"],
                    "intra_op_allow_spinning": (
                        "default" if cfg["intra_op_allow_spinning"] is None else str(cfg["intra_op_allow_spinning"])
                    ),
                    "inter_op_allow_spinning": (
                        "default" if cfg["inter_op_allow_spinning"] is None else str(cfg["inter_op_allow_spinning"])
                    ),
                    "mean_ms": round(s["mean_ms"], 3),
                    "median_ms": round(s["median_ms"], 3),
                    "p95_ms": round(s["p95_ms"], 3),
                    "min_ms": round(s["min_ms"], 3),
                    "max_ms": round(s["max_ms"], 3),
                    "std_ms": round(s["std_ms"], 3),
                    "onnx_mean_ms": round(s["onnx_mean_ms"], 3),
                    "preprocess_mean_ms": round(s["preprocess_mean_ms"], 3),
                    "throughput_fps": round(s["throughput_fps"], 3),
                    "process_cpu_util_pct": s["process_cpu_util_pct"],
                    "system_cpu_util_pct": s["system_cpu_util_pct"],
                    "peak_ram_mib": res["memory"]["peak_process_mib"],
                    "engine_init_ms": res["engine_init_ms"],
                    "fidelity_status": fid_status,
                    "speedup_vs_baseline": round(compute_speedup(b_med, s["median_ms"]), 4),
                    "latency_reduction_pct": round(compute_latency_reduction_pct(b_med, s["median_ms"]), 2),
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _format_scenario_table_md(
    results: list[dict[str, Any]],
    baseline: dict[str, Any],
    fidelity_by_id: dict[str, dict[str, Any]],
) -> list[str]:
    bmap = {s["scenario"]: s for s in baseline["scenarios"]}
    lines = [
        "| Config | Threads | Mode | Arena | Pattern | Spin (intra/inter) | Scenario | Mean (ms) | Median (ms) | P95 (ms) | FPS | CPU% | Peak RAM (MiB) | Fidelity | Speedup | Reduction % |",
        "| --- | ---: | --- | :---: | :---: | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for res in results:
        cfg = res["config"]
        cid = cfg["config_id"]
        fid = fidelity_by_id.get(cid)
        fstat = "BASE" if cid == baseline["config"]["config_id"] else ("PASS" if (fid and fid.get("passed")) else ("FAIL" if fid else "N/R"))
        spin_str = f"{'def' if cfg['intra_op_allow_spinning'] is None else int(cfg['intra_op_allow_spinning'])}/{'def' if cfg['inter_op_allow_spinning'] is None else int(cfg['inter_op_allow_spinning'])}"
        for s in res["scenarios"]:
            b_med = bmap[s["scenario"]]["median_ms"]
            spd = compute_speedup(b_med, s["median_ms"])
            red = compute_latency_reduction_pct(b_med, s["median_ms"])
            lines.append(
                f"| `{cid}` | {cfg['intra_threads']} | `{cfg['execution_mode'].replace('ORT_', '')}` | "
                f"{int(cfg['enable_cpu_mem_arena'])} | {int(cfg['enable_mem_pattern'])} | {spin_str} | "
                f"`{s['scenario']}` | {s['mean_ms']:.2f} | {s['median_ms']:.2f} | {s['p95_ms']:.2f} | "
                f"{s['throughput_fps']:.2f} | {s['process_cpu_util_pct']:.1f} | {res['memory']['peak_process_mib']:.1f} | "
                f"{fstat} | {spd:.3f}x | {red:+.2f}% |"
            )
    return lines


def run_optimization(
    *,
    int8_onnx: Path,
    meta_path: Path | None,
    threads_arg: str | None,
    runs: int,
    warmups: int,
    seed: int,
    out_dir: Path,
    quick: bool,
    resume: bool,
) -> dict[str, Any]:
    if runs < 1 or warmups < 1:
        raise ValueError("runs and warmups must be >= 1")
    if not int8_onnx.is_file():
        raise FileNotFoundError(f"ONNX model not found: {int8_onnx}")

    out_dir.mkdir(parents=True, exist_ok=True)
    model_sha = sha256_file(int8_onnx)
    cal_path = int8_onnx.parent / "calibrated_threshold.json"
    cal_sha = sha256_file(cal_path) if cal_path.is_file() else None
    hw = collect_hardware_info()
    ort_defaults = get_ort_default_session_options()
    logical_cpus = int(hw["logical_processors"] or os.cpu_count() or 4)
    supported_threads, skipped_threads = _parse_threads_arg(
        threads_arg if threads_arg else ("1,2,4,8" if quick else "1,2,4,6,8,10"),
        logical_cpus,
    )
    if BASELINE_THREADS not in supported_threads and BASELINE_THREADS <= logical_cpus:
        supported_threads.append(BASELINE_THREADS)
        supported_threads.sort()

    mode_label = "quick" if quick else "full"
    identity = {
        "model_sha256": model_sha,
        "calibration_sha256": cal_sha,
        "ort_version": ort.__version__,
        "seed": seed,
        "runs": runs,
        "warmups": warmups,
        "mode": mode_label,
        "threads": supported_threads,
    }
    progress_path = out_dir / "benchmark_progress.json"
    progress = _load_progress(progress_path, identity, resume=resume)

    def _run_or_resume(bucket: str, cfg: RuntimeConfig) -> dict[str, Any]:
        key = f"{cfg.config_id}:{cfg.identity_hash()}"
        if key in progress[bucket]:
            print(f"  [RESUME] {bucket} / {cfg.config_id}", flush=True)
            return progress[bucket][key]
        print(f"  [RUN]    {bucket} / {cfg.label}", flush=True)
        payload = {
            "config": cfg.to_dict(),
            "model_path": str(int8_onnx),
            "meta_path": str(meta_path) if meta_path else None,
            "runs": runs,
            "warmups": warmups,
            "seed": seed,
        }
        res = _invoke_worker("--worker-config", payload)
        progress[bucket][key] = res
        _save_progress(progress_path, progress)
        return res

    # STAGE A: Thread sweep (baseline runtime options)
    print(f"\n=== Stage A: Thread Sweep ({mode_label}, threads={supported_threads}, skipped={skipped_threads}) ===", flush=True)
    stage_a_results: list[dict[str, Any]] = []
    for t in supported_threads:
        cfg = RuntimeConfig(
            config_id=f"stageA_t{t}",
            stage="A",
            label=f"Thread sweep T={t} (baseline runtime options)",
            intra_threads=t,
        )
        stage_a_results.append(_run_or_resume("stage_a", cfg))

    baseline_a = next(
        (r for r in stage_a_results if r["config"]["intra_threads"] == BASELINE_THREADS),
        stage_a_results[0],
    )
    baseline_id_a = baseline_a["config"]["config_id"]

    # Rank thread counts by geometric mean median ratio (lower is better), tie-break P95
    ranked_a = sorted(
        stage_a_results,
        key=lambda r: (_scenario_median_ratio(r, baseline_a), _aggregate_p95_ms(r)),
    )
    top_threads = [int(r["config"]["intra_threads"]) for r in ranked_a[:2]]
    if not top_threads:
        top_threads = [BASELINE_THREADS]

    # Save Stage A reports immediately
    stage_a_rows = _rows_for_csv(stage_a_results, baseline_a, {})
    _write_csv(out_dir / "runtime_thread_sweep.csv", stage_a_rows)
    (out_dir / "runtime_thread_sweep.json").write_text(
        json.dumps(
            {
                "phase": "12B",
                "stage": "A",
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "hardware": hw,
                "ort_defaults": ort_defaults,
                "supported_threads": supported_threads,
                "skipped_threads": skipped_threads,
                "baseline_config_id": baseline_id_a,
                "top_two_threads": top_threads,
                "results": stage_a_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # STAGE B: Runtime configuration sweep for top 2 thread counts
    print(f"\n=== Stage B: Runtime Config Sweep (top_threads={top_threads}) ===", flush=True)
    stage_b_cfgs = build_stage_b_configs(top_threads, quick=quick)
    baseline_b_cfg = RuntimeConfig(
        config_id=f"t{BASELINE_THREADS}_baseline_default",
        stage="B",
        label=f"T={BASELINE_THREADS} baseline default (ORT_ENABLE_ALL, ORT_SEQUENTIAL, arena=1, pattern=1, spin=default)",
        intra_threads=BASELINE_THREADS,
    )
    if all(c.config_id != baseline_b_cfg.config_id for c in stage_b_cfgs):
        stage_b_cfgs.insert(0, baseline_b_cfg)

    stage_b_results: list[dict[str, Any]] = []
    for cfg in stage_b_cfgs:
        stage_b_results.append(_run_or_resume("stage_b", cfg))

    baseline_b = next(r for r in stage_b_results if r["config"]["config_id"] == baseline_b_cfg.config_id)

    # Numerical fidelity check for every Stage B non-baseline candidate
    print("\n=== Numerical Fidelity Verification ===", flush=True)
    fidelity_by_id: dict[str, dict[str, Any]] = {}
    for res in stage_b_results:
        cid = res["config"]["config_id"]
        if cid == baseline_b_cfg.config_id:
            continue
        fkey = f"{cid}:{RuntimeConfig(**res['config']).identity_hash()}"
        if fkey in progress["fidelity"]:
            print(f"  [RESUME] fidelity / {cid}", flush=True)
            fid = progress["fidelity"][fkey]
        else:
            print(f"  [CHECK]  fidelity / {cid}", flush=True)
            fid = _invoke_worker(
                "--fidelity-worker-config",
                {
                    "baseline_config": baseline_b_cfg.to_dict(),
                    "candidate_config": res["config"],
                    "model_path": str(int8_onnx),
                    "meta_path": str(meta_path) if meta_path else None,
                    "seed": seed,
                },
            )
            progress["fidelity"][fkey] = fid
            _save_progress(progress_path, progress)
        fidelity_by_id[cid] = fid

    (out_dir / "numerical_fidelity.json").write_text(
        json.dumps(
            {
                "phase": "12B",
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "limits": FIDELITY_LIMITS,
                "baseline_config_id": baseline_b_cfg.config_id,
                "real_dataset_parity": "not_run_synthetic_only",
                "note": "Synthetic fidelity suite only; NOT a substitute for full FF++ validation parity.",
                "results": list(fidelity_by_id.values()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    stage_b_rows = _rows_for_csv(stage_b_results, baseline_b, fidelity_by_id)
    _write_csv(out_dir / "runtime_configuration_comparison.csv", stage_b_rows)
    (out_dir / "runtime_configuration_comparison.json").write_text(
        json.dumps(
            {
                "phase": "12B",
                "stage": "B",
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "hardware": hw,
                "ort_defaults": ort_defaults,
                "baseline_config_id": baseline_b_cfg.config_id,
                "results": stage_b_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # STAGE C: 3 independent alternating rounds (baseline vs best eligible candidate)
    ranked_eligible_b = [
        r for r in stage_b_results
        if r["config"]["config_id"] != baseline_b_cfg.config_id
        and fidelity_by_id.get(r["config"]["config_id"], {}).get("passed", False)
    ]
    ranked_eligible_b.sort(key=lambda r: (_scenario_median_ratio(r, baseline_b), _aggregate_p95_ms(r)))

    stage_c_candidates = ranked_eligible_b[:2]
    round_comparisons: dict[str, list[dict[str, Any]]] = {}
    for cand_res in stage_c_candidates:
        cand_cfg = RuntimeConfig(**cand_res["config"])
        cid = cand_cfg.config_id
        print(f"\n=== Stage C: 3 Alternating Validation Rounds ({baseline_b_cfg.config_id} vs {cid}) ===", flush=True)
        rounds_data: list[dict[str, Any]] = []
        for rnd in range(1, 4):
            order = [baseline_b_cfg, cand_cfg] if (rnd % 2 == 1) else [cand_cfg, baseline_b_cfg]
            r_out: dict[str, dict[str, Any]] = {}
            for item in order:
                rkey = f"round{rnd}_{cid}_{item.config_id}:{item.identity_hash()}"
                if rkey in progress["stage_c"]:
                    print(f"  [RESUME] stage_c / round {rnd} / {cid} / {item.config_id}", flush=True)
                    r_out[item.config_id] = progress["stage_c"][rkey]
                else:
                    print(f"  [RUN]    stage_c / round {rnd} / {cid} / {item.config_id}", flush=True)
                    wres = _invoke_worker(
                        "--worker-config",
                        {
                            "config": item.to_dict(),
                            "model_path": str(int8_onnx),
                            "meta_path": str(meta_path) if meta_path else None,
                            "runs": runs,
                            "warmups": warmups,
                            "seed": seed,
                        },
                    )
                    progress["stage_c"][rkey] = wres
                    _save_progress(progress_path, progress)
                    r_out[item.config_id] = wres

            b_r = r_out[baseline_b_cfg.config_id]
            c_r = r_out[cand_cfg.config_id]
            ratio = _scenario_median_ratio(c_r, b_r)
            speedup = 1.0 / ratio if ratio > 0 else 0.0
            bmap = {s["scenario"]: s["median_ms"] for s in b_r["scenarios"]}
            per_sc = {
                s["scenario"]: {
                    "baseline_median_ms": round(bmap[s["scenario"]], 3),
                    "candidate_median_ms": round(s["median_ms"], 3),
                    "speedup": round(compute_speedup(bmap[s["scenario"]], s["median_ms"]), 4),
                    "reduction_pct": round(compute_latency_reduction_pct(bmap[s["scenario"]], s["median_ms"]), 2),
                }
                for s in c_r["scenarios"]
            }
            worst_red = min(v["reduction_pct"] for v in per_sc.values())
            rounds_data.append(
                {
                    "round": rnd,
                    "execution_order": [o.config_id for o in order],
                    "overall_median_speedup": round(speedup, 4),
                    "overall_latency_reduction_pct": round((1.0 - ratio) * 100.0, 2),
                    "worst_scenario_reduction_pct": round(worst_red, 2),
                    "candidate_faster": ratio < 1.0,
                    "per_scenario": per_sc,
                    "baseline_peak_ram_mib": b_r["memory"]["peak_process_mib"],
                    "candidate_peak_ram_mib": c_r["memory"]["peak_process_mib"],
                }
            )
        round_comparisons[cid] = rounds_data

    selection = select_best_configuration(
        stage_b_results,
        baseline_id=baseline_b_cfg.config_id,
        fidelity_by_id=fidelity_by_id,
        round_comparisons=round_comparisons,
    )

    hardware_recommendations = [
        {
            "hardware": hw["cpu_model"],
            "status": "measured_on_this_host",
            "recommended_threads": selection["selected_config"]["intra_threads"],
            "recommended_config_id": selection["selected_config_id"],
            "notes": (
                "Measured directly via Phase 12B isolated-process sweep and 3 alternating Stage C rounds."
            ),
        },
        {
            "hardware": "Intel Core i5-1135G7 (4 cores / 8 logical)",
            "status": "provisional_untested",
            "recommended_threads": 4,
            "recommended_config_id": "automatic_default_resolve_cpu_threads",
            "notes": (
                "Provisional only — target laptop has NOT been benchmarked yet. "
                "Automatic fallback resolves to min(4, max(1, 8 // 2)) = 4; verify with run_phase12b.cmd on target hardware."
            ),
        },
        {
            "hardware": "Hugging Face Spaces 2-vCPU CPU Basic",
            "status": "provisional_untested",
            "recommended_threads": 1,
            "recommended_config_id": "automatic_default_resolve_cpu_threads",
            "notes": (
                "Provisional only — cloud container has NOT been benchmarked. "
                "Automatic fallback resolves to min(4, max(1, 2 // 2)) = 1; benchmark 1 vs 2 threads via CFN_CPU_THREADS."
            ),
        },
    ]

    summary = {
        "schema_version": 1,
        "phase": "12B",
        "mode": mode_label,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hw,
        "software": {
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
            "psutil": psutil.__version__,
            "providers_used": ["CPUExecutionProvider"],
        },
        "ort_defaults": ort_defaults,
        "model": {
            "path": str(int8_onnx),
            "sha256": model_sha,
            "expected_sha256": EXPECTED_INT8_SHA256,
            "checksum_matches_expected": model_sha.lower() == EXPECTED_INT8_SHA256.lower(),
            "calibration_sha256": cal_sha,
        },
        "benchmark_config": {
            "seed": seed,
            "runs": runs,
            "warmups": warmups,
            "supported_threads": supported_threads,
            "skipped_threads": skipped_threads,
            "top_two_threads": top_threads,
        },
        "selection_policy": {
            "min_overall_speedup": MIN_OVERALL_SPEEDUP,
            "max_allowed_scenario_regression_pct": MAX_ALLOWED_SCENARIO_REGRESSION_PCT,
            "min_faster_rounds": MIN_FASTER_ROUNDS,
        },
        "selection": selection,
        "stage_c_rounds": round_comparisons,
        "hardware_recommendations": hardware_recommendations,
        "fidelity_summary": {
            "total_candidates_checked": len(fidelity_by_id),
            "passed": sum(1 for v in fidelity_by_id.values() if v.get("passed")),
            "failed": sum(1 for v in fidelity_by_id.values() if not v.get("passed")),
            "real_dataset_parity": "not_run_synthetic_only",
        },
        "limitations": [
            "Synthetic (224,224,3) uint8 crops only; excludes media decode, face detection, heatmap/ELA, SQLite, and PDF export.",
            f"Measured on {hw['cpu_model']}; does NOT certify Intel Core i5-1135G7 or Hugging Face Spaces.",
            "Single-call video batching is intentionally excluded from Phase 12B (sequential predict_video_crops retained).",
            "Synthetic numerical fidelity does not substitute for full FF++ validation parity.",
        ],
    }

    (out_dir / "optimization_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# ConvFormer-Nano — Phase 12B ONNX Runtime CPU Optimization Summary",
        "",
        f"- **Generated (UTC):** `{summary['generated_at_utc']}`",
        f"- **Mode:** `{mode_label}` (seed `{seed}`, warmup `{warmups}`, timed `{runs}` per scenario, isolated worker processes)",
        f"- **Hardware:** `{hw['cpu_model']}` ({hw['physical_cores']} cores / {hw['logical_processors']} logical, `{hw['total_ram_gib']} GiB` RAM)",
        f"- **Software:** Python `{summary['software']['python']}`, ONNX Runtime `{ort.__version__}`, NumPy `{np.__version__}`, psutil `{psutil.__version__}`",
        f"- **Model SHA-256:** `{model_sha}` (matches expected: `{summary['model']['checksum_matches_expected']}`)",
        "",
        "## Installed ORT Default Options (Before Optimization)",
        "",
        f"- `graph_optimization_level`: `{ort_defaults['graph_optimization_level']}` *(already default — not claimed as new gain)*",
        f"- `execution_mode`: `{ort_defaults['execution_mode']}` *(already default — not claimed as new gain)*",
        f"- `enable_mem_pattern`: `{ort_defaults['enable_mem_pattern']}` *(already default)*",
        f"- `enable_cpu_mem_arena`: `{ort_defaults['enable_cpu_mem_arena']}` *(already default)*",
        f"- `intra_op_num_threads`: `{ort_defaults['intra_op_num_threads']}` (ORT auto; baseline explicitly passed `4`)",
        f"- `inter_op_num_threads`: `{ort_defaults['inter_op_num_threads']}` (ORT auto; baseline explicitly passed `1`)",
        "",
        "## Selected Configuration",
        "",
        f"- **Selected:** `{selection['selected_config_id']}`",
        f"- **Baseline preserved:** `{selection['baseline_preserved']}`",
        f"- **Reason:** `{selection['reason']}`",
        "",
        "## Stage A — Thread Sweep",
        "",
        f"Top two thread counts selected for Stage B: `{top_threads}` (skipped unsupported: `{skipped_threads}`).",
        "",
        *_format_scenario_table_md(stage_a_results, baseline_a, {}),
        "",
        "## Stage B — Runtime Configuration Comparison",
        "",
        *_format_scenario_table_md(stage_b_results, baseline_b, fidelity_by_id),
        "",
    ]

    if round_comparisons:
        md_lines.append("## Stage C — Alternating Validation Rounds")
        md_lines.append("")
        for cid, rounds in round_comparisons.items():
            md_lines.append(f"### `{baseline_b_cfg.config_id}` vs `{cid}`")
            md_lines.append("")
            md_lines.append("| Round | Order | Overall Median Speedup | Reduction % | Worst Scenario Reduction % | Candidate Faster | Base Peak RAM | Cand Peak RAM |")
            md_lines.append("| ---: | --- | ---: | ---: | ---: | :---: | ---: | ---: |")
            for r in rounds:
                md_lines.append(
                    f"| {r['round']} | `{' -> '.join(r['execution_order'])}` | {r['overall_median_speedup']:.4f}x | "
                    f"{r['overall_latency_reduction_pct']:+.2f}% | {r['worst_scenario_reduction_pct']:+.2f}% | "
                    f"{r['candidate_faster']} | {r['baseline_peak_ram_mib']:.1f} | {r['candidate_peak_ram_mib']:.1f} |"
                )
            md_lines.append("")

    md_lines += [
        "## Hardware-Specific Recommendations",
        "",
        "| Hardware | Status | Recommended Threads | Notes |",
        "| --- | --- | ---: | --- |",
    ]
    for rec in hardware_recommendations:
        md_lines.append(f"| `{rec['hardware']}` | `{rec['status']}` | {rec['recommended_threads']} | {rec['notes']} |")

    md_lines += [
        "",
        "## Scope & Limitations",
        "",
        *[f"- {lim}" for lim in summary["limitations"]],
    ]
    (out_dir / "optimization_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int8_onnx", type=Path, default=None, help="Path to mevit_int8.onnx")
    parser.add_argument("--meta_path", type=Path, default=None, help="Path to model_bundle_meta.json")
    parser.add_argument("--threads", type=str, default=None, help="Comma-separated intra-op thread counts")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS, help="Timed iterations per scenario")
    parser.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS, help="Warmup iterations per scenario")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed")
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR, help="Output report directory")
    parser.add_argument("--quick", action="store_true", help="Fast smoke sweep")
    parser.add_argument("--full", action="store_true", help="Full optimization sweep")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing benchmark_progress.json")
    parser.add_argument("--worker-config", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--fidelity-worker-config", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_config is not None:
        if args.worker_out is None:
            raise ValueError("--worker-out required with --worker-config")
        return _run_benchmark_worker(args.worker_config, args.worker_out)
    if args.fidelity_worker_config is not None:
        if args.worker_out is None:
            raise ValueError("--worker-out required with --fidelity-worker-config")
        return _run_fidelity_worker(args.fidelity_worker_config, args.worker_out)

    if args.quick and args.full:
        raise ValueError("Specify at most one of --quick or --full")

    quick = bool(args.quick)
    runs = args.runs
    warmups = args.warmups
    if quick and runs == DEFAULT_RUNS:
        runs = 5
    if quick and warmups == DEFAULT_WARMUPS:
        warmups = 2

    if args.int8_onnx is not None:
        onnx_path = args.int8_onnx.resolve()
        meta_path = args.meta_path.resolve() if args.meta_path else (onnx_path.parent / "model_bundle_meta.json")
        if not meta_path.is_file():
            meta_path = None
    else:
        bdir = resolve_bundle_dir(REPO_ROOT)
        bundle = load_and_verify_deployment_bundle(bdir, project_root=REPO_ROOT, verify_session=False)
        if not bundle["ready"]:
            raise RuntimeError(f"Deployment bundle not ready: {bundle['errors']}")
        onnx_path = Path(bundle["model_path"])
        meta_path = Path(bundle["meta_path"])

    summary = run_optimization(
        int8_onnx=onnx_path,
        meta_path=meta_path,
        threads_arg=args.threads,
        runs=runs,
        warmups=warmups,
        seed=args.seed,
        out_dir=args.out_dir.resolve(),
        quick=quick,
        resume=not args.no_resume,
    )
    print("\n=== Phase 12B Summary ===", flush=True)
    print(json.dumps(summary["selection"], indent=2), flush=True)
    print(f"Reports written to: {args.out_dir.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
