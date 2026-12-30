"""Phase 12C — Single-Call Batch Video Inference, Micro-Batch & Numerical Fidelity Benchmark.

Compares four execution strategies on identical deterministic 224x224 uint8 RGB crops:
  A. sequential  — existing ONNXDeepfakeEngine.predict_video_crops (8 session calls)
  B. microbatch2 — experimental chunks of 2 frames via predict_batch_crops (4 calls)
  C. microbatch4 — experimental chunks of 4 frames via predict_batch_crops (2 calls)
  D. full_batch8 — experimental single-call batch via predict_batch_crops (1 call)

Measures numerical fidelity against sequential (evidence_frame="highest_prob"),
batch composition sensitivity, repeatability, memory, CPU%, and alternating multi-round
latency across 4 and 8 threads in isolated worker subprocesses.

Does NOT modify model weights, thresholds, or Streamlit behavior.
ZERO torch, torchvision, timm, or albumentations imports.
"""

from __future__ import annotations

import argparse
import csv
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
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort
import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.augmentations import preprocess_for_onnx, preprocess_tta_pair_for_onnx
from src.explain.gradcam_ela import generate_activation_cam_overlay
from src.export.onnx_inference import (
    ONNXDeepfakeEngine,
    load_and_verify_deployment_bundle,
    resolve_bundle_dir,
    stable_sigmoid,
)

EXPECTED_INT8_SHA256 = "49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240"
DEFAULT_SEED = 42
DEFAULT_WARMUP = 3
DEFAULT_RUNS = 20
DEFAULT_ROUNDS = 3
DEFAULT_THREADS = (4, 8)
DEFAULT_OUT_DIR = REPO_ROOT / "eval_outputs" / "phase12c"

STRATEGIES = (
    ("sequential", None),
    ("microbatch2", 2),
    ("microbatch4", 4),
    ("full_batch8", 8),
)

FIDELITY_LIMITS = {
    "max_logit_abs_err": 5e-4,
    "max_prob_abs_err": 1e-4,
    "max_feat_abs_err": 2e-2,
    "min_feat_cos_sim": 0.99999,
    "max_verdict_disagreements": 0,
    "max_threshold_changes": 0,
    "max_nonfinite_outputs": 0,
}


def sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_synthetic_crops(count: int, seed: int = DEFAULT_SEED) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8) for _ in range(count)]


def make_fidelity_families(seed: int = DEFAULT_SEED) -> dict[str, list[np.ndarray]]:
    """Build deterministic input families covering edge, contrast, mixed, duplicate, and reordered batches."""
    rng = np.random.default_rng(seed)
    rand_8 = [rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8) for _ in range(8)]

    black = np.zeros((224, 224, 3), dtype=np.uint8)
    white = np.full((224, 224, 3), 255, dtype=np.uint8)
    gray = np.full((224, 224, 3), 128, dtype=np.uint8)

    lin = np.linspace(0, 255, 224, dtype=np.uint8)
    grad_h = np.stack([np.broadcast_to(lin[None, :], (224, 224)), np.broadcast_to(lin[::-1][None, :], (224, 224)), np.broadcast_to(lin[:, None], (224, 224))], axis=-1).copy()

    yy, xx = np.indices((224, 224))
    board = (((yy // 14) + (xx // 14)) % 2).astype(np.uint8) * 255
    checker = np.stack([board, 255 - board, board], axis=-1)

    high_contrast = np.where(rand_8[0] >= 128, 255, 0).astype(np.uint8)
    low_contrast = np.clip((rand_8[1].astype(np.int16) // 16) + 120, 0, 255).astype(np.uint8)

    mixed_brightness = [
        black,
        np.full((224, 224, 3), 32, dtype=np.uint8),
        low_contrast,
        gray,
        grad_h,
        checker,
        high_contrast,
        white,
    ]
    duplicates = [rand_8[0].copy() for _ in range(8)]
    reordered = list(reversed(rand_8))

    return {
        "random_seed42": rand_8,
        "black_8": [black.copy() for _ in range(8)],
        "white_8": [white.copy() for _ in range(8)],
        "uniform_gray_8": [gray.copy() for _ in range(8)],
        "rgb_gradients_8": [np.roll(grad_h, shift=i * 16, axis=1).copy() for i in range(8)],
        "checkerboard_8": [np.roll(checker, shift=i * 7, axis=0).copy() for i in range(8)],
        "high_contrast_8": [np.where(c >= 128, 255, 0).astype(np.uint8) for c in rand_8],
        "low_contrast_8": [np.clip((c.astype(np.int16) // 16) + 120, 0, 255).astype(np.uint8) for c in rand_8],
        "mixed_brightness_8": mixed_brightness,
        "duplicates_8": duplicates,
        "reordered_8": reordered,
    }


def run_microbatch_strategy(
    engine: ONNXDeepfakeEngine,
    crops: Sequence[np.ndarray],
    *,
    chunk_size: int,
    use_tta: bool,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Execute experimental micro-batch strategy with equal per-frame weighting and global rep index."""
    t_start = time.perf_counter_ns()
    crop_list = list(crops)
    n_total = len(crop_list)
    if n_total < 1:
        raise ValueError("crops must be non-empty")
    if chunk_size < 1 or chunk_size > 8:
        raise ValueError(f"chunk_size must be in [1, 8], got {chunk_size}")

    all_frame_probs: list[float] = []
    all_logits: list[np.ndarray] = []
    rep_prob = -1.0
    rep_idx = 0
    rep_fmaps: np.ndarray | None = None
    total_onnx_ms = 0.0
    total_prep_ms = 0.0
    total_agg_ms = 0.0
    session_calls = 0
    thr_used: float | None = None
    tensor_batch_sizes: list[int] = []

    offset = 0
    while offset < n_total:
        chunk = crop_list[offset : offset + chunk_size]
        res = engine.predict_batch_crops(chunk, use_tta=use_tta, threshold=threshold)
        session_calls += int(res["session_calls"])
        tensor_batch_sizes.append(int(res["tensor_batch_size"]))
        total_onnx_ms += float(res["latency_ms"])
        total_prep_ms += float(res["preprocess_ms"])
        total_agg_ms += float(res["aggregation_ms"])
        if thr_used is None:
            thr_used = float(res["threshold_used"])
        elif abs(thr_used - float(res["threshold_used"])) > 0.0:
            raise RuntimeError("Inconsistent threshold across micro-batches")

        all_logits.append(np.asarray(res["logits"], dtype=np.float32))
        for local_i, p in enumerate(res["frame_probabilities"]):
            pf = float(p)
            all_frame_probs.append(pf)
            if pf > rep_prob:
                rep_prob = pf
                rep_idx = offset + local_i
                # Extract exact matching feature map slice if local_i is that chunk's representative
                if local_i == int(res["representative_index"]):
                    rep_fmaps = np.asarray(res["feature_maps"], dtype=np.float32)
        offset += len(chunk)

    assert thr_used is not None
    t_fin = time.perf_counter_ns()
    mean_prob = float(np.mean(all_frame_probs))
    verdict = "FAKE" if mean_prob >= thr_used else "REAL"
    concat_logits = np.concatenate(all_logits, axis=0)
    runtime_ms = (t_fin - t_start) / 1_000_000.0
    agg_ms = total_agg_ms + max(0.0, runtime_ms - (total_onnx_ms + total_prep_ms + total_agg_ms))

    return {
        "status": "ok",
        "verdict": verdict,
        "fake_probability": mean_prob,
        "threshold_used": thr_used,
        "frame_probabilities": all_frame_probs,
        "frame_count": n_total,
        "representative_index": rep_idx,
        "evidence_selection_mode": "highest_prob",
        "evidence_fake_probability": float(all_frame_probs[rep_idx]),
        "feat_map": rep_fmaps[:1] if rep_fmaps is not None else None,
        "feature_maps": rep_fmaps,
        "logits": concat_logits,
        "latency_ms": total_onnx_ms,
        "runtime_ms": runtime_ms,
        "preprocess_ms": total_prep_ms,
        "aggregation_ms": agg_ms,
        "tensor_batch_size": max(tensor_batch_sizes),
        "tensor_batch_sizes": tensor_batch_sizes,
        "session_calls": session_calls,
        "tta_enabled": bool(use_tta),
        "model_version": engine.model_version,
    }


def _run_sequential_ref(
    engine: ONNXDeepfakeEngine,
    crops: Sequence[np.ndarray],
    *,
    use_tta: bool,
) -> dict[str, Any]:
    """Run existing sequential predict_video_crops with highest_prob and capture exact logits for fidelity."""
    t_start = time.perf_counter_ns()
    crop_list = list(crops)
    res = engine.predict_video_crops(crop_list, use_tta=use_tta, evidence_frame="highest_prob")
    runtime_ms = (time.perf_counter_ns() - t_start) / 1_000_000.0
    res["runtime_ms"] = runtime_ms
    res["session_calls"] = len(crop_list)
    res["tensor_batch_size"] = 2 if use_tta else 1
    res["preprocess_ms"] = max(0.0, runtime_ms - float(res["latency_ms"]))
    res["aggregation_ms"] = 0.0
    return res


def _run_sequential_logits(
    engine: ONNXDeepfakeEngine,
    crops: Sequence[np.ndarray],
    *,
    use_tta: bool,
) -> tuple[np.ndarray, list[np.ndarray]]:
    logits_list: list[np.ndarray] = []
    fmaps_list: list[np.ndarray] = []
    for crop in crops:
        batch = preprocess_tta_pair_for_onnx(crop) if use_tta else preprocess_for_onnx(crop)
        lg, fm, _ = engine._run_batch(batch)
        logits_list.append(lg)
        fmaps_list.append(fm)
    return np.concatenate(logits_list, axis=0), fmaps_list


def safe_cosine_similarity(ref: np.ndarray, cand: np.ndarray) -> dict[str, Any]:
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(cand, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch in cosine similarity: {a.shape} vs {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return {"cosine": None, "degenerate": True, "both_zero": False, "one_zero": False, "nonfinite": True}
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return {"cosine": 1.0, "degenerate": True, "both_zero": True, "one_zero": False, "nonfinite": False}
    if na == 0.0 or nb == 0.0:
        return {"cosine": 0.0, "degenerate": True, "both_zero": False, "one_zero": True, "nonfinite": False}
    cos = max(-1.0, min(1.0, float(np.dot(a, b) / (na * nb))))
    return {"cosine": cos, "degenerate": False, "both_zero": False, "one_zero": False, "nonfinite": False}


def evaluate_fidelity_status(metrics: dict[str, Any], limits: dict[str, Any] = FIDELITY_LIMITS) -> dict[str, Any]:
    failures: list[str] = []
    if int(metrics.get("nonfinite_outputs", 0)) > int(limits["max_nonfinite_outputs"]):
        failures.append(f"nonfinite_outputs={metrics['nonfinite_outputs']}")
    ml = metrics.get("max_logit_abs_err")
    if ml is None or not math.isfinite(float(ml)) or float(ml) > float(limits["max_logit_abs_err"]):
        failures.append(f"max_logit_abs_err={ml} > {limits['max_logit_abs_err']}")
    mp = metrics.get("max_prob_abs_err")
    if mp is None or not math.isfinite(float(mp)) or float(mp) > float(limits["max_prob_abs_err"]):
        failures.append(f"max_prob_abs_err={mp} > {limits['max_prob_abs_err']}")
    mf = metrics.get("max_feat_abs_err")
    if mf is None or not math.isfinite(float(mf)) or float(mf) > float(limits["max_feat_abs_err"]):
        failures.append(f"max_feat_abs_err={mf} > {limits['max_feat_abs_err']}")
    if int(metrics.get("one_sided_zero_norm_count", 0)) > 0:
        failures.append(f"one_sided_zero_norm_count={metrics['one_sided_zero_norm_count']}")
    if int(metrics.get("non_degenerate_feature_comparisons", 0)) > 0:
        mc = metrics.get("min_feat_cos_sim")
        if mc is None or not math.isfinite(float(mc)) or float(mc) < float(limits["min_feat_cos_sim"]):
            failures.append(f"min_feat_cos_sim={mc} < {limits['min_feat_cos_sim']}")
    if int(metrics.get("verdict_disagreements", 0)) > int(limits["max_verdict_disagreements"]):
        failures.append(f"verdict_disagreements={metrics['verdict_disagreements']}")
    if int(metrics.get("threshold_changes", 0)) > int(limits["max_threshold_changes"]):
        failures.append(f"threshold_changes={metrics['threshold_changes']}")
    return {"passed": len(failures) == 0, "failures": failures}


def compute_stats(samples_ms: list[float], *, frames_per_call: int = 8) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    fps = (frames_per_call * 1000.0 / mean_ms) if mean_ms > 0.0 else 0.0
    return {
        "runs": int(arr.size),
        "mean_ms": mean_ms,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "std_ms": float(arr.std(ddof=0)),
        "throughput_fps": float(fps),
    }


def compute_speedup(seq_ms: float, cand_ms: float) -> float:
    return float(seq_ms / cand_ms) if (seq_ms > 0 and cand_ms > 0) else 0.0


def compute_reduction_pct(seq_ms: float, cand_ms: float) -> float:
    return float(((seq_ms - cand_ms) / seq_ms) * 100.0) if seq_ms > 0 else 0.0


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


def _run_fidelity_and_composition(model_path: Path, meta_path: Path | None, threads: int, seed: int, quick: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    families = make_fidelity_families(seed=seed)
    if quick:
        families = {k: families[k] for k in ("random_seed42", "mixed_brightness_8", "black_8", "white_8", "duplicates_8")}

    batch_sizes_n = (1, 2, 4, 8) if quick else (1, 2, 3, 4, 5, 6, 7, 8)
    agg_by_strategy: dict[str, dict[str, Any]] = {}
    heatmap_checks: list[dict[str, Any]] = []

    with ONNXDeepfakeEngine(model_path, meta_path=meta_path, intra_threads=threads) as engine:
        for strat_name, chunk_size in STRATEGIES:
            if chunk_size is None:
                continue
            for tta_flag in (False, True):
                skey = f"{strat_name}|tta={int(tta_flag)}"
                logit_errs: list[float] = []
                prob_errs: list[float] = []
                video_prob_errs: list[float] = []
                feat_errs: list[float] = []
                min_cos = 1.0
                non_deg = 0
                both_zero = 0
                one_zero = 0
                nonfin = 0
                verdict_dis = 0
                rep_changes = 0
                thr_changes = 0
                exact_equal_cases = 0
                total_cases = 0
                worst_case_info: dict[str, Any] = {}
                max_prob_seen = -1.0

                for fam_name, fam_crops in families.items():
                    n_list = (8,) if fam_name != "random_seed42" else batch_sizes_n
                    for n_val in n_list:
                        sub = fam_crops[:n_val]
                        ref_res = engine.predict_video_crops(sub, use_tta=tta_flag, evidence_frame="highest_prob")
                        ref_logits, ref_fmaps_list = _run_sequential_logits(engine, sub, use_tta=tta_flag)
                        cand_res = run_microbatch_strategy(engine, sub, chunk_size=chunk_size, use_tta=tta_flag)
                        total_cases += 1

                        cand_logits = np.asarray(cand_res["logits"], dtype=np.float32)
                        if not (np.isfinite(cand_logits).all() and np.isfinite(cand_res["feature_maps"]).all()):
                            nonfin += 1
                            continue

                        l_diff = np.abs(ref_logits.astype(np.float64) - cand_logits.astype(np.float64))
                        p_diffs = [abs(float(a) - float(b)) for a, b in zip(ref_res["frame_probabilities"], cand_res["frame_probabilities"])]
                        vp_diff = abs(float(ref_res["fake_probability"]) - float(cand_res["fake_probability"]))

                        logit_errs.extend(float(x) for x in l_diff.ravel())
                        prob_errs.extend(p_diffs)
                        video_prob_errs.append(vp_diff)

                        rep_ref = int(ref_res["representative_index"])
                        rep_cand = int(cand_res["representative_index"])
                        if rep_ref != rep_cand:
                            rep_changes += 1
                        if ref_res["verdict"] != cand_res["verdict"]:
                            verdict_dis += 1
                        if abs(float(ref_res["threshold_used"]) - float(cand_res["threshold_used"])) > 0.0:
                            thr_changes += 1

                        # Compare representative feature maps only when indices match; also check aligned index directly
                        f_ref = ref_fmaps_list[rep_cand]
                        f_cand = np.asarray(cand_res["feature_maps"], dtype=np.float32)
                        f_diff = float(np.max(np.abs(f_ref.astype(np.float64) - f_cand.astype(np.float64))))
                        feat_errs.append(f_diff)
                        ci = safe_cosine_similarity(f_ref, f_cand)
                        if ci.get("nonfinite"):
                            nonfin += 1
                        elif ci["both_zero"]:
                            both_zero += 1
                        elif ci["one_zero"]:
                            one_zero += 1
                        else:
                            non_deg += 1
                            min_cos = min(min_cos, float(ci["cosine"]))

                        if float(l_diff.max()) == 0.0 and max(p_diffs) == 0.0 and f_diff == 0.0:
                            exact_equal_cases += 1

                        case_max_p = max(p_diffs)
                        if case_max_p > max_prob_seen:
                            max_prob_seen = case_max_p
                            worst_case_info = {
                                "family": fam_name,
                                "n_frames": n_val,
                                "max_logit_err": float(l_diff.max()),
                                "max_prob_err": case_max_p,
                                "video_prob_err": vp_diff,
                                "feat_max_err": f_diff,
                                "rep_ref": rep_ref,
                                "rep_cand": rep_cand,
                            }

                        # Heatmap compatibility smoke on random_seed42 N=8
                        if fam_name == "random_seed42" and n_val == 8:
                            h_ref = generate_activation_cam_overlay(sub[rep_ref], ref_res["feature_maps"])
                            h_cand = generate_activation_cam_overlay(sub[rep_cand], cand_res["feature_maps"])
                            heatmap_checks.append(
                                {
                                    "strategy": strat_name,
                                    "tta_enabled": tta_flag,
                                    "ref_fmap_shape": list(ref_res["feature_maps"].shape),
                                    "cand_fmap_shape": list(cand_res["feature_maps"].shape),
                                    "rep_match": rep_ref == rep_cand,
                                    "overlay_shape": list(h_cand.shape),
                                    "max_pixel_diff_if_aligned": int(np.max(np.abs(h_ref.astype(np.int16) - h_cand.astype(np.int16)))) if rep_ref == rep_cand else None,
                                }
                            )

                # Repeatability check (run identical batch twice)
                rep_a = run_microbatch_strategy(engine, families["random_seed42"], chunk_size=chunk_size, use_tta=tta_flag)
                rep_b = run_microbatch_strategy(engine, families["random_seed42"], chunk_size=chunk_size, use_tta=tta_flag)
                repeatable_exact = (
                    np.array_equal(rep_a["logits"], rep_b["logits"])
                    and rep_a["frame_probabilities"] == rep_b["frame_probabilities"]
                )

                metrics = {
                    "strategy": strat_name,
                    "chunk_size": chunk_size,
                    "tta_enabled": tta_flag,
                    "threads": threads,
                    "total_cases": total_cases,
                    "exact_equal_cases": exact_equal_cases,
                    "repeatable_exact": bool(repeatable_exact),
                    "max_logit_abs_err": max(logit_errs) if logit_errs else 0.0,
                    "mean_logit_abs_err": float(np.mean(logit_errs)) if logit_errs else 0.0,
                    "max_prob_abs_err": max(prob_errs) if prob_errs else 0.0,
                    "mean_prob_abs_err": float(np.mean(prob_errs)) if prob_errs else 0.0,
                    "max_video_prob_abs_err": max(video_prob_errs) if video_prob_errs else 0.0,
                    "max_feat_abs_err": max(feat_errs) if feat_errs else 0.0,
                    "min_feat_cos_sim": min_cos if non_deg > 0 else None,
                    "non_degenerate_feature_comparisons": non_deg,
                    "both_zero_norm_count": both_zero,
                    "one_sided_zero_norm_count": one_zero,
                    "nonfinite_outputs": nonfin,
                    "verdict_disagreements": verdict_dis,
                    "representative_frame_changes": rep_changes,
                    "threshold_changes": thr_changes,
                    "worst_case": worst_case_info,
                }
                gate = evaluate_fidelity_status(metrics)
                metrics["passed"] = gate["passed"]
                metrics["failures"] = gate["failures"]
                agg_by_strategy[skey] = metrics

        # Batch composition sensitivity: evaluate target frame alone vs paired with extreme contexts
        base_frame = families["random_seed42"][0]
        contexts = {
            "with_black": [base_frame, np.zeros((224, 224, 3), dtype=np.uint8)],
            "with_white": [base_frame, np.full((224, 224, 3), 255, dtype=np.uint8)],
            "with_mixed_8": [base_frame] + families["mixed_brightness_8"][:7],
            "with_random_8": [base_frame] + families["random_seed42"][1:8],
            "with_duplicates_8": [base_frame] * 8,
            "reversed_position_8": list(reversed(families["mixed_brightness_8"][:7])) + [base_frame],
        }
        comp_rows: list[dict[str, Any]] = []
        for tta_flag in (False, True):
            solo = engine.predict_batch_crops([base_frame], use_tta=tta_flag)
            solo_prob = float(solo["frame_probabilities"][0])
            solo_logits = np.asarray(solo["logits"], dtype=np.float64)
            solo_fmaps = np.asarray(solo["feature_maps"], dtype=np.float64)
            for cname, batch_crops in contexts.items():
                pos = len(batch_crops) - 1 if cname == "reversed_position_8" else 0
                out = engine.predict_batch_crops(batch_crops, use_tta=tta_flag)
                b_prob = float(out["frame_probabilities"][pos])
                l_slice = slice(2 * pos, 2 * pos + 2) if tta_flag else slice(pos, pos + 1)
                b_logits = np.asarray(out["logits"][l_slice], dtype=np.float64)
                comp_rows.append(
                    {
                        "context": cname,
                        "tta_enabled": tta_flag,
                        "batch_frames": len(batch_crops),
                        "target_position": pos,
                        "solo_prob": solo_prob,
                        "batched_prob": b_prob,
                        "abs_prob_diff": abs(solo_prob - b_prob),
                        "max_abs_logit_diff": float(np.max(np.abs(solo_logits - b_logits))),
                    }
                )

    fidelity_report = {
        "phase": "12C",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "threads": threads,
        "limits": FIDELITY_LIMITS,
        "real_dataset_parity": "not_run_synthetic_only",
        "note": "Synthetic fidelity suite only; NOT a substitute for full FF++ validation accuracy.",
        "heatmap_compatibility": heatmap_checks,
        "results": list(agg_by_strategy.values()),
    }
    comp_report = {
        "phase": "12C",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "threads": threads,
        "note": "Dynamic Linear INT8 batch composition sensitivity: same target frame evaluated alone vs inside different batches.",
        "max_abs_prob_diff": max(r["abs_prob_diff"] for r in comp_rows),
        "max_abs_logit_diff": max(r["max_abs_logit_diff"] for r in comp_rows),
        "cases": comp_rows,
    }
    return fidelity_report, comp_report


def _run_bench_worker(payload_json: str, out_path: Path) -> int:
    payload = json.loads(payload_json)
    model_path = Path(payload["model_path"])
    meta_path = Path(payload["meta_path"]) if payload.get("meta_path") else None
    strat_name = payload["strategy"]
    chunk_size = payload["chunk_size"]
    threads = int(payload["threads"])
    tta_flag = bool(payload["tta_enabled"])
    runs = int(payload["runs"])
    warmups = int(payload["warmups"])
    seed = int(payload["seed"])

    crops = make_synthetic_crops(8, seed=seed)
    proc = psutil.Process(os.getpid())
    mem_before = round(proc.memory_info().rss / (1024**2), 2)

    with ONNXDeepfakeEngine(model_path, meta_path=meta_path, intra_threads=threads) as engine:
        mem_after_load = round(proc.memory_info().rss / (1024**2), 2)
        if chunk_size is None:
            fn = lambda: _run_sequential_ref(engine, crops, use_tta=tta_flag)
        else:
            fn = lambda: run_microbatch_strategy(engine, crops, chunk_size=chunk_size, use_tta=tta_flag)

        for _ in range(warmups):
            _ = fn()

        total_ms: list[float] = []
        onnx_ms: list[float] = []
        prep_ms: list[float] = []
        agg_ms: list[float] = []
        last_res: dict[str, Any] = {}
        proc.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None)
        for _ in range(runs):
            t0 = time.perf_counter_ns()
            last_res = fn()
            dt = (time.perf_counter_ns() - t0) / 1_000_000.0
            total_ms.append(float(dt))
            onnx_ms.append(float(last_res["latency_ms"]))
            prep_ms.append(float(last_res["preprocess_ms"]))
            agg_ms.append(float(last_res["aggregation_ms"]))
        sys_cpu = round(psutil.cpu_percent(interval=None), 2)
        proc_cpu = round(proc.cpu_percent(interval=None), 2)

    mi = proc.memory_info()
    peak_mib = round(getattr(mi, "peak_wset", mi.rss) / (1024**2), 2)
    stats = compute_stats(total_ms, frames_per_call=8)
    onnx_stats = compute_stats(onnx_ms, frames_per_call=8)
    prep_stats = compute_stats(prep_ms, frames_per_call=8)
    agg_stats = compute_stats(agg_ms, frames_per_call=8)

    result = {
        "strategy": strat_name,
        "chunk_size": chunk_size,
        "valid_frames": 8,
        "tta_enabled": tta_flag,
        "threads": threads,
        "tensor_batch_size": int(last_res["tensor_batch_size"]),
        "session_calls": int(last_res["session_calls"]),
        "threshold_used": float(last_res["threshold_used"]),
        **stats,
        "onnx_mean_ms": onnx_stats["mean_ms"],
        "onnx_median_ms": onnx_stats["median_ms"],
        "preprocess_mean_ms": prep_stats["mean_ms"],
        "aggregation_mean_ms": agg_stats["mean_ms"],
        "process_cpu_util_pct": proc_cpu,
        "system_cpu_util_pct": sys_cpu,
        "ram_before_load_mib": mem_before,
        "ram_after_load_mib": mem_after_load,
        "peak_ram_mib": peak_mib,
        "batch_extra_ram_mib": round(peak_mib - mem_after_load, 2),
        "samples_ms": total_ms,
    }
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


def _invoke_worker(payload: dict[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="cfn_p12c_") as tmp:
        out_path = Path(tmp) / "out.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-config",
            json.dumps(payload),
            "--worker-out",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_path.is_file():
            raise RuntimeError(f"Worker failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
        return json.loads(out_path.read_text(encoding="utf-8"))


def _save_progress(path: Path, progress: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    progress["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(progress, indent=2), encoding="utf-8")


def run_benchmark(
    *,
    model_path: Path,
    meta_path: Path | None,
    threads_list: Sequence[int],
    runs: int,
    warmups: int,
    rounds: int,
    seed: int,
    out_dir: Path,
    quick: bool,
    resume: bool,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_sha = sha256_file(model_path)
    hw_cpu = _cpu_model_name()
    identity = {
        "model_sha256": model_sha,
        "ort_version": ort.__version__,
        "threads": list(threads_list),
        "runs": runs,
        "warmups": warmups,
        "rounds": rounds,
        "seed": seed,
        "mode": "quick" if quick else "full",
    }
    prog_path = out_dir / "benchmark_progress.json"
    if resume and prog_path.is_file():
        try:
            loaded = json.loads(prog_path.read_text(encoding="utf-8"))
            progress = loaded if loaded.get("identity") == identity else None
        except Exception:
            progress = None
    else:
        progress = None
    if progress is None:
        progress = {"identity": identity, "rounds": {}, "updated_at_utc": datetime.now(timezone.utc).isoformat()}

    print(f"\n=== Phase 12C Numerical Fidelity & Composition Sensitivity (threads={threads_list[-1]}) ===", flush=True)
    fid_report, comp_report = _run_fidelity_and_composition(model_path, meta_path, threads=int(threads_list[-1]), seed=seed, quick=quick)
    (out_dir / "batch_fidelity.json").write_text(json.dumps(fid_report, indent=2), encoding="utf-8")
    (out_dir / "batch_composition_analysis.json").write_text(json.dumps(comp_report, indent=2), encoding="utf-8")

    fid_map = {(r["strategy"], bool(r["tta_enabled"])): r for r in fid_report["results"]}

    print(f"\n=== Phase 12C Performance Benchmarks ({rounds} alternating rounds, runs={runs}, warmups={warmups}) ===", flush=True)
    all_round_records: list[dict[str, Any]] = []
    for threads in threads_list:
        for tta_flag in (False, True):
            for rnd in range(1, rounds + 1):
                order = list(STRATEGIES) if (rnd % 2 == 1) else list(reversed(STRATEGIES))
                for strat_name, chunk_size in order:
                    key = f"t{threads}_tta{int(tta_flag)}_r{rnd}_{strat_name}"
                    if key in progress["rounds"]:
                        print(f"  [RESUME] {key}", flush=True)
                        rec = progress["rounds"][key]
                    else:
                        print(f"  [RUN]    {key}", flush=True)
                        rec = _invoke_worker(
                            {
                                "model_path": str(model_path),
                                "meta_path": str(meta_path) if meta_path else None,
                                "strategy": strat_name,
                                "chunk_size": chunk_size,
                                "threads": int(threads),
                                "tta_enabled": tta_flag,
                                "runs": runs,
                                "warmups": warmups,
                                "seed": seed,
                            }
                        )
                        rec["round"] = rnd
                        progress["rounds"][key] = rec
                        _save_progress(prog_path, progress)
                    all_round_records.append(rec)

    # Aggregate across rounds per (threads, tta_enabled, strategy)
    summary_rows: list[dict[str, Any]] = []
    for threads in threads_list:
        for tta_flag in (False, True):
            seq_recs = [r for r in all_round_records if r["threads"] == threads and r["tta_enabled"] == tta_flag and r["strategy"] == "sequential"]
            seq_med_median = float(np.median([r["median_ms"] for r in seq_recs]))
            for strat_name, chunk_size in STRATEGIES:
                recs = [r for r in all_round_records if r["threads"] == threads and r["tta_enabled"] == tta_flag and r["strategy"] == strat_name]
                med_median = float(np.median([r["median_ms"] for r in recs]))
                mean_mean = float(np.mean([r["mean_ms"] for r in recs]))
                med_p95 = float(np.median([r["p95_ms"] for r in recs]))
                mean_fps = float(np.mean([r["throughput_fps"] for r in recs]))
                max_peak_ram = float(max(r["peak_ram_mib"] for r in recs))
                mean_extra_ram = float(np.mean([r["batch_extra_ram_mib"] for r in recs]))
                mean_cpu = float(np.mean([r["process_cpu_util_pct"] for r in recs]))
                mean_onnx = float(np.mean([r["onnx_mean_ms"] for r in recs]))
                mean_prep = float(np.mean([r["preprocess_ms"] if "preprocess_ms" in r else r["preprocess_mean_ms"] for r in recs]))
                mean_agg = float(np.mean([r["aggregation_mean_ms"] for r in recs]))

                if strat_name == "sequential":
                    fid_status = "REFERENCE"
                    max_p_diff = 0.0
                    verdict_dis = 0
                    eligible = True
                else:
                    fr = fid_map[(strat_name, tta_flag)]
                    fid_status = "PASS" if fr["passed"] else "FAIL"
                    max_p_diff = float(fr["max_prob_abs_err"])
                    verdict_dis = int(fr["verdict_disagreements"])
                    eligible = bool(fr["passed"]) and verdict_dis == 0

                summary_rows.append(
                    {
                        "strategy": strat_name,
                        "valid_frames": 8,
                        "tta_enabled": tta_flag,
                        "tensor_batch_size": int(recs[0]["tensor_batch_size"]),
                        "session_calls": int(recs[0]["session_calls"]),
                        "threads": int(threads),
                        "mean_ms": round(mean_mean, 3),
                        "median_ms": round(med_median, 3),
                        "p95_ms": round(med_p95, 3),
                        "onnx_mean_ms": round(mean_onnx, 3),
                        "preprocess_mean_ms": round(mean_prep, 3),
                        "aggregation_mean_ms": round(mean_agg, 3),
                        "fps": round(mean_fps, 3),
                        "cpu_pct": round(mean_cpu, 1),
                        "peak_ram_mib": round(max_peak_ram, 2),
                        "batch_extra_ram_mib": round(mean_extra_ram, 2),
                        "speedup": round(compute_speedup(seq_med_median, med_median), 4),
                        "latency_reduction_pct": round(compute_reduction_pct(seq_med_median, med_median), 2),
                        "max_prob_diff": max_p_diff,
                        "verdict_disagreements": verdict_dis,
                        "fidelity_status": fid_status,
                        "eligibility": "ELIGIBLE" if (eligible and strat_name != "sequential") else ("BASELINE" if strat_name == "sequential" else "INELIGIBLE"),
                    }
                )

    # Save CSVs & JSONs
    with (out_dir / "batch_benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with (out_dir / "batch_memory_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["strategy", "tta_enabled", "threads", "tensor_batch_size", "peak_ram_mib", "batch_extra_ram_mib", "cpu_pct", "median_ms", "fps"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in summary_rows:
            w.writerow({c: r[c] for c in cols})

    (out_dir / "batch_benchmark.json").write_text(
        json.dumps(
            {
                "phase": "12C",
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "hardware": hw_cpu,
                "model_sha256": model_sha,
                "identity": identity,
                "summary_rows": summary_rows,
                "round_records": all_round_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Selection decision: only ELIGIBLE candidates with speedup >= 1.03x across both TTA modes
    eligible_non_seq = [r for r in summary_rows if r["eligibility"] == "ELIGIBLE"]
    if not eligible_non_seq:
        selection = {
            "selected_strategy": "sequential",
            "production_integration_approved": False,
            "reason": "no_batch_strategy_passed_strict_numerical_fidelity_retain_sequential",
            "eligible_strategies": [],
            "rejected_strategies": sorted({r["strategy"] for r in summary_rows if r["eligibility"] == "INELIGIBLE"}),
        }
    else:
        # Must be eligible in BOTH single-pass and Flip-TTA for a given (strategy, threads)
        valid_pairs = []
        for threads in threads_list:
            for strat_name, _ in STRATEGIES:
                if strat_name == "sequential":
                    continue
                pair = [r for r in eligible_non_seq if r["strategy"] == strat_name and r["threads"] == threads]
                if len(pair) == 2:
                    min_spd = min(p["speedup"] for p in pair)
                    if min_spd >= 1.03:
                        valid_pairs.append({"strategy": strat_name, "threads": threads, "min_speedup": min_spd, "rows": pair})
        if valid_pairs:
            valid_pairs.sort(key=lambda x: -x["min_speedup"])
            best = valid_pairs[0]
            selection = {
                "selected_strategy": best["strategy"],
                "selected_threads": best["threads"],
                "min_speedup_across_tta": best["min_speedup"],
                "production_integration_approved": False,
                "reason": "eligible_experimental_winner_not_auto_activated_in_streamlit",
                "eligible_strategies": [f"{p['strategy']}@t{p['threads']}" for p in valid_pairs],
                "rejected_strategies": sorted({r["strategy"] for r in summary_rows if r["eligibility"] == "INELIGIBLE"}),
            }
        else:
            selection = {
                "selected_strategy": "sequential",
                "production_integration_approved": False,
                "reason": "eligible_candidates_did_not_show_repeatable_3pct_speedup_retain_sequential",
                "eligible_strategies": sorted({f"{r['strategy']}@t{r['threads']}" for r in eligible_non_seq}),
                "rejected_strategies": sorted({r["strategy"] for r in summary_rows if r["eligibility"] == "INELIGIBLE"}),
            }

    (out_dir / "batch_selection_report.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    md = [
        "# ConvFormer-Nano — Phase 12C Batch Video Inference & Fidelity Comparison",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Hardware:** `{hw_cpu}` | ONNX Runtime `{ort.__version__}` | NumPy `{np.__version__}`",
        f"- **Model SHA-256:** `{model_sha}` (matches expected: `{model_sha.lower() == EXPECTED_INT8_SHA256.lower()}`)",
        f"- **Selected Strategy:** `{selection['selected_strategy']}` (`{selection['reason']}`)",
        "",
        "| Strategy | Valid frames | TTA | Tensor batch | Calls | Threads | Mean (ms) | Median (ms) | P95 (ms) | FPS | Peak RAM (MiB) | Speedup | Max Prob Diff | Verdict Disag. | Fidelity | Eligibility |",
        "| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for r in summary_rows:
        md.append(
            f"| `{r['strategy']}` | {r['valid_frames']} | {int(r['tta_enabled'])} | {r['tensor_batch_size']} | "
            f"{r['session_calls']} | {r['threads']} | {r['mean_ms']:.2f} | {r['median_ms']:.2f} | {r['p95_ms']:.2f} | "
            f"{r['fps']:.2f} | {r['peak_ram_mib']:.1f} | {r['speedup']:.3f}x | {r['max_prob_diff']:.6g} | "
            f"{r['verdict_disagreements']} | {r['fidelity_status']} | {r['eligibility']} |"
        )
    md += [
        "",
        "## Batch Composition Sensitivity Summary",
        "",
        f"- **Max abs probability diff (solo vs batched target frame):** `{comp_report['max_abs_prob_diff']:.8f}`",
        f"- **Max abs logit diff (solo vs batched target frame):** `{comp_report['max_abs_logit_diff']:.8f}`",
        "",
        "## Limitations & Disclosure",
        "",
        "- Synthetic 224x224 crops only; does NOT establish full FF++ validation accuracy preservation.",
        f"- Measured on `{hw_cpu}`; does NOT certify `Intel Core i5-1135G7` target hardware.",
        "- Batch strategies remain experimental and disabled in `app/streamlit_app.py` during Phase 12C.",
    ]
    (out_dir / "batch_strategy_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"selection": selection, "summary_rows": summary_rows, "fidelity": fid_report, "composition": comp_report}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--int8_onnx", type=Path, default=None)
    p.add_argument("--meta_path", type=Path, default=None)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    p.add_argument("--warmups", type=int, default=DEFAULT_WARMUP)
    p.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--threads", type=str, default="4,8")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--worker-config", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.worker_config is not None:
        if args.worker_out is None:
            raise ValueError("--worker-out required with --worker-config")
        return _run_bench_worker(args.worker_config, args.worker_out)

    if args.quick and args.full:
        raise ValueError("Specify at most one of --quick or --full")

    quick = bool(args.quick)
    runs = 5 if (quick and args.runs == DEFAULT_RUNS) else args.runs
    warmups = 2 if (quick and args.warmups == DEFAULT_WARMUP) else args.warmups
    rounds = 1 if (quick and args.rounds == DEFAULT_ROUNDS) else args.rounds
    threads_list = [int(t.strip()) for t in args.threads.split(",") if t.strip()]

    if args.int8_onnx is not None:
        onnx_path = args.int8_onnx.resolve()
        meta_path = args.meta_path.resolve() if args.meta_path else (onnx_path.parent / "model_bundle_meta.json")
        if not meta_path.is_file():
            meta_path = None
    else:
        bundle = load_and_verify_deployment_bundle(resolve_bundle_dir(REPO_ROOT), project_root=REPO_ROOT, verify_session=False)
        if not bundle["ready"]:
            raise RuntimeError(f"Deployment bundle not ready: {bundle['errors']}")
        onnx_path = Path(bundle["model_path"])
        meta_path = Path(bundle["meta_path"])

    res = run_benchmark(
        model_path=onnx_path,
        meta_path=meta_path,
        threads_list=threads_list,
        runs=runs,
        warmups=warmups,
        rounds=rounds,
        seed=args.seed,
        out_dir=args.out_dir.resolve(),
        quick=quick,
        resume=not args.no_resume,
    )
    print("\n=== Phase 12C Selection Report ===", flush=True)
    print(json.dumps(res["selection"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
