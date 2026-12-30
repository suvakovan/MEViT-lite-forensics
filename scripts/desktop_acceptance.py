"""Phase 12E.1 — Desktop Functional Acceptance, Numerical Parity & Resource Stability.

Executes isolated offline acceptance verification without modifying user scan history,
runtime preferences, model weights, or calibrated thresholds:
  - CPU profile numerical parity (Power Saver, Automatic, Balanced, Performance, Custom)
  - Real authorized media acceptance (if explicitly supplied via --media-dir) + synthetic edge cases
  - Resource stability (100 images, 30 sequential videos, 20 profile switches, repeated evidence/PDF/AppTest)
  - Offline network guard (blocks non-loopback sockets; physical Wi-Fi-off remains PENDING)

Generates 8 reports under eval_outputs/phase12e1/.
ZERO torch, torchvision, timm, or albumentations imports.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import socket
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
from src.data.media import MAX_IMAGE_PIXELS, MAX_UPLOAD_BYTES, sample_video_bytes
from src.db.db_helper import initialize as init_local_storage, list_recent_outputs, save_maps, save_pdf
from src.explain.gradcam_ela import generate_activation_cam_overlay, generate_ela_map, png
from src.explain.integrity import compute_sha256_bytes, inspect_metadata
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
    load_runtime_preferences,
    resolve_effective_threads,
    save_runtime_preferences,
)

EXPECTED_INT8_SHA256 = "49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240"
DEFAULT_OUT_DIR = REPO_ROOT / "eval_outputs" / "phase12e1"
MEDIA_SUBDIRS = ("real", "manipulated", "ai_generated", "videos", "no_face", "invalid")
ALLOWED_MEDIA_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".mp4"}
LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", ""}

PARITY_LIMITS = {
    "max_logit_abs_err": 5e-4,
    "max_prob_abs_err": 1e-4,
    "max_feat_abs_err": 2e-2,
    "min_feat_cos_sim": 0.99999,
}


def make_synthetic_crops(count: int, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8) for _ in range(count)]


def safe_cosine_similarity(ref: np.ndarray, cand: np.ndarray) -> dict[str, Any]:
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(cand, dtype=np.float64).ravel()
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return {"cosine": None, "both_zero": False, "one_zero": False, "nonfinite": True}
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return {"cosine": 1.0, "both_zero": True, "one_zero": False, "nonfinite": False}
    if na == 0.0 or nb == 0.0:
        return {"cosine": 0.0, "both_zero": False, "one_zero": True, "nonfinite": False}
    cos = max(-1.0, min(1.0, float(np.dot(a, b) / (na * nb))))
    return {"cosine": cos, "both_zero": False, "one_zero": False, "nonfinite": False}


def _rss_mib(proc: psutil.Process) -> float:
    return round(proc.memory_info().rss / (1024**2), 2)


def _peak_mib(proc: psutil.Process) -> float:
    mi = proc.memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / (1024**2), 2)


@contextmanager
def block_external_network():
    """Guard against unexpected external socket connections while permitting localhost loopback."""
    attempts: list[str] = []
    orig_connect = socket.socket.connect
    orig_create = socket.create_connection

    def _is_loopback(host: Any) -> bool:
        if host is None:
            return True
        s = str(host).strip().lower()
        return s in LOOPBACK_HOSTS or s.startswith("127.")

    def _guarded_connect(self, address):
        host = address[0] if isinstance(address, tuple) and address else address
        if not _is_loopback(host):
            attempts.append(f"socket.connect:{host}")
            raise OSError(f"External network blocked during offline acceptance: {host}")
        return orig_connect(self, address)

    def _guarded_create(address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) and address else address
        if not _is_loopback(host):
            attempts.append(f"socket.create_connection:{host}")
            raise OSError(f"External network blocked during offline acceptance: {host}")
        return orig_create(address, *args, **kwargs)

    socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
    socket.create_connection = _guarded_create  # type: ignore[assignment]
    try:
        yield attempts
    finally:
        socket.socket.connect = orig_connect  # type: ignore[method-assign]
        socket.create_connection = orig_create  # type: ignore[assignment]


def evaluate_profile_parity(
    model_path: str,
    meta_path: str,
    *,
    logical_cpus: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare all 5 CPU profiles against the 4-thread sequential reference."""
    crops_8 = make_synthetic_crops(8, seed=seed)
    crop_1 = crops_8[0]

    profiles_spec: list[tuple[str, dict[str, Any]]] = [
        ("power_saver", {"schema_version": 1, "profile": "power_saver", "custom_threads": None}),
        ("automatic", {"schema_version": 1, "profile": "automatic", "custom_threads": None}),
        ("balanced", {"schema_version": 1, "profile": "balanced", "custom_threads": None}),
        ("performance", {"schema_version": 1, "profile": "performance", "custom_threads": None}),
        ("custom", {"schema_version": 1, "profile": "custom", "custom_threads": min(6, max(1, logical_cpus))}),
    ]

    # Reference: 4-thread sequential runtime
    with ONNXDeepfakeEngine(model_path, meta_path=meta_path, intra_threads=4) as ref_eng:
        ref_raw_sp, ref_fm_sp, _ = ref_eng._run_batch(preprocess_for_onnx(crop_1))
        ref_raw_tta, ref_fm_tta, _ = ref_eng._run_batch(preprocess_tta_pair_for_onnx(crop_1))
        ref_img_sp = ref_eng.predict_crop(crop_1, use_tta=False)
        ref_img_tta = ref_eng.predict_crop(crop_1, use_tta=True)
        ref_vid_sp = ref_eng.predict_video_crops(crops_8, use_tta=False, evidence_frame="highest_prob")
        ref_vid_tta = ref_eng.predict_video_crops(crops_8, use_tta=True, evidence_frame="highest_prob")

    results: list[dict[str, Any]] = []
    all_passed = True

    for pname, prefs in profiles_spec:
        resolved = resolve_effective_threads(prefs, logical_cpus=logical_cpus)
        thr = int(resolved["effective_threads"])
        with ONNXDeepfakeEngine(model_path, meta_path=meta_path, intra_threads=thr) as eng:
            c_raw_sp, c_fm_sp, _ = eng._run_batch(preprocess_for_onnx(crop_1))
            c_raw_tta, c_fm_tta, _ = eng._run_batch(preprocess_tta_pair_for_onnx(crop_1))
            c_img_sp = eng.predict_crop(crop_1, use_tta=False)
            c_img_tta = eng.predict_crop(crop_1, use_tta=True)
            c_vid_sp = eng.predict_video_crops(crops_8, use_tta=False, evidence_frame="highest_prob")
            c_vid_tta = eng.predict_video_crops(crops_8, use_tta=True, evidence_frame="highest_prob")

        max_logit_err = max(
            float(np.max(np.abs(ref_raw_sp.astype(np.float64) - c_raw_sp.astype(np.float64)))),
            float(np.max(np.abs(ref_raw_tta.astype(np.float64) - c_raw_tta.astype(np.float64)))),
        )
        prob_diffs = [
            abs(float(ref_img_sp["fake_probability"]) - float(c_img_sp["fake_probability"])),
            abs(float(ref_img_tta["fake_probability"]) - float(c_img_tta["fake_probability"])),
            *[abs(float(a) - float(b)) for a, b in zip(ref_vid_sp["frame_probabilities"], c_vid_sp["frame_probabilities"])],
            *[abs(float(a) - float(b)) for a, b in zip(ref_vid_tta["frame_probabilities"], c_vid_tta["frame_probabilities"])],
        ]
        vid_agg_diff = max(
            abs(float(ref_vid_sp["fake_probability"]) - float(c_vid_sp["fake_probability"])),
            abs(float(ref_vid_tta["fake_probability"]) - float(c_vid_tta["fake_probability"])),
        )
        feat_pairs = [
            (ref_fm_sp, c_fm_sp),
            (ref_fm_tta, c_fm_tta),
            (ref_vid_sp["feature_maps"], c_vid_sp["feature_maps"]),
            (ref_vid_tta["feature_maps"], c_vid_tta["feature_maps"]),
        ]
        max_feat_err = max(float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) for a, b in feat_pairs)
        min_cos = 1.0
        zero_norm_events = 0
        nonfinite = 0
        for a, b in feat_pairs:
            ci = safe_cosine_similarity(a, b)
            if ci.get("nonfinite"):
                nonfinite += 1
            elif ci["both_zero"] or ci["one_zero"]:
                zero_norm_events += 1
                if ci["one_zero"]:
                    min_cos = 0.0
            else:
                min_cos = min(min_cos, float(ci["cosine"]))

        verdict_dis = sum(
            [
                ref_img_sp["verdict"] != c_img_sp["verdict"],
                ref_img_tta["verdict"] != c_img_tta["verdict"],
                ref_vid_sp["verdict"] != c_vid_sp["verdict"],
                ref_vid_tta["verdict"] != c_vid_tta["verdict"],
            ]
        )
        rep_changes = sum(
            [
                ref_vid_sp["representative_index"] != c_vid_sp["representative_index"],
                ref_vid_tta["representative_index"] != c_vid_tta["representative_index"],
            ]
        )
        thr_changes = sum(
            [
                abs(ref_img_sp["threshold_used"] - c_img_sp["threshold_used"]) > 0.0,
                abs(ref_img_tta["threshold_used"] - c_img_tta["threshold_used"]) > 0.0,
                abs(ref_vid_sp["threshold_used"] - c_vid_sp["threshold_used"]) > 0.0,
                abs(ref_vid_tta["threshold_used"] - c_vid_tta["threshold_used"]) > 0.0,
            ]
        )
        for pval in (c_img_sp["fake_probability"], c_img_tta["fake_probability"], c_vid_sp["fake_probability"], c_vid_tta["fake_probability"]):
            if not math.isfinite(float(pval)):
                nonfinite += 1

        passed = (
            max_logit_err <= PARITY_LIMITS["max_logit_abs_err"]
            and max(prob_diffs) <= PARITY_LIMITS["max_prob_abs_err"]
            and max_feat_err <= PARITY_LIMITS["max_feat_abs_err"]
            and min_cos >= PARITY_LIMITS["min_feat_cos_sim"]
            and verdict_dis == 0
            and rep_changes == 0
            and thr_changes == 0
            and nonfinite == 0
        )
        if not passed:
            all_passed = False

        results.append(
            {
                "profile": pname,
                "effective_threads": thr,
                "max_logit_abs_err": max_logit_err,
                "max_prob_abs_err": max(prob_diffs),
                "mean_prob_abs_err": float(np.mean(prob_diffs)),
                "max_video_agg_diff": vid_agg_diff,
                "max_feat_abs_err": max_feat_err,
                "min_feat_cos_sim": min_cos,
                "zero_norm_events": zero_norm_events,
                "verdict_disagreements": verdict_dis,
                "representative_frame_changes": rep_changes,
                "threshold_changes": thr_changes,
                "nonfinite_predictions": nonfinite,
                "status": "PASS" if passed else "FAIL",
            }
        )

    return {
        "reference": "sequential_4_threads",
        "limits": PARITY_LIMITS,
        "status": "PASS" if all_passed else "FAIL",
        "profiles": results,
    }


def _discover_authorized_media(media_dir: Path | None) -> list[tuple[str, Path]]:
    """Only inspect explicitly supplied media_dir — never search personal directories."""
    if media_dir is None or not media_dir.is_dir():
        return []
    found: list[tuple[str, Path]] = []
    for sub in MEDIA_SUBDIRS:
        sub_path = media_dir / sub
        if not sub_path.is_dir():
            continue
        for f in sorted(sub_path.iterdir()):
            if f.is_file():
                found.append((sub, f))
    return found


def evaluate_media_acceptance(
    media_dir: Path | None,
    model_path: str,
    meta_path: str,
    model_sha: str,
    *,
    tmp_root: Path,
) -> tuple[list[dict[str, Any]], str]:
    """Run synthetic edge checks plus any explicitly provided authorized media files."""
    rows: list[dict[str, Any]] = []
    init_local_storage(tmp_root)

    # Synthetic invalid-upload checks (always executed safely in memory)
    from PIL import Image
    from io import BytesIO

    def _check_upload_validity(raw: bytes, ext_label: str) -> tuple[bool, str]:
        if len(raw) == 0:
            return False, "empty_file"
        if len(raw) > MAX_UPLOAD_BYTES:
            return False, "oversized_file"
        if ext_label not in ("jpg", "jpeg", "png", "webp", "mp4"):
            return False, "unsupported_extension"
        if ext_label == "mp4":
            return True, "ok_mp4"
        try:
            with Image.open(BytesIO(raw)) as im:
                if im.width * im.height > MAX_IMAGE_PIXELS:
                    return False, "excessive_pixels"
                im.load()
            return True, "ok_image"
        except Exception:
            return False, "corrupted_image"

    for label, payload, ext_lbl, expect_ok in (
        ("synthetic_empty", b"", "jpg", False),
        ("synthetic_corrupt_jpg", b"\xff\xd8\xff\xe0CORRUPT", "jpg", False),
        ("synthetic_unsupported_ext", b"hello", "txt", False),
        ("synthetic_oversized_check", b"0" * (MAX_UPLOAD_BYTES + 1), "png", False),
    ):
        ok, reason = _check_upload_validity(payload, ext_lbl)
        rows.append(
            {
                "category": "synthetic_invalid",
                "media_id": label,
                "ext": ext_lbl,
                "pipeline_status": "PASS" if (ok == expect_ok) else "FAIL",
                "verdict": "REJECTED" if not ok else "ACCEPTED",
                "note": reason,
            }
        )

    authorized = _discover_authorized_media(media_dir)
    if not authorized:
        return rows, "PENDING"

    eng_mgr = EngineResourceManager()
    crop_mgr = FaceCropperManager()
    any_fail = False
    try:
        for idx, (category, fpath) in enumerate(authorized):
            media_id = f"{category}_{idx:03d}"  # Avoid logging personal filenames
            ext = fpath.suffix.lower().lstrip(".")
            raw = fpath.read_bytes()
            valid, reason = _check_upload_validity(raw, ext)
            if category == "invalid":
                ok = not valid
                rows.append({"category": category, "media_id": media_id, "ext": ext, "pipeline_status": "PASS" if ok else "FAIL", "verdict": "REJECTED" if not valid else "UNEXPECTED_ACCEPT", "note": reason})
                if not ok:
                    any_fail = True
                continue
            if not valid:
                rows.append({"category": category, "media_id": media_id, "ext": ext, "pipeline_status": "FAIL", "verdict": "ERROR", "note": reason})
                any_fail = True
                continue
            try:
                sha_hex = compute_sha256_bytes(raw)
                meta = inspect_metadata(raw, filename=f"{media_id}.{ext}")
                if ext == "mp4":
                    frames = [r["frame_rgb"] for r in sample_video_bytes(raw, num_frames=8)["frames"]]
                else:
                    with Image.open(BytesIO(raw)) as im:
                        frames = [np.asarray(im.convert("RGB"), dtype=np.uint8)]
                crops = []
                for fr in frames:
                    det, _, _ = crop_mgr.crop_face("auto", fr, scale=1.3, out_size=224)
                    if det["face_detected"] and det["crop_rgb"] is not None:
                        crops.append(det["crop_rgb"])
                if not crops:
                    save_maps(f"{media_id}.{ext}", sha_hex, "NO_FACE", None, None, None, root=tmp_root)
                    ok = True
                    verdict = "NO_FACE"
                    note = "no_face_correctly_not_mapped_to_real"
                else:
                    with eng_mgr.acquire(model_path=model_path, meta_path=meta_path, model_sha=model_sha, intra_threads=4) as (eng, _, _):
                        if ext == "mp4":
                            pred = eng.predict_video_crops(crops, use_tta=True, evidence_frame="highest_prob")
                            ev_crop = crops[int(pred["representative_index"])]
                        else:
                            pred = eng.predict_crop(crops[0], use_tta=True)
                            ev_crop = crops[0]
                    act_png = png(generate_activation_cam_overlay(ev_crop, pred["feature_maps"], alpha=0.45))
                    ela_png = png(generate_ela_map(ev_crop, jpeg_quality=90, out_size=224))
                    crop_png = png(ev_crop)
                    rid = save_maps(f"{media_id}.{ext}", sha_hex, pred["verdict"], float(pred["fake_probability"]), act_png, ela_png, root=tmp_root, filename_suffix="_activation")
                    pdf_bytes = generate_forensic_pdf(
                        filename=f"{media_id}.{ext}",
                        sha256=sha_hex,
                        metadata=meta,
                        verdict=pred["verdict"],
                        fake_probability=float(pred["fake_probability"]),
                        threshold_used=float(pred["threshold_used"]),
                        review_band=0.05,
                        model_version=pred["model_version"],
                        record_id=rid,
                        media_type="MP4 Video" if ext == "mp4" else f"{ext.upper()} Image",
                        tta_enabled=True,
                        frames_analyzed=len(crops),
                        frames_sampled=len(frames),
                        inference_latency_ms=float(pred["latency_ms"]),
                        total_latency_ms=float(pred["latency_ms"]),
                        detector_backend="auto",
                        images=(crop_png, act_png, ela_png),
                        detail="Phase 12E.1 authorized media check",
                        academic_demo=True,
                    )
                    save_pdf(rid, pdf_bytes, root=tmp_root, preferred_filename=f"{media_id}.pdf")
                    ok = True
                    verdict = str(pred["verdict"])
                    note = f"crops={len(crops)}/{len(frames)}"
                rows.append({"category": category, "media_id": media_id, "ext": ext, "pipeline_status": "PASS" if ok else "FAIL", "verdict": verdict, "note": note})
            except Exception as exc:
                any_fail = True
                rows.append({"category": category, "media_id": media_id, "ext": ext, "pipeline_status": "FAIL", "verdict": "CRASH", "note": type(exc).__name__})
    finally:
        eng_mgr.close_all()

    return rows, ("FAIL" if any_fail else "PASS")


def evaluate_resource_stability(
    model_path: str,
    meta_path: str,
    model_sha: str,
    *,
    logical_cpus: int,
    tmp_root: Path,
    quick: bool,
) -> dict[str, Any]:
    """Stress-test engine reuse, profile switching, evidence/PDF generation, and AppTest reruns."""
    n_img = 10 if quick else 100
    n_vid = 3 if quick else 30
    n_switches = 4 if quick else 20
    n_evidence = 3 if quick else 10
    n_pdf = 2 if quick else 5
    n_reruns = 2 if quick else 5

    proc = psutil.Process(os.getpid())
    rss_initial = _rss_mib(proc)
    crops_8 = make_synthetic_crops(8, seed=42)
    crop_1 = crops_8[0]

    init_local_storage(tmp_root)
    prefs_path = tmp_root / "settings" / "runtime_preferences.json"
    eng_mgr = EngineResourceManager()
    crop_mgr = FaceCropperManager()

    # Warmup (excluded from post-warmup growth measurement)
    with eng_mgr.acquire(model_path=model_path, meta_path=meta_path, model_sha=model_sha, intra_threads=4) as (eng, _, _):
        pred_w = eng.predict_crop(crop_1, use_tta=True)
    rss_after_warmup = _rss_mib(proc)

    # 1. Repeated single-image inference
    for _ in range(n_img):
        with eng_mgr.acquire(model_path=model_path, meta_path=meta_path, model_sha=model_sha, intra_threads=4) as (eng, _, _):
            _ = eng.predict_crop(crop_1, use_tta=True)
    rss_after_images = _rss_mib(proc)

    # 2. Repeated sequential 8-frame video inference
    for _ in range(n_vid):
        with eng_mgr.acquire(model_path=model_path, meta_path=meta_path, model_sha=model_sha, intra_threads=4) as (eng, _, _):
            _ = eng.predict_video_crops(crops_8, use_tta=True, evidence_frame="highest_prob")
    rss_after_videos = _rss_mib(proc)

    # 3. Repeated CPU profile switches + preference persistence
    cycle = ("balanced", "performance", "power_saver", "automatic")
    for i in range(n_switches):
        prof = cycle[i % len(cycle)]
        prefs = {"schema_version": 1, "profile": prof, "custom_threads": None}
        ok_save, _ = save_runtime_preferences(prefs, prefs_path, logical_cpus=logical_cpus)
        assert ok_save
        loaded = load_runtime_preferences(prefs_path, logical_cpus=logical_cpus)
        eff = int(resolve_effective_threads(loaded, logical_cpus=logical_cpus)["effective_threads"])
        with eng_mgr.acquire(model_path=model_path, meta_path=meta_path, model_sha=model_sha, intra_threads=eff) as (eng, _, _):
            _ = eng.predict_crop(crop_1, use_tta=False)
    rss_after_switches = _rss_mib(proc)

    # 4. Repeated evidence + PDF + single SQLite row check
    db_before = len(list_recent_outputs(limit=100, db_path=tmp_root / "data" / "local_outputs.db"))
    last_rid = None
    for i in range(n_evidence):
        act_png = png(generate_activation_cam_overlay(crop_1, pred_w["feature_maps"], alpha=0.45))
        ela_png = png(generate_ela_map(crop_1, jpeg_quality=90, out_size=224))
        if i < n_pdf:
            crop_png = png(crop_1)
            rid = save_maps(f"stab_{i}.png", f"{i:064d}", pred_w["verdict"], float(pred_w["fake_probability"]), act_png, ela_png, root=tmp_root, filename_suffix="_activation")
            last_rid = rid
            pdf_b = generate_forensic_pdf(
                filename=f"stab_{i}.png",
                sha256=f"{i:064d}",
                metadata={"status": "metadata_unavailable"},
                verdict=pred_w["verdict"],
                fake_probability=float(pred_w["fake_probability"]),
                threshold_used=float(pred_w["threshold_used"]),
                review_band=0.05,
                model_version=pred_w["model_version"],
                record_id=rid,
                media_type="PNG Image",
                tta_enabled=True,
                frames_analyzed=1,
                frames_sampled=1,
                inference_latency_ms=float(pred_w["latency_ms"]),
                total_latency_ms=float(pred_w["latency_ms"]),
                detector_backend="synthetic",
                images=(crop_png, act_png, ela_png),
                detail="Phase 12E.1 stability test",
                academic_demo=True,
            )
            save_pdf(rid, pdf_b, root=tmp_root, preferred_filename=f"stab_{i}.pdf")
    db_after = len(list_recent_outputs(limit=100, db_path=tmp_root / "data" / "local_outputs.db"))

    # 5. Repeated detector reuse check
    canvas = np.full((256, 256, 3), 120, dtype=np.uint8)
    for _ in range(3):
        crop_mgr.crop_face("haar", canvas, scale=1.3, out_size=224)

    # 6. Repeated Streamlit AppTest reruns (isolated CONVFORMER_DATA_DIR)
    prev_dd = os.environ.get("CONVFORMER_DATA_DIR")
    prev_dm = os.environ.get("CONVFORMER_DESKTOP_MODE")
    os.environ["CONVFORMER_DATA_DIR"] = str(tmp_root)
    os.environ["CONVFORMER_DESKTOP_MODE"] = "1"
    apptest_ok = True
    try:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"), default_timeout=20)
        for _ in range(n_reruns):
            at.run()
            if at.exception:
                apptest_ok = False
                break
    finally:
        if prev_dd is None:
            os.environ.pop("CONVFORMER_DATA_DIR", None)
        else:
            os.environ["CONVFORMER_DATA_DIR"] = prev_dd
        if prev_dm is None:
            os.environ.pop("CONVFORMER_DESKTOP_MODE", None)
        else:
            os.environ["CONVFORMER_DESKTOP_MODE"] = prev_dm

    # Close active engine cleanly and measure final RSS
    active_sessions_before_close = 1 if eng_mgr.active_key() is not None else 0
    eng_mgr.close_all()
    rss_final = _rss_mib(proc)
    rss_peak = _peak_mib(proc)
    post_warmup_growth = round(rss_after_videos - rss_after_warmup, 2)
    tmp_leftovers = list((tmp_root / "settings").glob("*.tmp"))

    # Check stability (single-slot session, zero duplicate inserts, zero leftover tmp files, AppTest clean)
    passed = (
        active_sessions_before_close == 1
        and eng_mgr.active_key() is None
        and crop_mgr.cache_misses == 1
        and (db_after - db_before) == n_pdf
        and len(tmp_leftovers) == 0
        and apptest_ok
        and post_warmup_growth < 250.0
    )

    return {
        "mode": "quick" if quick else "full",
        "counts": {
            "single_image_calls": n_img,
            "sequential_video_calls": n_vid,
            "profile_switches": n_switches,
            "evidence_generations": n_evidence,
            "pdf_generations": n_pdf,
            "streamlit_reruns": n_reruns,
        },
        "memory_mib": {
            "initial_rss": rss_initial,
            "after_warmup_rss": rss_after_warmup,
            "after_images_rss": rss_after_images,
            "after_videos_rss": rss_after_videos,
            "after_profile_switches_rss": rss_after_switches,
            "final_rss": rss_final,
            "peak_rss": rss_peak,
            "post_warmup_growth_images_videos": post_warmup_growth,
        },
        "cache": {
            "engine_init_count": eng_mgr.cache_misses,
            "engine_cache_hits": eng_mgr.cache_hits,
            "detector_init_count": crop_mgr.cache_misses,
            "detector_cache_hits": crop_mgr.cache_hits,
            "active_sessions_before_close": active_sessions_before_close,
            "active_sessions_after_close": 0 if eng_mgr.active_key() is None else 1,
        },
        "sqlite_rows_inserted": db_after - db_before,
        "sqlite_expected_rows": n_pdf,
        "leftover_temp_files": len(tmp_leftovers),
        "streamlit_reruns_ok": apptest_ok,
        "note": "Retained ONNX Runtime arena memory is normal caching behavior and is NOT automatically flagged as a leak.",
        "status": "PASS" if passed else "FAIL",
    }


def run_acceptance(*, out_dir: Path, media_dir: Path | None, quick: bool) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_and_verify_deployment_bundle(resolve_bundle_dir(REPO_ROOT), project_root=REPO_ROOT, verify_session=False)
    if not bundle["ready"]:
        raise RuntimeError(f"Deployment bundle not ready: {bundle['errors']}")

    model_path = str(bundle["model_path"])
    meta_path = str(bundle["meta_path"])
    model_sha = bundle["hashes"]["int8_onnx_sha256"]
    hw = get_cpu_hardware_info()

    with tempfile.TemporaryDirectory(prefix="cfn_p12e1_") as tmp:
        tmp_root = Path(tmp)
        with block_external_network() as net_attempts:
            parity = evaluate_profile_parity(model_path, meta_path, logical_cpus=hw["logical_cpus"])
            media_rows, real_media_status = evaluate_media_acceptance(
                media_dir, model_path, meta_path, model_sha, tmp_root=tmp_root / "media"
            )
            stability = evaluate_resource_stability(
                model_path, meta_path, model_sha, logical_cpus=hw["logical_cpus"], tmp_root=tmp_root / "stab", quick=quick
            )

    offline_status = "PASS" if len(net_attempts) == 0 else "FAIL"
    offline_report = {
        "phase": "12E.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "external_socket_attempts": net_attempts,
        "software_offline_guard_status": offline_status,
        "physical_wifi_off_status": "PENDING",
        "note": "Manual physical Wi-Fi-off verification has not been executed automatically.",
    }

    flags = {
        "automated_tests_passed": "PENDING",  # Set by pytest/external verification, not hardcoded here
        "synthetic_parity_passed": parity["status"],
        "real_media_acceptance_passed": real_media_status,
        "physical_offline_test_passed": "PENDING",
        "resource_stability_passed": stability["status"],
        "full_ffpp_parity_passed": "PENDING",
        "target_laptop_benchmark_passed": "PENDING",
        "production_approved": bool(bundle.get("production_approved", False)),
    }

    # Write all 8 reports
    (out_dir / "profile_parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    (out_dir / "resource_stability.json").write_text(json.dumps(stability, indent=2), encoding="utf-8")
    (out_dir / "offline_verification.json").write_text(json.dumps(offline_report, indent=2), encoding="utf-8")

    with (out_dir / "media_acceptance.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["category", "media_id", "ext", "pipeline_status", "verdict", "note"])
        w.writeheader()
        w.writerows(media_rows)

    summary = {
        "phase": "12E.1",
        "mode": "quick" if quick else "full",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hw,
        "onnxruntime": ort.__version__,
        "model_sha256": model_sha,
        "model_sha_matches_expected": model_sha.lower() == EXPECTED_INT8_SHA256.lower(),
        "flags": flags,
        "offline_guard_status": offline_status,
        "real_media_files_tested": sum(1 for r in media_rows if r["category"] != "synthetic_invalid"),
    }
    (out_dir / "acceptance_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    full_report = {
        **summary,
        "profile_parity": parity,
        "resource_stability": stability,
        "offline": offline_report,
        "media_rows": media_rows,
    }
    (out_dir / "desktop_acceptance.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    checklist = [
        "# ConvFormer-Nano Phase 12E.1 — Manual Acceptance Checklist",
        "",
        "- [ ] **Physical Wi-Fi-Off Test:** Disconnect Wi-Fi/Ethernet manually, launch desktop app, analyze an authorized image & MP4, generate PDF, verify zero failures.",
        "- [ ] **Real Authorized Media:** Place authorized test files under `acceptance_inputs/{real,manipulated,ai_generated,videos,no_face,invalid}/` and run `run_phase12e1.cmd --media-dir acceptance_inputs`.",
        "- [ ] **CPU Profile Persistence UI:** Switch `Automatic` → `Performance` → `Apply Settings`, restart app, verify persisted in `%LOCALAPPDATA%\\ConvFormer-Nano\\settings\\runtime_preferences.json`, then click `Reset to Automatic`.",
        "- [ ] **Evidence Rendering UI:** Visually confirm Expanded Face Crop, Spatial Activation Heatmap, and ELA (Q90) render sharply with zero broken icons before & after PDF generation.",
        "- [ ] **Target Laptop Check:** Run benchmark & acceptance on `Intel Core i5-1135G7` before considering `production_approved=True`.",
    ]
    (out_dir / "manual_acceptance_checklist.md").write_text("\n".join(checklist) + "\n", encoding="utf-8")

    md = [
        "# ConvFormer-Nano — Phase 12E.1 Desktop Acceptance Report",
        "",
        f"- **Generated (UTC):** `{summary['generated_at_utc']}`",
        f"- **Mode:** `{summary['mode']}` | **Hardware:** `{hw['cpu_name']}` ({hw['physical_cores']}c / {hw['logical_cpus']}t)",
        f"- **Model SHA-256:** `{model_sha}` (matches expected: `{summary['model_sha_matches_expected']}`)",
        "",
        "## Acceptance Flags",
        "",
        "| Flag | Status |",
        "| --- | :---: |",
        *[f"| `{k}` | `{v}` |" for k, v in flags.items()],
        "",
        "## CPU Profile Numerical Parity (vs 4-Thread Sequential Reference)",
        "",
        "| Profile | Threads | Max Logit Err | Max Prob Err | Max Feat Err | Min Cos | Verdict Disag. | Rep. Changes | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        *[
            f"| `{r['profile']}` | {r['effective_threads']} | {r['max_logit_abs_err']:.6g} | {r['max_prob_abs_err']:.6g} | {r['max_feat_abs_err']:.6g} | {r['min_feat_cos_sim']:.10f} | {r['verdict_disagreements']} | {r['representative_frame_changes']} | `{r['status']}` |"
            for r in parity["profiles"]
        ],
        "",
        "## Resource Stability",
        "",
        f"- **Status:** `{stability['status']}`",
        f"- **Counts:** {stability['counts']}",
        f"- **Memory (MiB):** initial `{stability['memory_mib']['initial_rss']}` → post-warmup `{stability['memory_mib']['after_warmup_rss']}` → after videos `{stability['memory_mib']['after_videos_rss']}` → peak `{stability['memory_mib']['peak_rss']}` → final `{stability['memory_mib']['final_rss']}`",
        f"- **Engine Cache:** inits `{stability['cache']['engine_init_count']}`, hits `{stability['cache']['engine_cache_hits']}` | **Detector Cache:** inits `{stability['cache']['detector_init_count']}`, hits `{stability['cache']['detector_cache_hits']}`",
        f"- **SQLite Rows:** inserted `{stability['sqlite_rows_inserted']}` / expected `{stability['sqlite_expected_rows']}` | **Leftover temp files:** `{stability['leftover_temp_files']}`",
        "",
        "## Offline Verification",
        "",
        f"- **Automated non-loopback socket guard:** `{offline_status}` (attempts: `{len(net_attempts)}`)",
        "- **Physical Wi-Fi-off check:** `PENDING` (manual checklist generated).",
    ]
    (out_dir / "desktop_acceptance.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return full_report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument("--media-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    if args.quick and args.full:
        raise ValueError("Specify at most one of --quick or --full")
    rep = run_acceptance(out_dir=args.out_dir.resolve(), media_dir=args.media_dir.resolve() if args.media_dir else None, quick=bool(args.quick))
    print(json.dumps(rep["flags"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
