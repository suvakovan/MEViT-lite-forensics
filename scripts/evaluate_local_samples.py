"""Local real-world acceptance evaluation utility for user-authorized media.

Reads known-provenance samples ONLY from local_acceptance/ (excluded from Git):
    local_acceptance/
        real/
        fake/
        ai_generated/
        videos_real/
        videos_fake/
        no_face/

Never downloads images, never infers ground-truth labels from filenames/appearance,
never tunes thresholds, and keeps AI-generated fake-only recall separate from
mixed-class accuracy/ROC-AUC.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.face_crop import FaceCropper
from src.data.media import sample_video_bytes
from src.export.onnx_inference import (
    ONNXDeepfakeEngine,
    load_and_verify_deployment_bundle,
    resolve_bundle_dir,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4"}
CATEGORIES = ("real", "fake", "ai_generated", "videos_real", "videos_fake", "no_face")


def _compute_roc_auc_binary(labels: list[int], scores: list[float]) -> float | None:
    """Pure-NumPy Mann-Whitney ROC-AUC (zero sklearn dependency)."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    wins = float((diff > 0).sum() + 0.5 * (diff == 0).sum())
    return wins / float(pos.size * neg.size)


def _binary_metrics(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    valid = [r for r in rows if r["status"] == "ok" and r["ground_truth"] in (0, 1)]
    if not valid:
        return {
            "evaluated": 0,
            "accuracy": None,
            "balanced_accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "roc_auc": None,
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "correct": 0,
            "incorrect": 0,
        }
    y = [int(r["ground_truth"]) for r in valid]
    p = [float(r["score"]) for r in valid]
    pred = [1 if sc >= threshold else 0 for sc in p]
    tp = sum(1 for yt, yp in zip(y, pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y, pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y, pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y, pred) if yt == 1 and yp == 0)
    has_pos = (tp + fn) > 0
    has_neg = (tn + fp) > 0
    rec = tp / (tp + fn) if has_pos else None
    spec = tn / (tn + fp) if has_neg else None
    prec = tp / (tp + fp) if (tp + fp) > 0 else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
    bal = (rec + spec) / 2.0 if (rec is not None and spec is not None) else None
    acc = (tp + tn) / len(valid)
    auc = _compute_roc_auc_binary(y, p) if (has_pos and has_neg) else None
    return {
        "evaluated": len(valid),
        "accuracy": acc if (has_pos and has_neg) else None,
        "accuracy_note": None if (has_pos and has_neg) else "Single-class subset; use recall/specificity instead of mixed-class accuracy.",
        "balanced_accuracy": bal,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "correct": tp + tn,
        "incorrect": fp + fn,
    }


def _latency_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean_ms": None, "median_ms": None, "p95_ms": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def _save_confusion_matrix_png(out_path: Path, mixed_metrics: dict[str, Any], title: str) -> bool:
    try:
        os.environ.setdefault("MPLBACKEND", "Agg")
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    cm = np.array([[mixed_metrics["tn"], mixed_metrics["fp"]], [mixed_metrics["fn"], mixed_metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Pred REAL", "Pred FAKE"])
    ax.set_yticks([0, 1], labels=["True REAL", "True FAKE"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, fontweight="bold")
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def evaluate_folder(
    input_dir: Path,
    out_dir: Path,
    *,
    detector_backend: str = "haar",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    discovered: dict[str, list[Path]] = {}
    for cat in CATEGORIES:
        cat_dir = input_dir / cat
        exts = VIDEO_EXTS if cat.startswith("videos_") else IMAGE_EXTS
        files = sorted(p for p in cat_dir.iterdir() if p.is_file() and p.suffix.lower() in exts) if cat_dir.is_dir() else []
        discovered[cat] = files

    total_files = sum(len(v) for v in discovered.values())
    if total_files == 0:
        report = {
            "schema_version": 1,
            "status": "PENDING",
            "reason": f"No user-authorized samples found under {input_dir}. Ground-truth labels are never inferred or downloaded automatically.",
            "expected_structure": {c: str(input_dir / c) for c in CATEGORIES},
            "provenance_requirement": "Only place media with independently known provenance into the corresponding folder.",
            "detector_backend": detector_backend,
            "total_inputs": 0,
            "modes": {},
        }
        (out_dir / "local_sample_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    bundle = load_and_verify_deployment_bundle(resolve_bundle_dir(ROOT), project_root=ROOT)
    if not bundle["ready"]:
        raise RuntimeError(f"Deployment bundle not ready: {bundle['errors']}")

    pred_rows: list[dict[str, Any]] = []
    mode_summaries: dict[str, Any] = {}

    with (
        FaceCropper(backend=detector_backend) as cropper,
        ONNXDeepfakeEngine(bundle["model_path"], meta_path=bundle["meta_path"], intra_threads=4) as engine,
    ):
        for use_tta, mode_name in ((False, "single_pass"), (True, "flip_tta")):
            cat_summaries: dict[str, Any] = {}
            img_mixed_rows: list[dict[str, Any]] = []
            vid_mixed_rows: list[dict[str, Any]] = []
            img_thr = bundle["calibrated_thresholds"][mode_name]["image"]
            vid_thr = bundle["calibrated_thresholds"][mode_name]["video"]

            for cat, files in discovered.items():
                is_vid = cat.startswith("videos_")
                gt = 0 if cat in ("real", "videos_real") else (1 if cat in ("fake", "ai_generated", "videos_fake") else None)
                thr = vid_thr if is_vid else img_thr
                cat_rows: list[dict[str, Any]] = []
                no_face_cnt = 0
                fail_cnt = 0

                for fpath in files:
                    t0 = time.perf_counter()
                    try:
                        raw = fpath.read_bytes()
                        if is_vid:
                            sampled = sample_video_bytes(raw, num_frames=8)["frames"]
                            crops = []
                            for rec in sampled:
                                det = cropper.crop_face(rec["frame_rgb"], scale=1.3, out_size=224)
                                if det["face_detected"] and det["crop_rgb"] is not None:
                                    crops.append(det["crop_rgb"])
                            if not crops:
                                no_face_cnt += 1
                                row = {"mode": mode_name, "category": cat, "file": fpath.name, "ground_truth": gt, "status": "no_face", "score": None, "verdict": "NO_FACE", "threshold": thr, "latency_ms": None}
                            else:
                                pr = engine.predict_video_crops(crops, use_tta=use_tta, evidence_frame="highest_prob")
                                row = {"mode": mode_name, "category": cat, "file": fpath.name, "ground_truth": gt, "status": "ok", "score": pr["fake_probability"], "verdict": pr["verdict"], "threshold": thr, "latency_ms": pr["latency_ms"]}
                        else:
                            with Image.open(fpath) as im:
                                rgb = np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8))
                            det = cropper.crop_face(rgb, scale=1.3, out_size=224)
                            if not det["face_detected"] or det["crop_rgb"] is None:
                                no_face_cnt += 1
                                row = {"mode": mode_name, "category": cat, "file": fpath.name, "ground_truth": gt, "status": "no_face", "score": None, "verdict": "NO_FACE", "threshold": thr, "latency_ms": None}
                            else:
                                pr = engine.predict_crop(det["crop_rgb"], use_tta=use_tta)
                                row = {"mode": mode_name, "category": cat, "file": fpath.name, "ground_truth": gt, "status": "ok", "score": pr["fake_probability"], "verdict": pr["verdict"], "threshold": thr, "latency_ms": pr["latency_ms"]}
                    except Exception as exc:
                        fail_cnt += 1
                        row = {"mode": mode_name, "category": cat, "file": fpath.name, "ground_truth": gt, "status": f"error:{type(exc).__name__}", "score": None, "verdict": None, "threshold": thr, "latency_ms": None}
                    _ = t0
                    cat_rows.append(row)
                    pred_rows.append(row)
                    if cat in ("real", "fake"):
                        img_mixed_rows.append(row)
                    elif cat in ("videos_real", "videos_fake"):
                        vid_mixed_rows.append(row)

                lat_list = [r["latency_ms"] for r in cat_rows if r["latency_ms"] is not None]
                cat_summaries[cat] = {
                    "total_inputs": len(files),
                    "valid_inputs": sum(1 for r in cat_rows if r["status"] == "ok"),
                    "no_face_count": no_face_cnt,
                    "failed_inputs": fail_cnt,
                    "threshold_used": thr,
                    "detector_backend": cropper.backend,
                    "tta_enabled": use_tta,
                    "metrics": _binary_metrics(cat_rows, thr) if gt in (0, 1) else {"no_face_rate": (no_face_cnt / len(files)) if files else None},
                    "latency": _latency_stats(lat_list),
                }

            mixed_img_m = _binary_metrics(img_mixed_rows, img_thr)
            mixed_vid_m = _binary_metrics(vid_mixed_rows, vid_thr)
            mode_summaries[mode_name] = {
                "categories": cat_summaries,
                "mixed_ffpp_style_images": mixed_img_m,
                "mixed_videos": mixed_vid_m,
            }
            if mode_name == "flip_tta" and mixed_img_m["evaluated"] > 0:
                _save_confusion_matrix_png(
                    out_dir / "local_confusion_matrix.png",
                    mixed_img_m,
                    "Local Acceptance Images (Flip-TTA, real vs fake only)",
                )

    report = {
        "schema_version": 1,
        "status": "COMPLETED",
        "detector_backend": detector_backend,
        "total_inputs": total_files,
        "provenance_note": "Ground-truth labels come strictly from user-assigned folder categories, never filenames or predictions.",
        "modes": mode_summaries,
    }
    (out_dir / "local_sample_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if pred_rows:
        with (out_dir / "local_sample_predictions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
            writer.writeheader()
            writer.writerows(pred_rows)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, default=ROOT / "local_acceptance")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "acceptance_outputs")
    parser.add_argument("--detector", choices=["auto", "haar", "mediapipe"], default="haar")
    args = parser.parse_args()
    rep = evaluate_folder(args.input_dir, args.out_dir, detector_backend=args.detector)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
