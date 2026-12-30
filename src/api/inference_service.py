"""Lazy CPU inference service reusing existing ConvFormer-Nano modules verbatim.

Zero torch/torchvision/timm/albumentations imports.
Sequential video inference ONLY (predict_batch_crops is never called).
Never touches data/local_outputs.db or retains uploaded media on disk.
"""

from __future__ import annotations

import base64
import threading
import time
from typing import Any

import numpy as np

from desktop import PRODUCT_NAME, PRODUCT_VERSION
from src.api import API_VERSION
from src.api.config import APISettings
from src.api.errors import APIError
from src.api.media_validation import decode_image_safe, validate_video_duration
from src.data.media import sample_video_bytes
from src.explain.gradcam_ela import generate_activation_cam_overlay, generate_ela_map, png
from src.explain.integrity import compute_sha256_bytes, inspect_metadata
from src.explain.verdict import DEFAULT_REVIEW_BAND, SCORE_DISCLOSURE, evaluate_score_presentation
from src.export.onnx_inference import load_and_verify_deployment_bundle
from src.report.pdf_generator import generate_forensic_pdf
from src.runtime import EngineResourceManager, FaceCropperManager, resolve_effective_threads

VALID_MODES = ("fast", "balanced", "conservative")


class ForensicInferenceService:
    """Thread-safe lazy singleton wrapper around verified ONNXDeepfakeEngine & FaceCropper."""

    def __init__(self, settings: APISettings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._bundle: dict[str, Any] | None = None
        self._bundle_checked = False
        self._engine_mgr = EngineResourceManager()
        self._cropper_mgr = FaceCropperManager()

    def _ensure_bundle(self) -> dict[str, Any]:
        with self._lock:
            if not self._bundle_checked:
                self._bundle = load_and_verify_deployment_bundle(
                    self.settings.bundle_dir,
                    verify_session=False,
                )
                self._bundle_checked = True
            return self._bundle  # type: ignore[return-value]

    def get_health_info(self) -> dict[str, Any]:
        bundle = self._ensure_bundle()
        ready = bool(bundle.get("ready", False))
        meta = bundle.get("metadata") or {}
        thrs = bundle.get("calibrated_thresholds") or {}
        tta_thr = (thrs.get("flip_tta") or {}).get("image") if ready else None
        return {
            "model_loaded": self._engine_mgr.active_key() is not None,
            "model_ready": ready,
            "model_version": meta.get("model_version") if ready else None,
            "threshold": tta_thr,
            "execution_provider": "CPUExecutionProvider",
            "academic_mode": bool(bundle.get("academic_demo_mode", True)),
        }

    def get_model_info(self) -> dict[str, Any]:
        bundle = self._ensure_bundle()
        if not bundle.get("ready"):
            raise APIError(503, "MODEL_UNAVAILABLE", "Model bundle is unavailable or failed integrity verification.")
        meta = bundle.get("metadata") or {}
        thrs = bundle.get("calibrated_thresholds") or {}
        sp = thrs.get("single_pass") or {}
        tta = thrs.get("flip_tta") or {}
        return {
            "product_name": PRODUCT_NAME,
            "architecture_name": "QuantaConvViT (Compact MEViT-B4 + 3 frozen 5x5 SRM filters)",
            "software_version": PRODUCT_VERSION,
            "api_version": API_VERSION,
            "model_version": meta.get("model_version"),
            "input_dimensions": [3, 224, 224],
            "supported_formats": [".jpg", ".jpeg", ".png", ".webp", ".mp4"],
            "available_detection_modes": [
                {"mode": "fast", "image_threshold": sp.get("image"), "video_threshold": sp.get("video"), "tta_enabled": False},
                {"mode": "balanced", "image_threshold": tta.get("image"), "video_threshold": tta.get("video"), "tta_enabled": True, "default": True},
                {"mode": "conservative", "image_threshold": None, "video_threshold": tta.get("low_fpr_video"), "tta_enabled": True, "video_only": True},
            ],
            "image_thresholds": {"fast": sp.get("image"), "balanced": tta.get("image"), "conservative": None},
            "video_thresholds": {"fast": sp.get("video"), "balanced": tta.get("video"), "conservative": tta.get("low_fpr_video")},
            "execution_provider": "CPUExecutionProvider",
            "max_file_size_mb": self.settings.max_upload_mb,
            "max_video_seconds": self.settings.max_video_seconds,
            "academic_mode": bool(bundle.get("academic_demo_mode", True)),
            "production_approved": bool(bundle.get("production_approved", False)),
            "limitations": [
                "Requires a visible human face (1.3x expanded crop).",
                "Manipulation Score is an uncalibrated sigmoid model output.",
                "Spatial Activation Heatmap is NOT class-specific Grad-CAM.",
                "Conservative mode is video-only; no low-FPR image threshold is calibrated.",
                "Heavy compression (c40) reduces recall substantially.",
                "Does not guarantee authenticity or confirm manipulation independently.",
            ],
        }

    def resolve_mode(self, media_kind: str, mode: str, use_tta: bool | None) -> tuple[str, bool, float]:
        norm_mode = (mode or "balanced").strip().lower()
        if norm_mode not in VALID_MODES:
            raise APIError(422, "INVALID_MODE", f"Unsupported mode {mode!r}. Use fast, balanced, or conservative.")

        if use_tta is not None:
            if norm_mode == "fast" and use_tta is True:
                raise APIError(422, "CONFLICTING_PARAMETERS", "mode='fast' conflicts with use_tta=true.")
            if norm_mode in ("balanced", "conservative") and use_tta is False:
                raise APIError(422, "CONFLICTING_PARAMETERS", f"mode='{norm_mode}' conflicts with use_tta=false.")

        bundle = self._ensure_bundle()
        if not bundle.get("ready"):
            raise APIError(503, "MODEL_UNAVAILABLE", "Model bundle is unavailable or failed integrity verification.")
        thrs = bundle.get("calibrated_thresholds") or {}
        sp = thrs.get("single_pass") or {}
        tta = thrs.get("flip_tta") or {}

        if media_kind == "image":
            if norm_mode == "conservative":
                raise APIError(
                    422,
                    "UNSUPPORTED_MODE_FOR_IMAGE",
                    "Conservative mode has no calibrated low-FPR image threshold. Use fast or balanced for images.",
                )
            if norm_mode == "fast":
                return "fast", False, float(sp["image"])
            return "balanced", True, float(tta["image"])

        # video
        if norm_mode == "fast":
            return "fast", False, float(sp["video"])
        if norm_mode == "conservative":
            if tta.get("low_fpr_video") is None:
                raise APIError(503, "THRESHOLD_UNAVAILABLE", "Low-FPR video threshold missing from bundle metadata.")
            return "conservative", True, float(tta["low_fpr_video"])
        return "balanced", True, float(tta["video"])

    def _effective_threads(self) -> int:
        res = resolve_effective_threads(
            {"schema_version": 1, "profile": "automatic", "custom_threads": None},
            explicit_override=self.settings.cpu_threads,
        )
        return int(res["effective_threads"])

    def analyze(
        self,
        *,
        raw: bytes,
        media_kind: str,
        ext: str,
        mode: str,
        use_tta: bool | None,
        request_id: str,
        include_evidence: bool = False,
        build_pdf: bool = False,
    ) -> tuple[dict[str, Any], bytes | None]:
        t_start = time.perf_counter_ns()
        resolved_mode, tta_flag, threshold = self.resolve_mode(media_kind, mode, use_tta)
        bundle = self._ensure_bundle()

        sha256_hex = compute_sha256_bytes(raw)
        metadata = inspect_metadata(raw, filename=f"upload.{ext}")

        duration_sec: float | None = None
        if media_kind == "video":
            duration_sec = validate_video_duration(raw, self.settings.max_video_seconds)
            try:
                vid = sample_video_bytes(raw, num_frames=8)
            except Exception:
                raise APIError(400, "CORRUPTED_VIDEO", "Video frame sampling failed.")
            frames = [r["frame_rgb"] for r in vid["frames"]]
        else:
            frames = [decode_image_safe(raw)]

        valid_crops: list[np.ndarray] = []
        for fr in frames:
            det, _, _ = self._cropper_mgr.crop_face("auto", fr, scale=1.3, out_size=224)
            if det["face_detected"] and det["crop_rgb"] is not None:
                valid_crops.append(det["crop_rgb"])

        if not valid_crops:
            elapsed_ms = (time.perf_counter_ns() - t_start) / 1_000_000.0
            payload = {
                "success": True,
                "request_id": request_id,
                "media_type": "video/mp4" if media_kind == "video" else f"image/{ext}",
                "verdict": "NO_FACE",
                "fake_probability": None,
                "manipulation_score": None,
                "threshold_used": None,
                "threshold_margin": None,
                "review_recommended": False,
                "sha256": sha256_hex,
                "metadata_status": str(metadata.get("status", "metadata_unavailable")),
                "frames_analyzed": 0,
                "tta_enabled": tta_flag,
                "detection_mode": resolved_mode,
                "inference_latency_ms": 0.0,
                "latency_ms": round(elapsed_ms, 2),
                "model_version": (bundle.get("metadata") or {}).get("model_version"),
                "api_version": API_VERSION,
                "execution_provider": "CPUExecutionProvider",
                "academic_mode": bool(bundle.get("academic_demo_mode", True)),
                "disclaimer": SCORE_DISCLOSURE,
            }
            if media_kind == "video":
                payload.update(
                    frames_sampled=len(frames),
                    frames_without_face=len(frames),
                    evidence_frame_index=None,
                    mean_manipulation_score=None,
                    maximum_frame_score=None,
                    video_duration_seconds=round(duration_sec, 3) if duration_sec is not None else None,
                )
            if include_evidence:
                payload.update(
                    face_crop_png_b64=None,
                    spatial_activation_heatmap_png_b64=None,
                    ela_q90_png_b64=None,
                    explainability_note="No face detected; no evidence images generated.",
                )
            return payload, None

        model_path = str(self.settings.onnx_path_override or bundle["model_path"])
        with self._engine_mgr.acquire(
            model_path=model_path,
            meta_path=str(bundle["meta_path"]),
            model_sha=bundle["hashes"]["int8_onnx_sha256"],
            intra_threads=self._effective_threads(),
        ) as (engine, _, _):
            if media_kind == "video":
                # Sequential video inference ONLY — predict_batch_crops intentionally NOT used.
                pred = engine.predict_video_crops(
                    valid_crops,
                    use_tta=tta_flag,
                    threshold=threshold,
                    evidence_frame="highest_prob",
                )
                rep_idx = int(pred["representative_index"])
                ev_crop = valid_crops[rep_idx]
            else:
                pred = engine.predict_crop(valid_crops[0], use_tta=tta_flag, threshold=threshold)
                rep_idx = 0
                ev_crop = valid_crops[0]

        score = float(pred["fake_probability"])
        pres = evaluate_score_presentation(
            score,
            float(pred["threshold_used"]),
            verdict=pred["verdict"],
            review_band=self.settings.review_band,
        )
        elapsed_ms = (time.perf_counter_ns() - t_start) / 1_000_000.0
        payload: dict[str, Any] = {
            "success": True,
            "request_id": request_id,
            "media_type": "video/mp4" if media_kind == "video" else f"image/{ext}",
            "verdict": str(pred["verdict"]),
            "fake_probability": round(score, 6),
            "manipulation_score": round(score, 6),
            "threshold_used": float(pred["threshold_used"]),
            "threshold_margin": round(score - float(pred["threshold_used"]), 6),
            "review_recommended": bool(pres["review_recommended"]),
            "sha256": sha256_hex,
            "metadata_status": str(metadata.get("status", "metadata_unavailable")),
            "frames_analyzed": len(valid_crops),
            "tta_enabled": bool(pred["tta_enabled"]),
            "detection_mode": resolved_mode,
            "inference_latency_ms": round(float(pred["latency_ms"]), 2),
            "latency_ms": round(elapsed_ms, 2),
            "model_version": str(pred["model_version"]),
            "api_version": API_VERSION,
            "execution_provider": "CPUExecutionProvider",
            "academic_mode": bool(bundle.get("academic_demo_mode", True)),
            "disclaimer": SCORE_DISCLOSURE,
        }
        if media_kind == "video":
            fprobs = [float(p) for p in pred["frame_probabilities"]]
            payload.update(
                frames_sampled=len(frames),
                frames_without_face=len(frames) - len(valid_crops),
                evidence_frame_index=rep_idx,
                mean_manipulation_score=round(score, 6),
                maximum_frame_score=round(max(fprobs), 6),
                video_duration_seconds=round(duration_sec, 3) if duration_sec is not None else None,
            )

        pdf_bytes: bytes | None = None
        if include_evidence or build_pdf:
            act_png = png(generate_activation_cam_overlay(ev_crop, pred["feature_maps"], alpha=0.45))
            ela_png = png(generate_ela_map(ev_crop, jpeg_quality=90, out_size=224))
            crop_png = png(ev_crop)
            if include_evidence:
                payload.update(
                    face_crop_png_b64=base64.b64encode(crop_png).decode("ascii"),
                    spatial_activation_heatmap_png_b64=base64.b64encode(act_png).decode("ascii"),
                    ela_q90_png_b64=base64.b64encode(ela_png).decode("ascii"),
                    explainability_note=(
                        "Spatial Activation Heatmap shows ReLU-mean neural activations (NOT class-specific Grad-CAM). "
                        "ELA visualizes JPEG Q90 recompression differences and cannot independently prove manipulation."
                    ),
                )
            if build_pdf:
                pdf_bytes = generate_forensic_pdf(
                    filename=f"api_upload.{ext}",
                    sha256=sha256_hex,
                    metadata=metadata,
                    verdict=str(pred["verdict"]),
                    fake_probability=score,
                    threshold_used=float(pred["threshold_used"]),
                    review_band=self.settings.review_band,
                    model_version=str(pred["model_version"]),
                    record_id=0,
                    media_type="MP4 Video" if media_kind == "video" else f"{ext.upper()} Image",
                    tta_enabled=bool(pred["tta_enabled"]),
                    frames_analyzed=len(valid_crops),
                    frames_sampled=len(frames),
                    inference_latency_ms=float(pred["latency_ms"]),
                    total_latency_ms=elapsed_ms,
                    detector_backend="auto",
                    images=(crop_png, act_png, ela_png),
                    detail=f"API mode={resolved_mode} | request_id={request_id}",
                    academic_demo=bool(bundle.get("academic_demo_mode", True)),
                )
        return payload, pdf_bytes

    def close(self) -> None:
        self._engine_mgr.close_all()
