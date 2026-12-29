"""Pure-CPU ONNX Runtime inference engine for CompactMEViT (zero Torch dependencies).

Allowed runtime imports: Python standard library, NumPy, ONNX Runtime, and
pure-NumPy preprocessing helpers from ``src.data.augmentations``.
"""

from __future__ import annotations

import gc
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort

from src.data.augmentations import preprocess_for_onnx, preprocess_tta_pair_for_onnx

SUPPORTED_INPUT_NAMES = ("input_rgb", "rgb")
EXPECTED_OUTPUT_NAMES = ("logit", "feat_map")
SUPPORTED_FEATURE_CHANNELS = (352, 448)
DEFAULT_BUNDLE_REL_DIR = Path("checkpoints") / "onnx"
BUNDLE_REQUIRED_FILES = (
    "mevit_int8.onnx",
    "gradcam_tail.pt.gz",
    "model_bundle_meta.json",
    "calibrated_threshold.json",
    "validated.json",
)
ACTIVE_VALIDATION_POLICY = "phase8b_v1"
EXPECTED_DEPLOYMENT_ZIP_SHA256 = "9077f07f1fd183cb8aa289462d10f71d03d36bbb97eb2021d21ce68aa6d6ccd2"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_bundle_dir(project_root: Path | None = None) -> Path:
    """Resolve the offline deployment bundle directory independently of CWD.

    Honors the optional ``MEVIT_MODEL_DIR`` environment variable; defaults to
    ``<project_root>/checkpoints/onnx``.
    """
    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    override = os.environ.get("MEVIT_MODEL_DIR", "").strip()
    if override:
        p = Path(override)
        return p.resolve() if p.is_absolute() else (root / p).resolve()
    return (root / DEFAULT_BUNDLE_REL_DIR).resolve()


def bundle_artifact_fingerprint(
    bundle_dir: str | Path | None = None,
    *,
    project_root: Path | None = None,
) -> tuple[tuple[str, int, int], ...]:
    """Return a cheap ``(filename, size, mtime_ns)`` fingerprint for cache invalidation."""
    target_dir = Path(bundle_dir).resolve() if bundle_dir is not None else resolve_bundle_dir(project_root)
    if not target_dir.is_dir():
        return (("MISSING_DIR", -1, -1),)
    items: list[tuple[str, int, int]] = []
    for name in BUNDLE_REQUIRED_FILES:
        fpath = target_dir / name
        if fpath.is_file():
            st_info = fpath.stat()
            items.append((name, int(st_info.st_size), int(st_info.st_mtime_ns)))
        else:
            items.append((name, -1, -1))
    return tuple(items)


def load_and_verify_deployment_bundle(
    bundle_dir: str | Path | None = None,
    *,
    project_root: Path | None = None,
    verify_session: bool = True,
) -> dict[str, Any]:
    """Verify deployment bundle presence, SHA-256 integrity, policy receipts, and ONNX schema.

    Pure-CPU and Torch-free: verifies ``gradcam_tail.pt.gz`` only by SHA-256 without loading
    Torch or TorchScript. Never alters ``production_approved`` to ``True``.
    """
    target_dir = Path(bundle_dir).resolve() if bundle_dir is not None else resolve_bundle_dir(project_root)
    result: dict[str, Any] = {
        "bundle_dir": str(target_dir),
        "status": "missing",
        "ready": False,
        "academic_demo_mode": False,
        "production_approved": False,
        "target_laptop_latency_approved": False,
        "missing_files": [],
        "errors": [],
        "warnings": [],
        "model_path": None,
        "meta_path": None,
        "calibrated_path": None,
        "validated_path": None,
        "tail_path": None,
        "metadata": None,
        "validated_receipt": None,
        "calibrated_thresholds": None,
        "hashes": {},
        "io_info": None,
    }

    if not target_dir.is_dir():
        result["missing_files"] = list(BUNDLE_REQUIRED_FILES)
        result["errors"].append(f"Deployment bundle directory not found: {target_dir}")
        return result

    missing = [name for name in BUNDLE_REQUIRED_FILES if not (target_dir / name).is_file()]
    if missing:
        result["missing_files"] = missing
        result["status"] = "missing"
        result["errors"].append(f"Missing required deployment bundle file(s): {', '.join(missing)}")
        return result

    model_path = target_dir / "mevit_int8.onnx"
    tail_path = target_dir / "gradcam_tail.pt.gz"
    meta_path = target_dir / "model_bundle_meta.json"
    cal_path = target_dir / "calibrated_threshold.json"
    val_path = target_dir / "validated.json"
    result.update(
        model_path=str(model_path),
        tail_path=str(tail_path),
        meta_path=str(meta_path),
        calibrated_path=str(cal_path),
        validated_path=str(val_path),
    )

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        receipt = json.loads(val_path.read_text(encoding="utf-8"))
        if not (isinstance(meta, dict) and isinstance(cal, dict) and isinstance(receipt, dict)):
            raise ValueError("Bundle JSON metadata files must all be objects")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        result["status"] = "invalid"
        result["errors"].append(f"Failed to parse bundle metadata JSON: {exc}")
        return result

    result["metadata"] = meta
    result["validated_receipt"] = receipt

    actual_model_sha = _sha256_file(model_path)
    actual_tail_sha = _sha256_file(tail_path)
    actual_cal_sha = _sha256_file(cal_path)
    result["hashes"] = {
        "int8_onnx_sha256": actual_model_sha,
        "gradcam_tail_sha256": actual_tail_sha,
        "calibration_sha256": actual_cal_sha,
    }

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Model, tail, and calibration SHA-256 verification
    try:
        _verify_bundle_hashes(model_path, meta)
    except ValueError as exc:
        errors.append(str(exc))

    receipt_model_sha = receipt.get("sha256")
    if not isinstance(receipt_model_sha, str) or receipt_model_sha.lower() != actual_model_sha.lower():
        errors.append(
            f"validated.json model SHA-256 mismatch: actual={actual_model_sha}, receipt={receipt_model_sha!r}"
        )

    artifacts = meta.get("artifacts") if isinstance(meta.get("artifacts"), dict) else {}
    expected_tail_shas = [
        v for v in (receipt.get("tail_sha256"), artifacts.get("gradcam_tail_sha256")) if isinstance(v, str) and v
    ]
    if not expected_tail_shas:
        errors.append("Missing expected gradcam_tail.pt.gz SHA-256 in validated.json / model_bundle_meta.json")
    elif any(s.lower() != actual_tail_sha.lower() for s in expected_tail_shas):
        errors.append(
            f"gradcam_tail.pt.gz SHA-256 mismatch: actual={actual_tail_sha}, expected={expected_tail_shas[0]}"
        )

    expected_cal_shas = [
        v for v in (receipt.get("calibration_sha256"), artifacts.get("calibration_sha256")) if isinstance(v, str) and v
    ]
    if not expected_cal_shas:
        errors.append("Missing expected calibration SHA-256 in validated.json / model_bundle_meta.json")
    elif any(s.lower() != actual_cal_sha.lower() for s in expected_cal_shas):
        errors.append(
            f"calibrated_threshold.json SHA-256 mismatch: actual={actual_cal_sha}, expected={expected_cal_shas[0]}"
        )

    # 2. Calibration threshold validation (no silent 0.50 fallback)
    try:
        meta_thr = _extract_thresholds_from_metadata(meta)
        cal_thr = _extract_thresholds_from_metadata(cal)
        if (
            abs(meta_thr["single_pass"]["image"] - cal_thr["single_pass"]["image"]) > 1e-12
            or abs(meta_thr["single_pass"]["video"] - cal_thr["single_pass"]["video"]) > 1e-12
        ):
            errors.append("Calibration single-pass thresholds differ between model_bundle_meta.json and calibrated_threshold.json")
        if meta_thr["flip_tta"] and cal_thr["flip_tta"]:
            if (
                abs(meta_thr["flip_tta"]["image"] - cal_thr["flip_tta"]["image"]) > 1e-12
                or abs(meta_thr["flip_tta"]["video"] - cal_thr["flip_tta"]["video"]) > 1e-12
            ):
                errors.append("Calibration Flip-TTA thresholds differ between model_bundle_meta.json and calibrated_threshold.json")
        result["calibrated_thresholds"] = meta_thr
    except ValueError as exc:
        errors.append(f"Invalid calibration thresholds: {exc}")

    # 3. Strict mandatory policy & full FP32 fidelity checks (missing fields MUST fail)
    policy_ver = receipt.get("fp32_parity_policy_version")
    if policy_ver != ACTIVE_VALIDATION_POLICY:
        errors.append(
            f"Missing or unexpected FP32 parity policy version in validated.json: "
            f"{policy_ver!r} (required {ACTIVE_VALIDATION_POLICY!r})"
        )
    if receipt.get("fp32_phase8b_parity_passed") is not True:
        errors.append("validated.json missing or failed fp32_phase8b_parity_passed=True")
    if receipt.get("fp32_active_policy_passed") is not True:
        errors.append("validated.json missing or failed fp32_active_policy_passed=True")
    if receipt.get("fp32_full_fidelity_completed") is not True:
        errors.append("validated.json missing or incomplete fp32_full_fidelity_completed=True")
    if receipt.get("fp32_full_fidelity_passed") is not True:
        errors.append("validated.json missing or failed fp32_full_fidelity_passed=True")
    if receipt.get("diagnostic") is not False:
        errors.append("validated.json must explicitly set diagnostic=False for deployment")
    if receipt.get("numerical_validation_approved") is not True:
        errors.append("validated.json missing or failed numerical_validation_approved=True")

    # 4. INT8 AUC preservation (< 1.0 percentage point = 0.01 raw AUC)
    for key_fp, key_q, label in (
        ("fp32_auc", "int8_auc", "single_pass"),
        ("flip_fp32_auc", "flip_int8_auc", "flip_tta"),
    ):
        fp_auc = receipt.get(key_fp)
        q_auc = receipt.get(key_q)
        if isinstance(fp_auc, bool) or isinstance(q_auc, bool) or not isinstance(fp_auc, (int, float)) or not isinstance(q_auc, (int, float)):
            errors.append(f"validated.json missing valid {key_fp}/{key_q} AUC values")
            continue
        if not (math.isfinite(float(fp_auc)) and math.isfinite(float(q_auc))):
            errors.append(f"validated.json contains nonfinite AUC values for {label}")
            continue
        delta_pct = abs(float(fp_auc) - float(q_auc)) * 100.0
        if not (delta_pct < 1.0):
            errors.append(f"INT8 AUC preservation gate failed for {label}: delta={delta_pct:.4f} pp (>= 1.0 pp)")

    # 5. ONNX Runtime CPU session schema verification (input, outputs, expected feat_map shape)
    if not errors and verify_session:
        try:
            sess = _create_cpu_session(model_path, intra_threads=4, inter_threads=1)
            try:
                inputs = sess.get_inputs()
                outputs = sess.get_outputs()
                in_names = [i.name for i in inputs]
                out_names = [o.name for o in outputs]
                if len(inputs) != 1 or in_names[0] not in SUPPORTED_INPUT_NAMES:
                    errors.append(f"Unsupported ONNX input(s) {in_names!r}")
                if set(out_names) != set(EXPECTED_OUTPUT_NAMES) or len(out_names) != 2:
                    errors.append(f"Unexpected ONNX outputs {out_names!r}; expected {list(EXPECTED_OUTPUT_NAMES)}")
                else:
                    fmap_out = outputs[out_names.index("feat_map")]
                    fshape = list(fmap_out.shape)
                    if len(fshape) != 4 or fshape[2:] != [7, 7] or fshape[1] not in SUPPORTED_FEATURE_CHANNELS:
                        errors.append(f"Unexpected feat_map output shape {fshape!r}")
                    result["io_info"] = {
                        "input_name": in_names[0],
                        "input_shape": list(inputs[0].shape),
                        "output_names": out_names,
                        "feat_map_shape": fshape,
                        "providers": sess.get_providers(),
                    }
            finally:
                del sess
                gc.collect()
        except Exception as exc:
            errors.append(f"Failed to initialize ONNX Runtime CPU session: {exc}")

    # 6. Respect hardware approval flags without ever overriding production_approved
    prod_approved = bool(receipt.get("production_approved", False)) and bool(
        (meta.get("status") or {}).get("production_approved", False)
    )
    hw_approved = bool(receipt.get("target_laptop_latency_approved", False))
    result["production_approved"] = prod_approved
    result["target_laptop_latency_approved"] = hw_approved

    if errors:
        result["status"] = "invalid"
        result["errors"] = errors
        return result

    if not prod_approved:
        warnings.append(
            "Running in explicitly labelled Academic Demonstration Mode: numerical validation receipts are valid, "
            "but production_approved=False because target Intel Core i5-1135G7 latency benchmarking is pending."
        )
        result["status"] = "ready_academic_demo"
        result["academic_demo_mode"] = True
    else:
        result["status"] = "ready_production"
    result["ready"] = True
    result["warnings"] = warnings
    return result


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_threshold(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"Threshold {name!r} must be a finite float in (0, 1), got {value!r}")
    num = float(value)
    if not math.isfinite(num) or not (0.0 < num < 1.0):
        raise ValueError(f"Threshold {name!r} must be strictly within (0, 1), got {value!r}")
    return num


def stable_sigmoid(logits: np.ndarray | float) -> np.ndarray:
    """Compute sigmoid with numerically stable masked branches and reject nonfinite inputs."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.size == 0:
        return arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite logit encountered in stable_sigmoid")
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_neg = np.exp(arr[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def _extract_thresholds_from_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Read frozen single-pass, Flip-TTA, and deployment thresholds strictly without 0.50 fallback."""
    if not isinstance(meta, dict) or not meta:
        raise ValueError("Bundle metadata must be a non-empty JSON object")

    thresholds = meta.get("thresholds")
    if isinstance(thresholds, dict):
        sp = thresholds.get("single_pass")
        tta = thresholds.get("flip_tta")
        tta_enabled = thresholds.get("tta_enabled")
    else:
        sp = meta.get("single_pass")
        tta = meta.get("flip_tta")
        dep = meta.get("deployment")
        tta_enabled = dep.get("tta_enabled") if isinstance(dep, dict) else None

    if not isinstance(sp, dict):
        raise ValueError("Metadata missing required single_pass threshold block")

    def _read_pair(block: dict[str, Any], label: str) -> dict[str, float | None]:
        img_raw = block.get("image")
        vid_raw = block.get("video")
        img_val = img_raw.get("optimal_threshold") if isinstance(img_raw, dict) else block.get("image_threshold", img_raw)
        vid_val = vid_raw.get("optimal_threshold") if isinstance(vid_raw, dict) else block.get("video_threshold", vid_raw)
        lf_img_raw = img_raw.get("low_fpr_threshold") if isinstance(img_raw, dict) else block.get("low_fpr_image_threshold")
        lf_vid_raw = vid_raw.get("low_fpr_threshold") if isinstance(vid_raw, dict) else block.get("low_fpr_video_threshold")
        return {
            "image": _validate_threshold(img_val, f"{label}.image"),
            "video": _validate_threshold(vid_val, f"{label}.video"),
            "low_fpr_image": None if lf_img_raw is None else _validate_threshold(lf_img_raw, f"{label}.low_fpr_image"),
            "low_fpr_video": None if lf_vid_raw is None else _validate_threshold(lf_vid_raw, f"{label}.low_fpr_video"),
        }

    sp_pair = _read_pair(sp, "single_pass")
    tta_pair = _read_pair(tta, "flip_tta") if isinstance(tta, dict) else None
    if tta_enabled is None:
        tta_enabled = tta_pair is not None
    if not isinstance(tta_enabled, bool):
        raise ValueError(f"tta_enabled must be boolean, got {tta_enabled!r}")
    if tta_enabled and tta_pair is None:
        raise ValueError("Metadata enables Flip-TTA but lacks flip_tta threshold block")

    return {
        "single_pass": sp_pair,
        "flip_tta": tta_pair,
        "tta_enabled": tta_enabled,
    }


def _verify_bundle_hashes(onnx_path: Path, meta: dict[str, Any]) -> None:
    """Verify ONNX file SHA-256 against bundle metadata when hashes are recorded."""
    actual_sha = _sha256_file(onnx_path)
    artifacts = meta.get("artifacts") if isinstance(meta.get("artifacts"), dict) else {}
    hashes = meta.get("sha256") if isinstance(meta.get("sha256"), dict) else {}

    expected_candidates: list[str] = []
    name_lower = onnx_path.name.lower()

    if "int8" in name_lower:
        for val in (
            artifacts.get("int8_onnx_sha256"),
            hashes.get("int8_onnx"),
            meta.get("int8_onnx_sha256"),
            meta.get("model_sha256"),
        ):
            if isinstance(val, str) and val:
                expected_candidates.append(val)
    elif "fp32" in name_lower:
        for val in (
            artifacts.get("fp32_onnx_sha256"),
            hashes.get("fp32_onnx"),
            meta.get("fp32_onnx_sha256"),
            meta.get("model_sha256"),
        ):
            if isinstance(val, str) and val:
                expected_candidates.append(val)
    else:
        for val in (
            meta.get("model_sha256"),
            artifacts.get("int8_onnx_sha256"),
            artifacts.get("fp32_onnx_sha256"),
            hashes.get("int8_onnx"),
            hashes.get("fp32_onnx"),
        ):
            if isinstance(val, str) and val:
                expected_candidates.append(val)

    # Also support validated.json style sha256 string (matches INT8 bytes)
    if isinstance(meta.get("sha256"), str) and meta["sha256"]:
        expected_candidates.append(meta["sha256"])

    if not expected_candidates:
        raise ValueError(f"Metadata does not record a SHA-256 digest for {onnx_path.name}")
    if any(c.lower() != actual_sha.lower() for c in expected_candidates):
        raise ValueError(
            f"Model SHA-256 mismatch for {onnx_path.name}: actual={actual_sha}, expected={expected_candidates[0]}"
        )


def _verify_calibrated_sidecar(meta_path: Path, meta: dict[str, Any]) -> None:
    """If metadata records a calibration SHA-256 and sibling file exists, verify its digest."""
    artifacts = meta.get("artifacts") if isinstance(meta.get("artifacts"), dict) else {}
    hashes = meta.get("sha256") if isinstance(meta.get("sha256"), dict) else {}
    expected_cal = artifacts.get("calibration_sha256") or hashes.get("calibration") or meta.get("calibration_sha256")
    if not expected_cal:
        return
    cal_path = meta_path.parent / "calibrated_threshold.json"
    if cal_path.is_file():
        actual_cal = _sha256_file(cal_path)
        if actual_cal.lower() != str(expected_cal).lower():
            raise ValueError(
                f"calibrated_threshold.json SHA-256 mismatch: actual={actual_cal}, expected={expected_cal}"
            )


def _create_cpu_session(onnx_path: Path, intra_threads: int = 4, inter_threads: int = 1) -> ort.InferenceSession:
    if isinstance(intra_threads, bool) or not isinstance(intra_threads, int) or intra_threads < 1:
        raise ValueError("intra_threads must be a positive integer")
    if isinstance(inter_threads, bool) or not isinstance(inter_threads, int) or inter_threads < 1:
        raise ValueError("inter_threads must be a positive integer")
    if not Path(onnx_path).is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = inter_threads
    session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    active = session.get_providers()
    if active != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Expected CPUExecutionProvider only, got {active!r}")
    return session


class ONNXDeepfakeEngine:
    """Pure-CPU ONNX Runtime classifier with dynamic input-name discovery and frozen calibration."""

    def __init__(
        self,
        onnx_path: str | Path,
        meta_path: str | Path | None = None,
        intra_threads: int = 4,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.meta_path = Path(meta_path) if meta_path is not None else None
        self.intra_threads = int(intra_threads)
        self.inter_threads = 1
        self.metadata: dict[str, Any] | None = None
        self.thresholds: dict[str, Any] | None = None
        self.default_tta_enabled: bool = False
        self.model_version: str = "unbundled"
        self.session: ort.InferenceSession | None = None

        if self.meta_path is not None:
            if not self.meta_path.is_file():
                raise FileNotFoundError(f"Model bundle metadata not found: {self.meta_path}")
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed metadata JSON: {self.meta_path}") from exc
            if not isinstance(meta, dict):
                raise ValueError(f"Metadata JSON must be an object: {self.meta_path}")
            _verify_bundle_hashes(self.onnx_path, meta)
            _verify_calibrated_sidecar(self.meta_path, meta)
            self.thresholds = _extract_thresholds_from_metadata(meta)
            self.default_tta_enabled = bool(self.thresholds["tta_enabled"])
            self.model_version = str(meta.get("model_version") or meta.get("exp_name") or "unknown")
            self.metadata = meta

        self.session = _create_cpu_session(self.onnx_path, intra_threads=self.intra_threads, inter_threads=self.inter_threads)
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            self.close()
            raise ValueError(f"Expected exactly 1 ONNX input tensor, got {[i.name for i in inputs]}")
        self.input_name = inputs[0].name
        if self.input_name not in SUPPORTED_INPUT_NAMES:
            self.close()
            raise ValueError(
                f"Unsupported ONNX input name {self.input_name!r}; expected one of {SUPPORTED_INPUT_NAMES}"
            )

        outputs = self.session.get_outputs()
        self.output_names = tuple(o.name for o in outputs)
        if len(outputs) != 2:
            self.close()
            raise ValueError(f"Expected dual ONNX outputs (logit, feat_map), got {list(self.output_names)}")
        if self.output_names != EXPECTED_OUTPUT_NAMES:
            if set(self.output_names) != set(EXPECTED_OUTPUT_NAMES):
                self.close()
                raise ValueError(f"Expected ONNX outputs {list(EXPECTED_OUTPUT_NAMES)}, got {list(self.output_names)}")
        self._logit_idx = self.output_names.index("logit")
        self._fmap_idx = self.output_names.index("feat_map")

    def close(self) -> None:
        """Release the ONNX Runtime session cleanly (required before temp cleanup on Windows)."""
        if self.session is not None:
            self.session = None
            gc.collect()

    def __enter__(self) -> "ONNXDeepfakeEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _resolve_threshold(self, *, use_tta: bool, kind: str, explicit: float | None) -> float:
        if explicit is not None:
            return _validate_threshold(explicit, "threshold")
        if self.thresholds is None:
            raise ValueError(
                "No validated metadata loaded and no explicit threshold supplied; "
                "refusing silent 0.50 fallback."
            )
        mode_key = "flip_tta" if use_tta else "single_pass"
        block = self.thresholds.get(mode_key)
        if block is None or kind not in block or block[kind] is None:
            raise ValueError(f"Metadata does not define a frozen {mode_key}.{kind} threshold")
        return float(block[kind])

    def _run_batch(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        if self.session is None:
            raise RuntimeError("ONNXDeepfakeEngine session has been closed")
        expected_b = int(batch.shape[0])
        if batch.dtype != np.float32 or batch.ndim != 4 or batch.shape[1:] != (3, 224, 224):
            raise ValueError(f"Expected float32 [B,3,224,224] batch, got dtype={batch.dtype} shape={batch.shape}")
        if not np.isfinite(batch).all() or float(batch.min()) < 0.0 or float(batch.max()) > 1.0:
            raise ValueError("Input tensor must be finite RGB values within [0, 1]")

        t0 = time.perf_counter()
        raw_outputs = self.session.run(list(self.output_names), {self.input_name: batch})
        latency_ms = (time.perf_counter() - t0) * 1000.0

        logits = np.asarray(raw_outputs[self._logit_idx], dtype=np.float32)
        fmaps = np.asarray(raw_outputs[self._fmap_idx], dtype=np.float32)
        if not np.isfinite(logits).all() or not np.isfinite(fmaps).all():
            raise ValueError("ONNX Runtime returned nonfinite logit or feat_map values")
        if logits.shape != (expected_b, 1):
            raise ValueError(f"Unexpected logit shape {logits.shape}, expected ({expected_b}, 1)")
        if fmaps.ndim != 4 or fmaps.shape[0] != expected_b or fmaps.shape[2:] != (7, 7):
            raise ValueError(f"Unexpected feat_map shape {fmaps.shape}, expected ({expected_b}, C, 7, 7)")
        return logits, fmaps, latency_ms

    def predict_crop(
        self,
        crop_rgb_224: np.ndarray,
        use_tta: bool | None = None,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Classify a single 224x224 uint8 RGB face crop using CPU-only ONNX Runtime."""
        if use_tta is None:
            tta_flag = bool(self.default_tta_enabled)
        else:
            if not isinstance(use_tta, (bool, np.bool_)):
                raise ValueError("use_tta must be a boolean or None")
            tta_flag = bool(use_tta)

        thr = self._resolve_threshold(use_tta=tta_flag, kind="image", explicit=threshold)
        batch = preprocess_tta_pair_for_onnx(crop_rgb_224) if tta_flag else preprocess_for_onnx(crop_rgb_224)
        logits, fmaps, latency_ms = self._run_batch(batch)
        probs = stable_sigmoid(logits[:, 0])
        fake_prob = float(np.mean(probs))
        verdict = "FAKE" if fake_prob >= thr else "REAL"
        return {
            "verdict": verdict,
            "fake_probability": fake_prob,
            "threshold_used": thr,
            "feat_map": fmaps[:1],
            "feature_maps": fmaps,
            "latency_ms": float(latency_ms),
            "tta_enabled": tta_flag,
            "model_version": self.model_version,
        }

    def predict_video_crops(
        self,
        crops_rgb_224: Sequence[np.ndarray],
        use_tta: bool | None = None,
        threshold: float | None = None,
        evidence_frame: str = "closest_to_mean",
    ) -> dict[str, Any]:
        """Aggregate sampled video face crops via mean probability and frozen video threshold.

        ``evidence_frame`` supports:
        - ``"closest_to_mean"`` (default, backward-compatible)
        - ``"highest_prob"`` (highest fake-probability frame for forensic visual inspection)
        Aggregate video probability and threshold verdict remain identical in both modes.
        """
        if evidence_frame not in ("closest_to_mean", "highest_prob"):
            raise ValueError(f"Unsupported evidence_frame {evidence_frame!r}; use 'closest_to_mean' or 'highest_prob'")
        if use_tta is None:
            tta_flag = bool(self.default_tta_enabled)
        else:
            if not isinstance(use_tta, (bool, np.bool_)):
                raise ValueError("use_tta must be a boolean or None")
            tta_flag = bool(use_tta)

        thr = self._resolve_threshold(use_tta=tta_flag, kind="video", explicit=threshold)
        crops = list(crops_rgb_224)
        if not crops:
            return {
                "status": "no_face",
                "verdict": None,
                "fake_probability": None,
                "threshold_used": thr,
                "frame_probabilities": [],
                "frame_count": 0,
                "representative_index": None,
                "evidence_selection_mode": evidence_frame,
                "evidence_fake_probability": None,
                "feat_map": None,
                "feature_maps": None,
                "latency_ms": 0.0,
                "tta_enabled": tta_flag,
                "model_version": self.model_version,
            }

        frame_probs: list[float] = []
        frame_fmaps: list[np.ndarray] = []
        total_latency_ms = 0.0
        for crop in crops:
            batch = preprocess_tta_pair_for_onnx(crop) if tta_flag else preprocess_for_onnx(crop)
            logits, fmaps, lat = self._run_batch(batch)
            frame_probs.append(float(np.mean(stable_sigmoid(logits[:, 0]))))
            frame_fmaps.append(fmaps)
            total_latency_ms += lat

        mean_prob = float(np.mean(frame_probs))
        if evidence_frame == "highest_prob":
            rep_idx = max(range(len(frame_probs)), key=lambda i: frame_probs[i])
        else:
            rep_idx = min(range(len(frame_probs)), key=lambda i: abs(frame_probs[i] - mean_prob))
        verdict = "FAKE" if mean_prob >= thr else "REAL"
        return {
            "status": "ok",
            "verdict": verdict,
            "fake_probability": mean_prob,
            "threshold_used": thr,
            "frame_probabilities": frame_probs,
            "frame_count": len(frame_probs),
            "representative_index": rep_idx,
            "evidence_selection_mode": evidence_frame,
            "evidence_fake_probability": float(frame_probs[rep_idx]),
            "feat_map": frame_fmaps[rep_idx][:1],
            "feature_maps": frame_fmaps[rep_idx],
            "latency_ms": float(total_latency_ms),
            "tta_enabled": tta_flag,
            "model_version": self.model_version,
        }
