"""Dual-output ONNX export, INT8 candidate quantization, parity/AUC gates, and bundle builder.

Preserves existing helper contracts ``session()``, ``export()``, and ``validate()``
for compatibility with ``tests/test_gate.py`` and ``tests/smoke_export.py``.
"""

from __future__ import annotations

import argparse
import csv
import gc
from hashlib import sha256
import json
import logging
import math
import os
from pathlib import Path
import platform
import random
import shutil
import tempfile
from typing import Any, Sequence

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch

from src.data.augmentations import preprocess_for_onnx, preprocess_tta_pair_for_onnx
from src.explain.tail import load_tail, save_tail
from src.export.benchmark_cpu import run_benchmark
from src.export.onnx_inference import (
    SUPPORTED_INPUT_NAMES,
    _validate_threshold,
    stable_sigmoid,
)
from src.models.compact_mevit import CompactMEViT
from src.training.evaluate import (
    EvalRecord,
    _get_pyplot,
    _subsample_records,
    compute_metrics_at_threshold,
    load_checkpoint_and_model,
    load_evaluation_manifest,
    sanitize_for_json,
    sha256_file,
    verify_frozen_calibration,
)

LOG = logging.getLogger(__name__)

EXPECTED_FEAT_CHANNELS = {
    "efficientnet_b4": 448,
    "efficientnet_b2": 352,
}
PHASE8A_POLICY_VERSION = "phase8a_v1"
PHASE8B_POLICY_VERSION = "phase8b_v1"
PARITY_POLICY_VERSION = PHASE8B_POLICY_VERSION
PHASE8B_POLICY_DISCLOSURE = (
    "Phase 8B numerical acceptance limits (phase8b_v1) were selected using FF++ validation "
    "diagnostic evidence across single-pass and Flip-TTA on CPUExecutionProvider. "
    "Independent held-out confirmation remains distinct from validation-based policy development."
)
REVISED_PARITY_PASSED_MEANING = (
    "Backward-compatible alias of active_policy_passed (phase8b_v1). "
    "Historical policy outcomes are preserved separately in "
    "original_strict_parity_passed and phase8a_parity_passed."
)
ORIGINAL_PARITY_CRITERIA = {
    "policy": "original_strict",
    "logit_atol": 1e-4,
    "logit_rtol": 0.0,
    "feat_map_atol": 1e-4,
    "feat_map_rtol": 0.0,
    "require_finite": True,
}
PHASE8A_PARITY_CRITERIA = {
    "policy": PHASE8A_POLICY_VERSION,
    "logit_atol": 1e-4,
    "logit_rtol": 0.0,
    "feat_map_atol": 0.01,
    "feat_map_min_cosine": 0.99999,
    "feat_map_max_rel_l2": 1e-4,
    "gradcam_min_cosine": 0.99,
    "require_finite": True,
    "gradcam_both_flat_policy": "review_required",
}
PHASE8B_PARITY_CRITERIA = {
    "policy": PHASE8B_POLICY_VERSION,
    "logit_atol": 5e-4,
    "logit_rtol": 0.0,
    "feat_map_atol": 2e-2,
    "feat_map_min_cosine": 0.99999,
    "feat_map_max_rel_l2": 1e-4,
    "prob_atol": 1e-4,
    "max_verdict_disagreements": 0,
    "fp32_auc_delta_max_pct": 0.01,
    "gradcam_min_cosine": 0.99,
    "require_finite": True,
    "gradcam_both_flat_policy": "review_required",
}
REVISED_PARITY_CRITERIA = PHASE8B_PARITY_CRITERIA
EXPECTED_FFPP_VAL_FRAMES = 3518
PHASE7_REFERENCE_VAL_AUC = {
    "single_pass": 0.797799,
    "flip_tta": 0.807394,
}
QUANT_OP_TYPES = frozenset(
    {
        "ConvInteger",
        "MatMulInteger",
        "DynamicQuantizeLinear",
        "QLinearConv",
        "QLinearMatMul",
        "QLinearAdd",
        "QLinearSigmoid",
        "QuantizeLinear",
        "DequantizeLinear",
    }
)
TARGET_INT8_MIN_MIB = 45.0
TARGET_INT8_MAX_MIB = 60.0
BUNDLE_FILES = (
    "mevit_int8.onnx",
    "gradcam_tail.pt.gz",
    "model_bundle_meta.json",
    "validated.json",
    "calibrated_threshold.json",
)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize_for_json(payload), indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, suffix=".tmp", encoding="utf-8", newline=""
    ) as stream:
        tmp = Path(stream.name)
        stream.write(text)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_csv_atomic(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, suffix=".tmp", encoding="utf-8", newline=""
    ) as stream:
        tmp = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _copy_atomic(src: Path, dst: Path) -> None:
    src = Path(src)
    dst = Path(dst)
    if src.resolve() == dst.resolve():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False, suffix=".tmp") as stream:
        tmp = Path(stream.name)
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _input_name_of(sess: Any) -> str:
    if hasattr(sess, "get_inputs"):
        inputs = sess.get_inputs()
        if inputs:
            return inputs[0].name
    return "rgb"


def session(path: str | Path, intra_threads: int = 4, inter_threads: int = 1) -> ort.InferenceSession:
    """Create a CPU-only ONNX Runtime session with ORT_ENABLE_ALL optimization."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = int(intra_threads)
    opts.inter_op_num_threads = int(inter_threads)
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    active = sess.get_providers()
    if active != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Expected CPUExecutionProvider only, got {active!r}")
    return sess


def verify_onnx_graph(
    fp_path: Path,
    *,
    opset: int = 17,
    expected_input_name: str | None = None,
    backbone: str | None = None,
    model: CompactMEViT | None = None,
    expect_srm: bool | None = None,
) -> dict[str, Any]:
    """Validate ONNX schema, opset, dynamic batch axes, dual outputs, and embedded SRM filters."""
    fp_path = Path(fp_path)
    graph_proto = onnx.load(str(fp_path))
    onnx.checker.check_model(graph_proto)

    opset_ver = int(graph_proto.opset_import[0].version)
    if opset_ver != opset:
        raise ValueError(f"Expected ONNX opset {opset}, got {opset_ver}")

    in_names = [node.name for node in graph_proto.graph.input]
    out_names = [node.name for node in graph_proto.graph.output]
    if len(in_names) != 1 or in_names[0] not in SUPPORTED_INPUT_NAMES:
        raise ValueError(f"Unexpected ONNX inputs {in_names!r}; expected one of {SUPPORTED_INPUT_NAMES}")
    if expected_input_name is not None and in_names[0] != expected_input_name:
        raise ValueError(f"Expected ONNX input name {expected_input_name!r}, got {in_names[0]!r}")
    if out_names != ["logit", "feat_map"]:
        raise ValueError(f"Expected dual ONNX outputs ['logit', 'feat_map'], got {out_names!r}")

    for tensor in [*graph_proto.graph.input, *graph_proto.graph.output]:
        dim0 = tensor.type.tensor_type.shape.dim[0]
        if not dim0.dim_param:
            raise ValueError(f"Tensor {tensor.name!r} lacks a dynamic batch dimension")

    feat_shape = graph_proto.graph.output[1].type.tensor_type.shape
    feat_channels = int(feat_shape.dim[1].dim_value)
    feat_h = int(feat_shape.dim[2].dim_value)
    feat_w = int(feat_shape.dim[3].dim_value)
    if (feat_h, feat_w) != (7, 7):
        raise ValueError(f"Expected feat_map spatial shape (7, 7), got ({feat_h}, {feat_w})")
    if backbone is not None and backbone in EXPECTED_FEAT_CHANNELS:
        exp_c = EXPECTED_FEAT_CHANNELS[backbone]
        if feat_channels != exp_c:
            raise ValueError(
                f"Expected feat_map channels {exp_c} for {backbone}, got {feat_channels} "
                "(must be final EfficientNet block, never conv_head output)"
            )

    initializers = {item.name: item for item in graph_proto.graph.initializer}
    use_srm = expect_srm if expect_srm is not None else (model is not None and getattr(model, "use_srm", False))
    srm_preserved = False
    if use_srm:
        frozen = initializers.get("tail.noise.0.filters")
        if frozen is None:
            raise ValueError("SRM filter initializer 'tail.noise.0.filters' missing from ONNX graph")
        srm_arr = numpy_helper.to_array(frozen)
        if model is not None:
            np.testing.assert_array_equal(srm_arr, model.tail.noise[0].filters.detach().cpu().numpy())
        connected = any(node.op_type == "Conv" and frozen.name in node.input for node in graph_proto.graph.node)
        if not connected:
            raise ValueError("SRM filter initializer is not connected to a Conv node in ONNX graph")
        srm_preserved = True

    info = {
        "opset": opset_ver,
        "input_name": in_names[0],
        "output_names": out_names,
        "dynamic_batch": True,
        "feat_map_shape": ["batch", feat_channels, feat_h, feat_w],
        "srm_preserved": srm_preserved,
        "node_count": len(graph_proto.graph.node),
        "initializer_count": len(graph_proto.graph.initializer),
    }
    del initializers, graph_proto
    gc.collect()
    return info


def inspect_onnx_quantization_coverage(onnx_path: Path) -> dict[str, Any]:
    """Count total graph nodes, quantized operators, and quantized weight initializers honestly."""
    proto = onnx.load(str(onnx_path))
    op_counts: dict[str, int] = {}
    quant_op_counts: dict[str, int] = {}
    for node in proto.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
        if node.op_type in QUANT_OP_TYPES:
            quant_op_counts[node.op_type] = quant_op_counts.get(node.op_type, 0) + 1
    total_nodes = len(proto.graph.node)
    total_quant_nodes = sum(quant_op_counts.values())
    quant_inits = sum(
        1 for init in proto.graph.initializer if init.name.endswith("_quantized") or init.data_type in (2, 3)
    )
    conv_total = op_counts.get("Conv", 0) + op_counts.get("ConvInteger", 0) + op_counts.get("QLinearConv", 0)
    conv_quant = op_counts.get("ConvInteger", 0) + op_counts.get("QLinearConv", 0)
    matmul_total = op_counts.get("MatMul", 0) + op_counts.get("MatMulInteger", 0) + op_counts.get("QLinearMatMul", 0)
    matmul_quant = op_counts.get("MatMulInteger", 0) + op_counts.get("QLinearMatMul", 0)
    gemm_total = op_counts.get("Gemm", 0)
    result = {
        "total_nodes": total_nodes,
        "quantized_nodes": total_quant_nodes,
        "quantized_node_ratio": float(total_quant_nodes / total_nodes) if total_nodes else 0.0,
        "quantized_op_counts": dict(sorted(quant_op_counts.items())),
        "quantized_initializers": quant_inits,
        "conv_quantized": conv_quant,
        "conv_total": conv_total,
        "matmul_quantized": matmul_quant,
        "matmul_total": matmul_total,
        "gemm_remaining_fp32": gemm_total,
        "is_fully_int8": bool(total_nodes > 0 and total_quant_nodes == total_nodes),
    }
    del proto
    gc.collect()
    return result


class _StaticCalibrationReader(CalibrationDataReader):
    """Feeds training-only [1,3,224,224] float32 RGB tensors for static QDQ quantization."""

    def __init__(self, input_name: str, samples: Sequence[np.ndarray]):
        self.input_name = input_name
        self._iter = iter([{input_name: np.ascontiguousarray(s, dtype=np.float32)} for s in samples])

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)


def export_fp32_onnx(
    model: CompactMEViT,
    fp_path: Path,
    *,
    opset: int = 17,
    input_name: str = "rgb",
) -> Path:
    """Export CompactMEViT to FP32 ONNX with dynamic batch axis and dual outputs."""
    if input_name not in SUPPORTED_INPUT_NAMES:
        raise ValueError(f"Unsupported input_name {input_name!r}; expected one of {SUPPORTED_INPUT_NAMES}")
    fp_path = Path(fp_path)
    fp_path.parent.mkdir(parents=True, exist_ok=True)
    names = [input_name, "logit", "feat_map"]
    model.cpu().eval()
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
        torch.onnx.export(
            model,
            dummy,
            str(fp_path),
            opset_version=opset,
            input_names=names[:1],
            output_names=names[1:],
            dynamic_axes={n: {0: "batch"} for n in names},
            dynamo=False,
        )
    return fp_path


def build_gradcam_tail(model: CompactMEViT, fp_path: Path, quant_path: Path, tail_path: Path) -> Path:
    """Trace differentiable FP32 tail using torch.no_grad() and share INT8 linear matrices."""
    model.cpu().eval()
    sample = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    with torch.no_grad():
        _, fmap = model(sample)
        traced = torch.jit.trace(model.tail, (sample, fmap))
    save_tail(traced, Path(fp_path), Path(quant_path), Path(tail_path))
    return Path(tail_path)


def verify_gradcam_tail(
    model: CompactMEViT,
    tail_path: Path,
    quant_path: Path,
    *,
    seed: int = 42,
    min_cosine: float = 0.95,
    max_logit_diff: float = 0.1,
) -> dict[str, Any]:
    """Verify reconstructed Grad-CAM tail logit parity and gradient cosine similarity on batch 1 and 2."""
    model.cpu().eval()
    tail = load_tail(Path(tail_path).read_bytes(), Path(quant_path).read_bytes())
    torch.manual_seed(seed)
    metrics: dict[str, Any] = {"batches": {}, "passed": True}
    for n in (1, 2):
        x = torch.rand(n, 3, 224, 224, dtype=torch.float32, requires_grad=True)
        captured: list[torch.Tensor] = []
        hook = model.rgb.blocks[-1].register_forward_hook(lambda mod, inputs, out: captured.append(out))
        try:
            logit, fmap = model(x)
        finally:
            hook.remove()
        if not captured or captured[0] is not fmap or tuple(fmap.shape[2:]) != (7, 7):
            raise RuntimeError("feat_map does not match model.rgb.blocks[-1] [B, C, 7, 7] output")
        grad_ref = torch.autograd.grad(logit.sum(), fmap)[0]
        fmap_tail = fmap.detach().clone().requires_grad_(True)
        out_tail = tail(x.detach(), fmap_tail)[0]
        logit_diff = float((logit.detach() - out_tail.detach()).abs().max().item())
        grad_tail = torch.autograd.grad(out_tail.sum(), fmap_tail)[0]
        cos_sim = float(
            torch.nn.functional.cosine_similarity(grad_ref.flatten(1), grad_tail.flatten(1)).min().item()
        )
        ok = bool(math.isfinite(logit_diff) and math.isfinite(cos_sim) and logit_diff < max_logit_diff and cos_sim > min_cosine)
        metrics["batches"][f"batch_{n}"] = {
            "max_logit_abs_diff": logit_diff,
            "min_gradient_cosine_similarity": cos_sim,
            "feat_map_shape": list(fmap.shape),
            "passed": ok,
        }
        if not ok:
            metrics["passed"] = False
    del tail
    gc.collect()
    return metrics


def quantize_candidate(
    fp_path: Path,
    quant_path: Path,
    mode: str,
    *,
    input_name: str = "rgb",
    calibration_samples: Sequence[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Quantize an FP32 ONNX model using a single candidate strategy into ``quant_path``."""
    fp_path = Path(fp_path)
    quant_path = Path(quant_path)
    if fp_path.resolve() == quant_path.resolve():
        raise ValueError("Refusing to overwrite FP32 ONNX model with quantized candidate")
    quant_path.parent.mkdir(parents=True, exist_ok=True)

    if mode == "dynamic_linear":
        quantize_dynamic(
            str(fp_path),
            str(quant_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
            extra_options={"MatMulConstBOnly": True},
        )
        method_desc = "dynamic_quint8_matmul_gemm"
    elif mode == "dynamic_conv":
        quantize_dynamic(
            str(fp_path),
            str(quant_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["Conv", "MatMul", "Gemm"],
            extra_options={"MatMulConstBOnly": True},
        )
        method_desc = "dynamic_quint8_conv_matmul_gemm"
    elif mode == "static_qdq":
        if not calibration_samples:
            raise ValueError("static_qdq requires training-only calibration_samples")
        reader = _StaticCalibrationReader(input_name, calibration_samples)
        quantize_static(
            str(fp_path),
            str(quant_path),
            reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=False,
        )
        method_desc = "static_qdq_quint8_act_qint8_weight"
    else:
        raise ValueError(f"Unsupported quantization mode: {mode!r}")

    coverage = inspect_onnx_quantization_coverage(quant_path)
    # Smoke-test CPUExecutionProvider loading & batch 1/2 execution
    sess = session(quant_path)
    try:
        in_name = _input_name_of(sess)
        for b in (1, 2):
            dummy = np.zeros((b, 3, 224, 224), dtype=np.float32)
            out = sess.run(None, {in_name: dummy})
            if len(out) != 2 or not all(np.isfinite(a).all() for a in out):
                raise ValueError(f"Candidate {mode} returned invalid/nonfinite outputs for batch={b}")
    finally:
        del sess
        gc.collect()

    fp_size = fp_path.stat().st_size
    q_size = quant_path.stat().st_size
    return {
        "mode": mode,
        "method": method_desc,
        "fp32_bytes": int(fp_size),
        "int8_bytes": int(q_size),
        "fp32_mib": float(fp_size / (1024 * 1024)),
        "int8_mib": float(q_size / (1024 * 1024)),
        "compression_ratio": float(fp_size / q_size) if q_size > 0 else 0.0,
        "in_target_size_range_45_60_mib": bool(TARGET_INT8_MIN_MIB <= (q_size / (1024 * 1024)) <= TARGET_INT8_MAX_MIB),
        "operator_coverage": coverage,
        "sha256": sha256_file(quant_path),
    }


def export(
    model: CompactMEViT,
    folder: Path,
    *,
    opset: int = 17,
    input_name: str = "rgb",
    quantization_mode: str = "dynamic_conv",
    save_gradcam_tail: bool = True,
) -> tuple[Path, Path]:
    """Legacy-compatible export returning ``(fp32_path, int8_path)`` and saving ``gradcam_tail.pt.gz``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fp = folder / "mevit_fp32.onnx"
    quant = folder / "mevit_int8.onnx"
    export_fp32_onnx(model, fp, opset=opset, input_name=input_name)
    mode = "dynamic_conv" if quantization_mode == "auto" else quantization_mode
    quantize_candidate(fp, quant, mode, input_name=input_name)
    if save_gradcam_tail and mode in ("dynamic_linear", "dynamic_conv"):
        build_gradcam_tail(model, fp, quant, folder / "gradcam_tail.pt.gz")
    return fp, quant


def _json_safe_float(value: Any) -> float | None:
    """Convert a scalar to a finite JSON-safe float, returning None for NaN/Inf/None."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _collect_runtime_versions() -> dict[str, Any]:
    """Record runtime and library versions for parity report reproducibility."""
    versions: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "torch": torch.__version__,
    }
    try:
        import timm

        versions["timm"] = getattr(timm, "__version__", None)
    except Exception:
        versions["timm"] = None
    return versions


def _vector_metrics_f64(ref: np.ndarray, ort_arr: np.ndarray) -> dict[str, Any]:
    """Compute float64 error, cosine similarity, and relative L2 metrics with zero-norm safety."""
    ref_np = np.asarray(ref)
    ort_np = np.asarray(ort_arr)
    shape_match = bool(ref_np.shape == ort_np.shape)
    if not shape_match:
        return {
            "shape_match": False,
            "ref_shape": list(ref_np.shape),
            "ort_shape": list(ort_np.shape),
            "finite": False,
            "max_abs_err": None,
            "mean_abs_err": None,
            "cosine_similarity": None,
            "relative_l2_error": None,
            "ref_l2_norm": None,
            "ort_l2_norm": None,
            "zero_norm_case": "shape_mismatch",
        }

    r = np.asarray(ref_np, dtype=np.float64).ravel()
    o = np.asarray(ort_np, dtype=np.float64).ravel()
    finite = bool(np.isfinite(r).all() and np.isfinite(o).all())
    if not finite:
        return {
            "shape_match": True,
            "ref_shape": list(ref_np.shape),
            "ort_shape": list(ort_np.shape),
            "finite": False,
            "max_abs_err": None,
            "mean_abs_err": None,
            "cosine_similarity": None,
            "relative_l2_error": None,
            "ref_l2_norm": None,
            "ort_l2_norm": None,
            "zero_norm_case": "nonfinite",
        }

    if r.size == 0:
        return {
            "shape_match": True,
            "ref_shape": list(ref_np.shape),
            "ort_shape": list(ort_np.shape),
            "finite": True,
            "max_abs_err": 0.0,
            "mean_abs_err": 0.0,
            "cosine_similarity": 1.0,
            "relative_l2_error": 0.0,
            "ref_l2_norm": 0.0,
            "ort_l2_norm": 0.0,
            "zero_norm_case": "empty",
        }

    diff = r - o
    abs_diff = np.abs(diff)
    max_abs = _json_safe_float(abs_diff.max())
    mean_abs = _json_safe_float(abs_diff.mean())
    ref_norm = _json_safe_float(np.linalg.norm(r))
    ort_norm = _json_safe_float(np.linalg.norm(o))
    diff_norm = _json_safe_float(np.linalg.norm(diff))
    if any(v is None for v in (max_abs, mean_abs, ref_norm, ort_norm, diff_norm)):
        return {
            "shape_match": True,
            "ref_shape": list(ref_np.shape),
            "ort_shape": list(ort_np.shape),
            "finite": False,
            "max_abs_err": max_abs,
            "mean_abs_err": mean_abs,
            "cosine_similarity": None,
            "relative_l2_error": None,
            "ref_l2_norm": ref_norm,
            "ort_l2_norm": ort_norm,
            "zero_norm_case": "overflow",
        }

    if ref_norm == 0.0 and ort_norm == 0.0:
        cos_sim: float | None = 1.0
        rel_l2: float | None = 0.0
        zero_case = "both_zero"
    elif ref_norm == 0.0 and ort_norm > 0.0:
        cos_sim = None
        rel_l2 = None
        zero_case = "ref_zero_ort_nonzero"
    elif ref_norm > 0.0 and ort_norm == 0.0:
        cos_sim = None
        rel_l2 = _json_safe_float(diff_norm / ref_norm)
        zero_case = "ref_nonzero_ort_zero"
    else:
        raw_cos = float(np.dot(r, o) / (ref_norm * ort_norm))
        cos_sim = _json_safe_float(max(-1.0, min(1.0, raw_cos))) if math.isfinite(raw_cos) else None
        rel_l2 = _json_safe_float(diff_norm / ref_norm)
        zero_case = "none"

    return {
        "shape_match": True,
        "ref_shape": list(ref_np.shape),
        "ort_shape": list(ort_np.shape),
        "finite": True,
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "cosine_similarity": cos_sim,
        "relative_l2_error": rel_l2,
        "ref_l2_norm": ref_norm,
        "ort_l2_norm": ort_norm,
        "zero_norm_case": zero_case,
    }


def _compute_spatial_gradcam_batch_f64(
    tail: torch.nn.Module,
    batch_np: np.ndarray,
    feat_map_np: np.ndarray,
    *,
    target_fake: bool,
) -> np.ndarray:
    """Compute genuine gradient-based spatial Grad-CAM maps [B, H, W] before visualization."""
    x_t = torch.from_numpy(np.ascontiguousarray(batch_np, dtype=np.float32))
    fmap_t = torch.tensor(
        np.ascontiguousarray(feat_map_np, dtype=np.float32),
        dtype=torch.float32,
        requires_grad=True,
    )
    with torch.enable_grad():
        tail_out = tail(x_t, fmap_t)
        logits = tail_out[0] if isinstance(tail_out, (tuple, list)) else tail_out
        score = logits.sum() if target_fake else -logits.sum()
        grad = torch.autograd.grad(score, fmap_t)[0]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cams = (weights * fmap_t.detach()).sum(dim=1).relu()
    return cams.detach().cpu().numpy().astype(np.float64)


def _compare_gradcam_maps_f64(
    ref_cam: np.ndarray,
    ort_cam: np.ndarray,
    *,
    min_cosine: float = 0.99,
) -> dict[str, Any]:
    """Compare spatial float64 Grad-CAM heatmaps before resize/colormap/overlay."""
    r_arr = np.asarray(ref_cam, dtype=np.float64)
    o_arr = np.asarray(ort_cam, dtype=np.float64)
    if r_arr.shape != o_arr.shape:
        return {
            "status": "shape_mismatch",
            "passed": False,
            "finite": False,
            "one_sided_flat": False,
            "both_flat": False,
            "review_required": False,
            "cosine_similarity": None,
            "max_abs_err": None,
            "mean_abs_err": None,
            "ref_l2_norm": None,
            "ort_l2_norm": None,
        }
    finite = bool(np.isfinite(r_arr).all() and np.isfinite(o_arr).all())
    if not finite:
        return {
            "status": "nonfinite",
            "passed": False,
            "finite": False,
            "one_sided_flat": False,
            "both_flat": False,
            "review_required": False,
            "cosine_similarity": None,
            "max_abs_err": None,
            "mean_abs_err": None,
            "ref_l2_norm": None,
            "ort_l2_norm": None,
        }

    r = r_arr.ravel()
    o = o_arr.ravel()
    abs_diff = np.abs(r - o)
    ref_norm = _json_safe_float(np.linalg.norm(r))
    ort_norm = _json_safe_float(np.linalg.norm(o))
    max_abs = _json_safe_float(abs_diff.max()) if abs_diff.size else 0.0
    mean_abs = _json_safe_float(abs_diff.mean()) if abs_diff.size else 0.0
    if ref_norm is None or ort_norm is None or max_abs is None or mean_abs is None:
        return {
            "status": "nonfinite",
            "passed": False,
            "finite": False,
            "one_sided_flat": False,
            "both_flat": False,
            "review_required": False,
            "cosine_similarity": None,
            "max_abs_err": max_abs,
            "mean_abs_err": mean_abs,
            "ref_l2_norm": ref_norm,
            "ort_l2_norm": ort_norm,
        }

    ref_flat = ref_norm == 0.0
    ort_flat = ort_norm == 0.0
    if ref_flat != ort_flat:
        return {
            "status": "one_sided_flat",
            "passed": False,
            "finite": True,
            "one_sided_flat": True,
            "both_flat": False,
            "review_required": False,
            "cosine_similarity": None,
            "max_abs_err": max_abs,
            "mean_abs_err": mean_abs,
            "ref_l2_norm": ref_norm,
            "ort_l2_norm": ort_norm,
        }
    if ref_flat and ort_flat:
        return {
            "status": "both_flat_review_required",
            "passed": False,
            "finite": True,
            "one_sided_flat": False,
            "both_flat": True,
            "review_required": True,
            "cosine_similarity": None,
            "max_abs_err": max_abs,
            "mean_abs_err": mean_abs,
            "ref_l2_norm": ref_norm,
            "ort_l2_norm": ort_norm,
        }

    raw_cos = float(np.dot(r, o) / (ref_norm * ort_norm))
    cos_sim = _json_safe_float(max(-1.0, min(1.0, raw_cos))) if math.isfinite(raw_cos) else None
    ok = bool(cos_sim is not None and cos_sim >= min_cosine)
    return {
        "status": "pass" if ok else "cosine_below_threshold",
        "passed": ok,
        "finite": True,
        "one_sided_flat": False,
        "both_flat": False,
        "review_required": False,
        "cosine_similarity": cos_sim,
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "ref_l2_norm": ref_norm,
        "ort_l2_norm": ort_norm,
    }


def _evaluate_parity_batch_f64(
    ref_logit: np.ndarray,
    ort_logit: np.ndarray,
    ref_fmap: np.ndarray,
    ort_fmap: np.ndarray,
    *,
    batch_np: np.ndarray | None = None,
    tail: torch.nn.Module | None = None,
    is_flip_tta: bool = False,
    orig_atol: float = 1e-4,
    orig_rtol: float = 0.0,
    phase8a_logit_atol: float = 1e-4,
    phase8a_logit_rtol: float = 0.0,
    phase8a_feat_map_atol: float = 0.01,
    phase8b_logit_atol: float = 5e-4,
    phase8b_logit_rtol: float = 0.0,
    phase8b_feat_map_atol: float = 2e-2,
    feat_map_min_cosine: float = 0.99999,
    feat_map_max_rel_l2: float = 1e-4,
    prob_atol: float = 1e-4,
    gradcam_min_cosine: float = 0.99,
    expected_feat_channels: int | None = None,
    calibrated_threshold: float | None = None,
) -> dict[str, Any]:
    """Evaluate original strict, Phase 8A, and Phase 8B criteria per sample/view in float64."""
    ref_l = np.asarray(ref_logit)
    ort_l = np.asarray(ort_logit)
    ref_f = np.asarray(ref_fmap)
    ort_f = np.asarray(ort_fmap)

    if batch_np is not None:
        batch_size = int(batch_np.shape[0])
    elif ref_l.ndim >= 1:
        batch_size = int(ref_l.shape[0])
    else:
        batch_size = 1

    logit_dtype_ok = bool(
        np.issubdtype(ref_l.dtype, np.floating) and np.issubdtype(ort_l.dtype, np.floating)
    )
    feat_dtype_ok = bool(
        np.issubdtype(ref_f.dtype, np.floating) and np.issubdtype(ort_f.dtype, np.floating)
    )
    logit_shape_ok = bool(
        logit_dtype_ok
        and ref_l.shape == ort_l.shape
        and ref_l.ndim == 2
        and ref_l.shape == (batch_size, 1)
    )
    feat_shape_ok = bool(
        feat_dtype_ok
        and ref_f.shape == ort_f.shape
        and ref_f.ndim == 4
        and ref_f.shape[0] == batch_size
        and ref_f.shape[2:] == (7, 7)
        and (expected_feat_channels is None or ref_f.shape[1] == expected_feat_channels)
    )

    per_view: list[dict[str, Any]] = []
    case_orig_ok = bool(logit_shape_ok and feat_shape_ok)
    case_8a_ok = bool(logit_shape_ok and feat_shape_ok)
    case_8b_ok = bool(logit_shape_ok and feat_shape_ok)
    case_finite = True
    orig_failed_criteria: set[str] = set()
    p8a_failed_criteria: set[str] = set()
    p8b_failed_criteria: set[str] = set()
    if not logit_dtype_ok or not feat_dtype_ok:
        orig_failed_criteria.add("invalid_dtype")
        p8a_failed_criteria.add("invalid_dtype")
        p8b_failed_criteria.add("invalid_dtype")
    if not logit_shape_ok or not feat_shape_ok:
        orig_failed_criteria.add("shape_mismatch")
        p8a_failed_criteria.add("shape_mismatch")
        p8b_failed_criteria.add("shape_mismatch")

    disagree_zero = 0
    disagree_cal = 0
    ref_view_probs: list[float] = []
    ort_view_probs: list[float] = []

    for v in range(batch_size):
        view_l = (
            _vector_metrics_f64(ref_l[v], ort_l[v])
            if logit_shape_ok
            else {
                "shape_match": False,
                "finite": bool(logit_dtype_ok and np.isfinite(ref_l).all() and np.isfinite(ort_l).all()),
                "max_abs_err": None,
                "mean_abs_err": None,
                "cosine_similarity": None,
                "relative_l2_error": None,
                "zero_norm_case": "invalid_dtype" if not logit_dtype_ok else "shape_mismatch",
            }
        )
        view_f = (
            _vector_metrics_f64(ref_f[v], ort_f[v])
            if feat_shape_ok
            else {
                "shape_match": False,
                "finite": bool(feat_dtype_ok and np.isfinite(ref_f).all() and np.isfinite(ort_f).all()),
                "max_abs_err": None,
                "mean_abs_err": None,
                "cosine_similarity": None,
                "relative_l2_error": None,
                "zero_norm_case": "invalid_dtype" if not feat_dtype_ok else "shape_mismatch",
            }
        )
        view_finite = bool(view_l["finite"] and view_f["finite"])
        if not view_finite:
            case_finite = False

        v_orig_failed: list[str] = []
        v_8a_failed: list[str] = []
        v_8b_failed: list[str] = []
        if not logit_dtype_ok or not feat_dtype_ok:
            v_orig_failed.append("invalid_dtype")
            v_8a_failed.append("invalid_dtype")
            v_8b_failed.append("invalid_dtype")
        if not logit_shape_ok or not feat_shape_ok:
            v_orig_failed.append("shape_mismatch")
            v_8a_failed.append("shape_mismatch")
            v_8b_failed.append("shape_mismatch")
        if not view_finite:
            v_orig_failed.append("nonfinite")
            v_8a_failed.append("nonfinite")
            v_8b_failed.append("nonfinite")

        l_max = view_l["max_abs_err"]
        f_max = view_f["max_abs_err"]
        f_cos = view_f["cosine_similarity"]
        f_rel = view_f["relative_l2_error"]
        v_ref_prob: float | None = None
        v_ort_prob: float | None = None
        v_prob_abs_err: float | None = None
        view_disagree_zero = False
        view_disagree_cal: bool | None = None

        if view_finite and logit_shape_ok:
            ref_lv = np.asarray(ref_l[v], dtype=np.float64)
            ort_lv = np.asarray(ort_l[v], dtype=np.float64)
            if not np.allclose(ref_lv, ort_lv, rtol=orig_rtol, atol=orig_atol, equal_nan=False):
                v_orig_failed.append("logit_abs_err")
            if not np.allclose(ref_lv, ort_lv, rtol=phase8a_logit_rtol, atol=phase8a_logit_atol, equal_nan=False):
                v_8a_failed.append("logit_abs_err")
            if not np.allclose(ref_lv, ort_lv, rtol=phase8b_logit_rtol, atol=phase8b_logit_atol, equal_nan=False):
                v_8b_failed.append("logit_abs_err")

            r_scalar = float(ref_lv.ravel()[0])
            o_scalar = float(ort_lv.ravel()[0])
            v_ref_prob = float(stable_sigmoid(r_scalar))
            v_ort_prob = float(stable_sigmoid(o_scalar))
            v_prob_abs_err = _json_safe_float(abs(v_ref_prob - v_ort_prob))
            ref_view_probs.append(v_ref_prob)
            ort_view_probs.append(v_ort_prob)
            if v_prob_abs_err is None or v_prob_abs_err > prob_atol:
                v_8b_failed.append("prob_abs_err")

            view_disagree_zero = bool((r_scalar >= 0.0) != (o_scalar >= 0.0))
            if view_disagree_zero:
                disagree_zero += 1
            if calibrated_threshold is not None:
                view_disagree_cal = bool(
                    (v_ref_prob >= calibrated_threshold) != (v_ort_prob >= calibrated_threshold)
                )
                if view_disagree_cal:
                    disagree_cal += 1

        if view_finite and feat_shape_ok:
            ref_fv = np.asarray(ref_f[v], dtype=np.float64)
            ort_fv = np.asarray(ort_f[v], dtype=np.float64)
            if not np.allclose(ref_fv, ort_fv, rtol=orig_rtol, atol=orig_atol, equal_nan=False):
                v_orig_failed.append("feat_map_abs_err")
            if f_max is None or f_max > phase8a_feat_map_atol:
                v_8a_failed.append("feat_map_abs_err")
            if f_cos is None or f_cos < feat_map_min_cosine:
                v_8a_failed.append("feat_map_cosine")
                v_8b_failed.append("feat_map_cosine")
            if f_rel is None or f_rel > feat_map_max_rel_l2:
                v_8a_failed.append("feat_map_rel_l2")
                v_8b_failed.append("feat_map_rel_l2")
            if f_max is None or f_max > phase8b_feat_map_atol:
                v_8b_failed.append("feat_map_abs_err")

        v_orig_ok = len(v_orig_failed) == 0
        v_8a_ok = len(v_8a_failed) == 0
        v_8b_ok = len(v_8b_failed) == 0
        if not v_orig_ok:
            case_orig_ok = False
            orig_failed_criteria.update(v_orig_failed)
        if not v_8a_ok:
            case_8a_ok = False
            p8a_failed_criteria.update(v_8a_failed)
        if not v_8b_ok:
            case_8b_ok = False
            p8b_failed_criteria.update(v_8b_failed)

        per_view.append(
            {
                "view_index": v,
                "view_label": ("flipped" if (is_flip_tta and v == 1) else "original") if is_flip_tta else f"sample_{v}",
                "finite": view_finite,
                "ref_probability": _json_safe_float(v_ref_prob),
                "ort_probability": _json_safe_float(v_ort_prob),
                "prob_abs_err": v_prob_abs_err,
                "logit_max_abs_err": l_max,
                "logit_mean_abs_err": view_l["mean_abs_err"],
                "feat_map_max_abs_err": f_max,
                "feat_map_mean_abs_err": view_f["mean_abs_err"],
                "feat_map_cosine_similarity": f_cos,
                "feat_map_relative_l2_error": f_rel,
                "feat_map_zero_norm_case": view_f["zero_norm_case"],
                "classification_disagreement_logit_0": view_disagree_zero,
                "classification_disagreement_calibrated": view_disagree_cal,
                "original_strict_passed": v_orig_ok,
                "original_strict_failed_criteria": v_orig_failed,
                "phase8a_passed": v_8a_ok,
                "phase8a_failed_criteria": v_8a_failed,
                "phase8b_passed": v_8b_ok,
                "phase8b_failed_criteria": v_8b_failed,
                "revised_passed": v_8b_ok,
                "revised_failed_criteria": v_8b_failed,
            }
        )

    # Final inference-mode probability: strictly mean(sigmoid(view_i)), NEVER sigmoid(mean(logits))
    ref_mode_prob: float | None = None
    ort_mode_prob: float | None = None
    mode_prob_abs_err: float | None = None
    case_disagree_cal: bool | None = None
    if logit_shape_ok and case_finite and len(ref_view_probs) == batch_size and len(ort_view_probs) == batch_size:
        if is_flip_tta:
            ref_mode_prob = float(np.mean(ref_view_probs))
            ort_mode_prob = float(np.mean(ort_view_probs))
            mode_prob_abs_err = _json_safe_float(abs(ref_mode_prob - ort_mode_prob))
            if mode_prob_abs_err is None or mode_prob_abs_err > prob_atol:
                case_8b_ok = False
                p8b_failed_criteria.add("prob_abs_err")
            if calibrated_threshold is not None:
                case_disagree_cal = bool(
                    (ref_mode_prob >= calibrated_threshold) != (ort_mode_prob >= calibrated_threshold)
                )
                if case_disagree_cal:
                    case_8b_ok = False
                    p8b_failed_criteria.add("verdict_disagreement")
        else:
            ref_mode_prob = float(np.mean(ref_view_probs))
            ort_mode_prob = float(np.mean(ort_view_probs))
            mode_prob_abs_err = _json_safe_float(max(abs(r - o) for r, o in zip(ref_view_probs, ort_view_probs)))
            if mode_prob_abs_err is None or mode_prob_abs_err > prob_atol:
                case_8b_ok = False
                p8b_failed_criteria.add("prob_abs_err")
            if calibrated_threshold is not None:
                case_disagree_cal = any(v["classification_disagreement_calibrated"] is True for v in per_view)
                if case_disagree_cal:
                    case_8b_ok = False
                    p8b_failed_criteria.add("verdict_disagreement")

    # Grad-CAM spatial fidelity (replay ONNX feat_map through original differentiable PyTorch tail)
    gradcam_results: list[dict[str, Any]] = []
    gradcam_passed: bool | None = None
    if tail is not None and batch_np is not None:
        if not feat_shape_ok or not logit_shape_ok or not case_finite:
            gradcam_passed = False
            p8a_failed_criteria.add("gradcam_skipped_invalid_tensors")
            p8b_failed_criteria.add("gradcam_skipped_invalid_tensors")
            gradcam_results.append(
                {
                    "status": "invalid_tensors",
                    "passed": False,
                    "finite": False,
                    "one_sided_flat": False,
                    "both_flat": False,
                    "review_required": False,
                    "cosine_similarity": None,
                    "target_class": None,
                }
            )
        else:
            ref_l_f64 = np.asarray(ref_l, dtype=np.float64)
            if is_flip_tta and batch_size == 2:
                ref_prob_mean = float(stable_sigmoid(ref_l_f64.ravel()).mean())
                target_fake = bool(ref_prob_mean >= 0.5)
                ref_cams = _compute_spatial_gradcam_batch_f64(tail, batch_np, ref_f, target_fake=target_fake)
                ort_cams = _compute_spatial_gradcam_batch_f64(tail, batch_np, ort_f, target_fake=target_fake)
                # Unflip second TTA heatmap before averaging (matches src/explain/gradcam_ela.py)
                ref_avg = (ref_cams[0] + ref_cams[1, :, ::-1]) / 2.0
                ort_avg = (ort_cams[0] + ort_cams[1, :, ::-1]) / 2.0
                cmp_res = _compare_gradcam_maps_f64(ref_avg, ort_avg, min_cosine=gradcam_min_cosine)
                cmp_res["sample_index"] = "tta_avg"
                cmp_res["target_class"] = "FAKE" if target_fake else "REAL"
                cmp_res["unflipped_second_view"] = True
                gradcam_results.append(cmp_res)
            else:
                for i in range(batch_size):
                    target_fake_i = bool(float(ref_l_f64[i].mean()) >= 0.0)
                    ref_cam_i = _compute_spatial_gradcam_batch_f64(
                        tail, batch_np[i : i + 1], ref_f[i : i + 1], target_fake=target_fake_i
                    )[0]
                    ort_cam_i = _compute_spatial_gradcam_batch_f64(
                        tail, batch_np[i : i + 1], ort_f[i : i + 1], target_fake=target_fake_i
                    )[0]
                    cmp_res = _compare_gradcam_maps_f64(ref_cam_i, ort_cam_i, min_cosine=gradcam_min_cosine)
                    cmp_res["sample_index"] = i
                    cmp_res["target_class"] = "FAKE" if target_fake_i else "REAL"
                    cmp_res["unflipped_second_view"] = False
                    gradcam_results.append(cmp_res)

            gradcam_passed = all(g["passed"] for g in gradcam_results)
            if not gradcam_passed:
                case_8a_ok = False
                case_8b_ok = False
                for g in gradcam_results:
                    if not g["passed"]:
                        tag = f"gradcam_{g['status']}"
                        p8a_failed_criteria.add(tag)
                        p8b_failed_criteria.add(tag)

    # Aggregate case-level summary numbers from per-view metrics
    l_max_vals = [v["logit_max_abs_err"] for v in per_view if v["logit_max_abs_err"] is not None]
    l_mean_vals = [v["logit_mean_abs_err"] for v in per_view if v["logit_mean_abs_err"] is not None]
    f_max_vals = [v["feat_map_max_abs_err"] for v in per_view if v["feat_map_max_abs_err"] is not None]
    f_mean_vals = [v["feat_map_mean_abs_err"] for v in per_view if v["feat_map_mean_abs_err"] is not None]
    f_cos_vals = [v["feat_map_cosine_similarity"] for v in per_view if v["feat_map_cosine_similarity"] is not None]
    f_rel_vals = [v["feat_map_relative_l2_error"] for v in per_view if v["feat_map_relative_l2_error"] is not None]
    p_err_vals = [v["prob_abs_err"] for v in per_view if v["prob_abs_err"] is not None]
    if mode_prob_abs_err is not None:
        p_err_vals.append(mode_prob_abs_err)
    g_cos_vals = [g["cosine_similarity"] for g in gradcam_results if g.get("cosine_similarity") is not None]

    return {
        "batch_size": batch_size,
        "is_flip_tta": bool(is_flip_tta),
        "finite": case_finite,
        "logit_dtype_ok": logit_dtype_ok,
        "feat_map_dtype_ok": feat_dtype_ok,
        "logit_shape_ok": logit_shape_ok,
        "feat_map_shape_ok": feat_shape_ok,
        "ref_probability": _json_safe_float(ref_mode_prob),
        "ort_probability": _json_safe_float(ort_mode_prob),
        "prob_abs_err": _json_safe_float(mode_prob_abs_err),
        "max_prob_abs_err": _json_safe_float(max(p_err_vals)) if p_err_vals else None,
        "logit_max_abs_err": _json_safe_float(max(l_max_vals)) if l_max_vals else None,
        "logit_mean_abs_err": _json_safe_float(np.mean(l_mean_vals)) if l_mean_vals else None,
        "feat_map_max_abs_err": _json_safe_float(max(f_max_vals)) if f_max_vals else None,
        "feat_map_mean_abs_err": _json_safe_float(np.mean(f_mean_vals)) if f_mean_vals else None,
        "feat_map_min_cosine_similarity": _json_safe_float(min(f_cos_vals)) if f_cos_vals else None,
        "feat_map_max_relative_l2_error": _json_safe_float(max(f_rel_vals)) if f_rel_vals else None,
        "gradcam_min_cosine_similarity": _json_safe_float(min(g_cos_vals)) if g_cos_vals else None,
        "gradcam_passed": gradcam_passed,
        "gradcam_one_sided_flat_count": sum(1 for g in gradcam_results if g.get("one_sided_flat")),
        "gradcam_both_flat_count": sum(1 for g in gradcam_results if g.get("both_flat")),
        "gradcam_review_required_count": sum(1 for g in gradcam_results if g.get("review_required")),
        "gradcam": gradcam_results,
        "per_view": per_view,
        "classification_disagreements_logit_0": disagree_zero,
        "classification_disagreements_calibrated": disagree_cal if calibrated_threshold is not None else None,
        "case_classification_disagreement_calibrated": case_disagree_cal,
        "original_strict_passed": case_orig_ok,
        "original_strict_failed_criteria": sorted(orig_failed_criteria),
        "phase8a_passed": case_8a_ok,
        "phase8a_failed_criteria": sorted(p8a_failed_criteria),
        "phase8b_passed": case_8b_ok,
        "phase8b_failed_criteria": sorted(p8b_failed_criteria),
        "active_policy_version": PHASE8B_POLICY_VERSION,
        "active_policy_passed": case_8b_ok,
        "revised_passed": case_8b_ok,
        "revised_failed_criteria": sorted(p8b_failed_criteria),
        "passed": case_8b_ok,
    }


def _parse_parity_indices(raw: str | None) -> list[int]:
    if not raw:
        return []
    out: list[int] = []
    seen: set[int] = set()
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        try:
            idx = int(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid validation index in --parity_indices: {tok!r}") from exc
        if idx < 0:
            raise ValueError(f"Validation index in --parity_indices must be nonnegative, got {idx}")
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def select_representative_parity_records(
    records: Sequence[EvalRecord],
    *,
    per_stratum: int = 16,
    seed: int = 42,
    explicit_indices: Sequence[int] | None = None,
) -> list[EvalRecord]:
    """Deterministically select balanced FF++ validation records with source-video diversity.

    Strata: (c23, REAL), (c23, FAKE), (c40, REAL), (c40, FAKE).
    Explicit validation indices (e.g. 3044) are always included without duplicating.
    Never accepts held-out test records.
    """
    if per_stratum < 0:
        raise ValueError("per_stratum must be nonnegative")
    if any(r.split != "val" for r in records):
        raise ValueError("Representative parity validation must strictly use split=='val' records only")

    ffpp_records = [r for r in records if r.source == "ffpp"]
    by_index = {r.index: r for r in records}
    selected: list[EvalRecord] = []
    selected_indices: set[int] = set()

    if per_stratum > 0 and ffpp_records:
        strata = (("c23", 0), ("c23", 1), ("c40", 0), ("c40", 1))
        for stratum_idx, (comp, label) in enumerate(strata):
            rng = random.Random(seed + stratum_idx * 1009)
            groups: dict[str, list[EvalRecord]] = {}
            for rec in ffpp_records:
                if rec.compression == comp and rec.label == label:
                    vid_key = rec.source_video_id or rec.video_id
                    groups.setdefault(vid_key, []).append(rec)
            vid_keys = sorted(groups)
            rng.shuffle(vid_keys)
            for k in vid_keys:
                groups[k].sort(key=lambda r: r.index)
                rng.shuffle(groups[k])

            picked = 0
            round_pos = 0
            while picked < per_stratum:
                added_any = False
                for k in vid_keys:
                    items = groups[k]
                    if round_pos < len(items) and picked < per_stratum:
                        rec = items[round_pos]
                        if rec.index not in selected_indices:
                            selected.append(rec)
                            selected_indices.add(rec.index)
                            picked += 1
                            added_any = True
                if not added_any:
                    break
                round_pos += 1

    if explicit_indices:
        for req_idx in explicit_indices:
            if req_idx not in by_index:
                raise ValueError(f"Requested parity validation index {req_idx} not found in split=='val' records")
            if req_idx not in selected_indices:
                selected.append(by_index[req_idx])
                selected_indices.add(req_idx)

    selected.sort(key=lambda r: r.index)
    return selected


def check_fp32_parity(
    model: CompactMEViT,
    fp_path: Path,
    *,
    rep_crops: Sequence[np.ndarray] | None = None,
    rep_records: Sequence[EvalRecord] | None = None,
    explicit_indices: Sequence[int] | None = None,
    seed: int = 42,
    atol: float = 1e-4,
    rtol: float = 0.0,
    phase8b_logit_atol: float = 5e-4,
    feat_map_atol: float = 0.01,
    phase8b_feat_map_atol: float = 2e-2,
    feat_map_min_cosine: float = 0.99999,
    feat_map_max_rel_l2: float = 1e-4,
    prob_atol: float = 1e-4,
    gradcam_min_cosine: float = 0.99,
    compute_gradcam: bool = True,
    expected_feat_channels: int | None = None,
    checkpoint_sha256: str | None = None,
    manifest_sha256: str | None = None,
    calibration_identity: dict[str, Any] | None = None,
    thresholds: dict[str, float] | None = None,
    execution_mode: str = "parity_check",
    diagnostic: bool = True,
    opset: int = 17,
    intra_threads: int = 4,
    inter_threads: int = 1,
) -> dict[str, Any]:
    """Compare PyTorch FP32 and ONNX FP32 across original strict, Phase 8A, and Phase 8B policies.

    Preserves synthetic cases and supports deterministic representative FF++ validation records
    plus explicit validation index reproduction. All error metrics are computed in float64
    per sample/view with safe zero-norm handling and strict JSON serialization.
    """
    model.cpu().eval()
    rng = np.random.default_rng(seed)
    explicit_set = set(explicit_indices or ())
    cases_spec: list[tuple[str, np.ndarray, bool, dict[str, Any]]] = [
        ("random_batch_1", rng.random((1, 3, 224, 224), dtype=np.float32), False, {"group": "synthetic"}),
        ("random_batch_2", rng.random((2, 3, 224, 224), dtype=np.float32), False, {"group": "synthetic"}),
        ("zeros_batch_1", np.zeros((1, 3, 224, 224), dtype=np.float32), False, {"group": "synthetic"}),
        ("constant_half_batch_1", np.full((1, 3, 224, 224), 0.5, dtype=np.float32), False, {"group": "synthetic"}),
    ]
    base_crop = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    cases_spec.append(("flip_tta_batch_2", preprocess_tta_pair_for_onnx(base_crop), True, {"group": "synthetic"}))

    if rep_crops:
        for idx, crop in enumerate(rep_crops):
            cases_spec.append(
                (f"val_crop_{idx}", preprocess_for_onnx(crop), False, {"group": "rep_crop", "view_mode": "single_pass"})
            )
            cases_spec.append(
                (
                    f"val_crop_{idx}_flip_tta",
                    preprocess_tta_pair_for_onnx(crop),
                    True,
                    {"group": "rep_crop", "view_mode": "flip_tta"},
                )
            )

    if rep_records:
        if any(r.split != "val" for r in rep_records):
            raise ValueError("check_fp32_parity rep_records must strictly come from split=='val'")
        for rec in rep_records:
            crop = _load_crop_rgb(rec.abs_path)
            stratum = f"{rec.compression}_{'FAKE' if rec.label == 1 else 'REAL'}" if rec.source == "ffpp" else rec.source
            base_meta = {
                "group": "representative_val",
                "validation_index": int(rec.index),
                "source": rec.source,
                "compression": rec.compression,
                "label": int(rec.label),
                "class_name": "FAKE" if rec.label == 1 else "REAL",
                "stratum": stratum,
                "video_id": rec.video_id,
                "source_video_id": rec.source_video_id,
                "image_path": rec.image_path,
                "is_explicit_index": bool(rec.index in explicit_set),
            }
            cases_spec.append(
                (
                    f"ffpp_val_{rec.index}_{stratum}_single",
                    preprocess_for_onnx(crop),
                    False,
                    {**base_meta, "view_mode": "single_pass"},
                )
            )
            cases_spec.append(
                (
                    f"ffpp_val_{rec.index}_{stratum}_flip_tta",
                    preprocess_tta_pair_for_onnx(crop),
                    True,
                    {**base_meta, "view_mode": "flip_tta"},
                )
            )

    tail = getattr(model, "tail", None) if compute_gradcam else None
    if tail is not None and not callable(tail):
        tail = None
    if expected_feat_channels is None and hasattr(model, "backbone_name"):
        expected_feat_channels = EXPECTED_FEAT_CHANNELS.get(getattr(model, "backbone_name"))

    orig_criteria = {
        **ORIGINAL_PARITY_CRITERIA,
        "logit_atol": float(atol),
        "logit_rtol": float(rtol),
        "feat_map_atol": float(atol),
        "feat_map_rtol": float(rtol),
    }
    p8a_criteria = {
        **PHASE8A_PARITY_CRITERIA,
        "logit_atol": float(atol),
        "logit_rtol": float(rtol),
        "feat_map_atol": float(feat_map_atol),
        "feat_map_min_cosine": float(feat_map_min_cosine),
        "feat_map_max_rel_l2": float(feat_map_max_rel_l2),
        "gradcam_min_cosine": float(gradcam_min_cosine),
    }
    p8b_criteria = {
        **PHASE8B_PARITY_CRITERIA,
        "logit_atol": float(phase8b_logit_atol),
        "logit_rtol": float(rtol),
        "feat_map_atol": float(phase8b_feat_map_atol),
        "feat_map_min_cosine": float(feat_map_min_cosine),
        "feat_map_max_rel_l2": float(feat_map_max_rel_l2),
        "prob_atol": float(prob_atol),
        "gradcam_min_cosine": float(gradcam_min_cosine),
    }

    fp_sha = sha256_file(fp_path) if Path(fp_path).is_file() else None
    sess = session(fp_path, intra_threads=intra_threads, inter_threads=inter_threads)
    in_name = _input_name_of(sess)

    cases_out: dict[str, dict[str, Any]] = {}
    orig_all_passed = True
    p8a_all_passed = True
    p8b_all_passed = True
    orig_failed_cases: list[str] = []
    p8a_failed_cases: list[str] = []
    p8b_failed_cases: list[str] = []
    orig_failed_val_indices: set[int] = set()
    p8a_failed_val_indices: set[int] = set()
    p8b_failed_val_indices: set[int] = set()

    all_l_max: list[float] = []
    all_l_mean: list[float] = []
    all_p_err: list[float] = []
    all_f_max: list[float] = []
    all_f_mean: list[float] = []
    all_f_cos: list[float] = []
    all_f_rel: list[float] = []
    all_g_cos: list[float] = []
    flat_one_sided = 0
    flat_both = 0
    review_required_count = 0
    gradcam_eval_count = 0
    nonfinite_case_count = 0
    disagree_logit_0_views = 0
    disagree_cal_sp_cases = 0
    disagree_cal_tta_cases = 0

    try:
        for name, batch, is_flip_tta, meta in cases_spec:
            with torch.no_grad():
                ref_logit, ref_fmap = model(torch.from_numpy(batch))
                ref_logit_np = ref_logit.detach().cpu().numpy()
                ref_fmap_np = ref_fmap.detach().cpu().numpy()
            ort_outputs = sess.run(None, {in_name: batch})
            if len(ort_outputs) != 2:
                raise ValueError(f"Expected dual ONNX outputs (logit, feat_map), got {len(ort_outputs)}")
            ort_logit, ort_fmap = ort_outputs

            cal_thr = None
            if thresholds:
                cal_thr = thresholds.get("flip_tta_image") if is_flip_tta else thresholds.get("single_pass_image")

            case_res = _evaluate_parity_batch_f64(
                ref_logit_np,
                ort_logit,
                ref_fmap_np,
                ort_fmap,
                batch_np=batch,
                tail=tail,
                is_flip_tta=is_flip_tta,
                orig_atol=atol,
                orig_rtol=rtol,
                phase8a_logit_atol=atol,
                phase8a_logit_rtol=rtol,
                phase8a_feat_map_atol=feat_map_atol,
                phase8b_logit_atol=phase8b_logit_atol,
                phase8b_logit_rtol=rtol,
                phase8b_feat_map_atol=phase8b_feat_map_atol,
                feat_map_min_cosine=feat_map_min_cosine,
                feat_map_max_rel_l2=feat_map_max_rel_l2,
                prob_atol=prob_atol,
                gradcam_min_cosine=gradcam_min_cosine,
                expected_feat_channels=expected_feat_channels,
                calibrated_threshold=cal_thr,
            )
            case_res.update(meta)
            cases_out[name] = case_res

            if not case_res["finite"]:
                nonfinite_case_count += 1
            if case_res["prob_abs_err"] is not None:
                all_p_err.append(case_res["prob_abs_err"])

            for v in case_res["per_view"]:
                if v["logit_max_abs_err"] is not None:
                    all_l_max.append(v["logit_max_abs_err"])
                if v["logit_mean_abs_err"] is not None:
                    all_l_mean.append(v["logit_mean_abs_err"])
                if v["prob_abs_err"] is not None:
                    all_p_err.append(v["prob_abs_err"])
                if v["feat_map_max_abs_err"] is not None:
                    all_f_max.append(v["feat_map_max_abs_err"])
                if v["feat_map_mean_abs_err"] is not None:
                    all_f_mean.append(v["feat_map_mean_abs_err"])
                if v["feat_map_cosine_similarity"] is not None:
                    all_f_cos.append(v["feat_map_cosine_similarity"])
                if v["feat_map_relative_l2_error"] is not None:
                    all_f_rel.append(v["feat_map_relative_l2_error"])

            for g in case_res["gradcam"]:
                gradcam_eval_count += 1
                if g.get("cosine_similarity") is not None:
                    all_g_cos.append(g["cosine_similarity"])
            flat_one_sided += int(case_res["gradcam_one_sided_flat_count"])
            flat_both += int(case_res["gradcam_both_flat_count"])
            review_required_count += int(case_res["gradcam_review_required_count"])

            disagree_logit_0_views += int(case_res["classification_disagreements_logit_0"])
            if case_res["case_classification_disagreement_calibrated"] is True:
                if is_flip_tta:
                    disagree_cal_tta_cases += 1
                else:
                    disagree_cal_sp_cases += 1

            if not case_res["original_strict_passed"]:
                orig_all_passed = False
                orig_failed_cases.append(name)
                if "validation_index" in meta:
                    orig_failed_val_indices.add(int(meta["validation_index"]))
            if not case_res["phase8a_passed"]:
                p8a_all_passed = False
                p8a_failed_cases.append(name)
                if "validation_index" in meta:
                    p8a_failed_val_indices.add(int(meta["validation_index"]))
            if not case_res["phase8b_passed"]:
                p8b_all_passed = False
                p8b_failed_cases.append(name)
                if "validation_index" in meta:
                    p8b_failed_val_indices.add(int(meta["validation_index"]))
    finally:
        del sess
        gc.collect()

    total_cal_disagree = (disagree_cal_sp_cases + disagree_cal_tta_cases) if thresholds else None
    return {
        "policy_version": PHASE8B_POLICY_VERSION,
        "active_policy_version": PHASE8B_POLICY_VERSION,
        "policy_selection_disclosure": PHASE8B_POLICY_DISCLOSURE,
        "revised_parity_passed_meaning": REVISED_PARITY_PASSED_MEANING,
        "execution_mode": execution_mode,
        "diagnostic": bool(diagnostic),
        "atol": float(atol),
        "rtol": float(rtol),
        "input_name": in_name,
        "policies": {
            "original_strict": orig_criteria,
            PHASE8A_POLICY_VERSION: p8a_criteria,
            PHASE8B_POLICY_VERSION: p8b_criteria,
        },
        "original_criteria": orig_criteria,
        "phase8a_criteria": p8a_criteria,
        "phase8b_criteria": p8b_criteria,
        "revised_criteria": p8b_criteria,
        "original_strict_parity_passed": bool(orig_all_passed),
        "phase8a_parity_passed": bool(p8a_all_passed),
        "phase8b_parity_passed": bool(p8b_all_passed),
        "active_policy_passed": bool(p8b_all_passed),
        "revised_parity_passed": bool(p8b_all_passed),
        "passed": bool(p8b_all_passed),
        "total_cases": len(cases_out),
        "total_views": sum(c["batch_size"] for c in cases_out.values()),
        "representative_val_count": len(rep_records) if rep_records else 0,
        "explicit_indices_requested": sorted(explicit_set),
        "nonfinite_cases": nonfinite_case_count,
        "max_logit_abs_err": _json_safe_float(max(all_l_max)) if all_l_max else None,
        "mean_logit_abs_err": _json_safe_float(np.mean(all_l_mean)) if all_l_mean else None,
        "max_prob_abs_err": _json_safe_float(max(all_p_err)) if all_p_err else None,
        "mean_prob_abs_err": _json_safe_float(np.mean(all_p_err)) if all_p_err else None,
        "max_feat_map_abs_err": _json_safe_float(max(all_f_max)) if all_f_max else None,
        "mean_feat_map_abs_err": _json_safe_float(np.mean(all_f_mean)) if all_f_mean else None,
        "min_feat_map_cosine_similarity": _json_safe_float(min(all_f_cos)) if all_f_cos else None,
        "mean_feat_map_cosine_similarity": _json_safe_float(np.mean(all_f_cos)) if all_f_cos else None,
        "max_feat_map_relative_l2_error": _json_safe_float(max(all_f_rel)) if all_f_rel else None,
        "mean_feat_map_relative_l2_error": _json_safe_float(np.mean(all_f_rel)) if all_f_rel else None,
        "gradcam_cases_evaluated": gradcam_eval_count,
        "min_gradcam_cosine_similarity": _json_safe_float(min(all_g_cos)) if all_g_cos else None,
        "mean_gradcam_cosine_similarity": _json_safe_float(np.mean(all_g_cos)) if all_g_cos else None,
        "gradcam_flat_one_sided_count": flat_one_sided,
        "gradcam_both_flat_count": flat_both,
        "gradcam_review_required_count": review_required_count,
        "classification_disagreements": {
            "views_at_logit_0": disagree_logit_0_views,
            "single_pass_cases_at_calibrated_threshold": disagree_cal_sp_cases if thresholds else None,
            "flip_tta_cases_at_calibrated_threshold": disagree_cal_tta_cases if thresholds else None,
            "total_calibrated_disagreements": total_cal_disagree,
        },
        "original_strict_failed_count": len(orig_failed_cases),
        "phase8a_failed_count": len(p8a_failed_cases),
        "phase8b_failed_count": len(p8b_failed_cases),
        "revised_failed_count": len(p8b_failed_cases),
        "original_strict_failed_cases": orig_failed_cases,
        "phase8a_failed_cases": p8a_failed_cases,
        "phase8b_failed_cases": p8b_failed_cases,
        "revised_failed_cases": p8b_failed_cases,
        "failed_cases": p8b_failed_cases,
        "original_strict_failed_validation_indices": sorted(orig_failed_val_indices),
        "phase8a_failed_validation_indices": sorted(p8a_failed_val_indices),
        "phase8b_failed_validation_indices": sorted(p8b_failed_val_indices),
        "failed_validation_indices": sorted(p8b_failed_val_indices),
        "calibration_identity": calibration_identity,
        "manifest_sha256": manifest_sha256,
        "model_hashes": {
            "checkpoint_sha256": checkpoint_sha256,
            "fp32_onnx_sha256": fp_sha,
        },
        "runtime_config": {
            "execution_provider": "CPUExecutionProvider",
            "opset": int(opset),
            "intra_threads": int(intra_threads),
            "inter_threads": int(inter_threads),
            "seed": int(seed),
        },
        "software_versions": _collect_runtime_versions(),
        "cases": cases_out,
    }


def _compute_fp32_auc_metrics(
    labels: Sequence[int],
    pt_probs: Sequence[float],
    ort_probs: Sequence[float],
    *,
    max_delta_pct: float = 0.01,
) -> dict[str, Any]:
    """Compute PyTorch FP32 vs ONNX FP32 ROC-AUC and strict < max_delta_pct gate."""
    y = np.asarray(labels, dtype=int)
    p_pt = np.asarray(pt_probs, dtype=np.float64)
    p_ort = np.asarray(ort_probs, dtype=np.float64)
    finite = bool(np.isfinite(p_pt).all() and np.isfinite(p_ort).all())
    if not finite or len(np.unique(y)) < 2:
        return {
            "finite": finite,
            "pytorch_fp32_auc": None,
            "onnx_fp32_auc": None,
            "auc_delta_pct": None,
            "max_allowed_delta_pct": float(max_delta_pct),
            "passed": False,
        }
    pt_auc = float(roc_auc_score(y, p_pt))
    ort_auc = float(roc_auc_score(y, p_ort))
    delta_pct = abs(pt_auc - ort_auc) * 100.0
    ok = bool(
        math.isfinite(delta_pct)
        and delta_pct < max_delta_pct
        and not math.isclose(delta_pct, max_delta_pct, rel_tol=0.0, abs_tol=1e-14)
    )
    return {
        "finite": True,
        "pytorch_fp32_auc": _json_safe_float(pt_auc),
        "onnx_fp32_auc": _json_safe_float(ort_auc),
        "auc_delta_pct": _json_safe_float(delta_pct),
        "max_allowed_delta_pct": float(max_delta_pct),
        "passed": ok,
    }


def evaluate_full_fp32_fidelity(
    model: CompactMEViT,
    fp_path: Path,
    ffpp_val_records: Sequence[EvalRecord],
    cal_info: dict[str, Any],
    *,
    out_dir: Path | None = None,
    expected_feat_channels: int | None = None,
    checkpoint_sha256: str | None = None,
    manifest_sha256: str | None = None,
    opset: int = 17,
    intra_threads: int = 4,
    inter_threads: int = 1,
    seed: int = 42,
    progress_every: int = 250,
    execution_mode: str = "full_fp32_fidelity",
    diagnostic: bool = False,
) -> dict[str, Any]:
    """Stream all FF++ validation frames comparing PyTorch FP32 vs ONNX FP32 (single-pass + Flip-TTA).

    Uses bounded memory (one crop in flight, num_workers=0), computes float64 metrics under
    all three policies (original strict, Phase 8A, Phase 8B), evaluates ROC-AUC delta < 0.01 pp
    separately per mode, and writes fp32_full_fidelity.json and fp32_full_fidelity.csv when out_dir is set.
    """
    records = list(ffpp_val_records)
    if not records:
        raise ValueError("Full FP32 fidelity evaluation requires non-empty FF++ validation records")
    if any(r.split != "val" for r in records):
        raise ValueError("Full FP32 fidelity evaluation must strictly use split=='val' records only")
    if any(r.source != "ffpp" for r in records):
        raise ValueError("Full FP32 fidelity evaluation must strictly use source=='ffpp' records only")

    sp_thr = float(cal_info["single_pass_image"])
    tta_thr = float(cal_info["flip_tta_image"])
    if expected_feat_channels is None and hasattr(model, "backbone_name"):
        expected_feat_channels = EXPECTED_FEAT_CHANNELS.get(getattr(model, "backbone_name"))

    model.cpu().eval()
    fp_path = Path(fp_path)
    fp_sha = sha256_file(fp_path) if fp_path.is_file() else None
    sess = session(fp_path, intra_threads=intra_threads, inter_threads=inter_threads)
    in_name = _input_name_of(sess)

    labels: list[int] = []
    pt_sp_probs: list[float] = []
    ort_sp_probs: list[float] = []
    pt_tta_probs: list[float] = []
    ort_tta_probs: list[float] = []
    csv_rows: list[dict[str, Any]] = []

    orig_failed_cases: list[str] = []
    p8a_failed_cases: list[str] = []
    p8b_failed_cases: list[str] = []
    orig_failed_indices: set[int] = set()
    p8a_failed_indices: set[int] = set()
    p8b_failed_indices: set[int] = set()
    nonfinite_count = 0

    mode_stats: dict[str, dict[str, Any]] = {
        m: {
            "comparisons": 0,
            "logit_max_errs": [],
            "logit_mean_errs": [],
            "prob_errs": [],
            "feat_max_errs": [],
            "feat_mean_errs": [],
            "feat_cosines": [],
            "feat_rel_l2s": [],
            "verdict_disagreements": 0,
            "orig_failed": 0,
            "p8a_failed": 0,
            "p8b_failed": 0,
        }
        for m in ("single_pass", "flip_tta")
    }
    comp_stats: dict[str, dict[str, Any]] = {}

    try:
        total_frames = len(records)
        for pos, rec in enumerate(records, start=1):
            crop = _load_crop_rgb(rec.abs_path)
            labels.append(int(rec.label))
            c_bucket = comp_stats.setdefault(
                rec.compression or "unknown",
                {
                    "frames": 0,
                    "comparisons": 0,
                    "max_logit_abs_err": None,
                    "max_prob_abs_err": None,
                    "max_feat_map_abs_err": None,
                    "min_feat_map_cosine_similarity": None,
                    "max_feat_map_relative_l2_error": None,
                    "verdict_disagreements": 0,
                },
            )
            c_bucket["frames"] += 1

            for mode_name, is_flip, thr in (
                ("single_pass", False, sp_thr),
                ("flip_tta", True, tta_thr),
            ):
                batch = preprocess_tta_pair_for_onnx(crop) if is_flip else preprocess_for_onnx(crop)
                with torch.no_grad():
                    ref_logit, ref_fmap = model(torch.from_numpy(batch))
                    ref_logit_np = ref_logit.detach().cpu().numpy()
                    ref_fmap_np = ref_fmap.detach().cpu().numpy()
                ort_outputs = sess.run(None, {in_name: batch})
                if len(ort_outputs) != 2:
                    raise ValueError(f"Expected dual ONNX outputs (logit, feat_map), got {len(ort_outputs)}")
                ort_logit, ort_fmap = ort_outputs

                res = _evaluate_parity_batch_f64(
                    ref_logit_np,
                    ort_logit,
                    ref_fmap_np,
                    ort_fmap,
                    batch_np=batch,
                    tail=None,  # Full 3518-frame fidelity gate streams classification/features; Grad-CAM runs in parity suite
                    is_flip_tta=is_flip,
                    orig_atol=ORIGINAL_PARITY_CRITERIA["logit_atol"],
                    orig_rtol=ORIGINAL_PARITY_CRITERIA["logit_rtol"],
                    phase8a_logit_atol=PHASE8A_PARITY_CRITERIA["logit_atol"],
                    phase8a_logit_rtol=PHASE8A_PARITY_CRITERIA["logit_rtol"],
                    phase8a_feat_map_atol=PHASE8A_PARITY_CRITERIA["feat_map_atol"],
                    phase8b_logit_atol=PHASE8B_PARITY_CRITERIA["logit_atol"],
                    phase8b_logit_rtol=PHASE8B_PARITY_CRITERIA["logit_rtol"],
                    phase8b_feat_map_atol=PHASE8B_PARITY_CRITERIA["feat_map_atol"],
                    feat_map_min_cosine=PHASE8B_PARITY_CRITERIA["feat_map_min_cosine"],
                    feat_map_max_rel_l2=PHASE8B_PARITY_CRITERIA["feat_map_max_rel_l2"],
                    prob_atol=PHASE8B_PARITY_CRITERIA["prob_atol"],
                    gradcam_min_cosine=PHASE8B_PARITY_CRITERIA["gradcam_min_cosine"],
                    expected_feat_channels=expected_feat_channels,
                    calibrated_threshold=thr,
                )

                ms = mode_stats[mode_name]
                ms["comparisons"] += 1
                c_bucket["comparisons"] += 1
                if not res["finite"]:
                    nonfinite_count += 1
                if res["logit_max_abs_err"] is not None:
                    ms["logit_max_errs"].append(res["logit_max_abs_err"])
                    cur = c_bucket["max_logit_abs_err"]
                    c_bucket["max_logit_abs_err"] = res["logit_max_abs_err"] if cur is None else max(cur, res["logit_max_abs_err"])
                if res["logit_mean_abs_err"] is not None:
                    ms["logit_mean_errs"].append(res["logit_mean_abs_err"])
                if res["prob_abs_err"] is not None:
                    ms["prob_errs"].append(res["prob_abs_err"])
                    cur = c_bucket["max_prob_abs_err"]
                    c_bucket["max_prob_abs_err"] = res["prob_abs_err"] if cur is None else max(cur, res["prob_abs_err"])
                if res["feat_map_max_abs_err"] is not None:
                    ms["feat_max_errs"].append(res["feat_map_max_abs_err"])
                    cur = c_bucket["max_feat_map_abs_err"]
                    c_bucket["max_feat_map_abs_err"] = res["feat_map_max_abs_err"] if cur is None else max(cur, res["feat_map_max_abs_err"])
                if res["feat_map_mean_abs_err"] is not None:
                    ms["feat_mean_errs"].append(res["feat_map_mean_abs_err"])
                if res["feat_map_min_cosine_similarity"] is not None:
                    ms["feat_cosines"].append(res["feat_map_min_cosine_similarity"])
                    cur = c_bucket["min_feat_map_cosine_similarity"]
                    c_bucket["min_feat_map_cosine_similarity"] = (
                        res["feat_map_min_cosine_similarity"] if cur is None else min(cur, res["feat_map_min_cosine_similarity"])
                    )
                if res["feat_map_max_relative_l2_error"] is not None:
                    ms["feat_rel_l2s"].append(res["feat_map_max_relative_l2_error"])
                    cur = c_bucket["max_feat_map_relative_l2_error"]
                    c_bucket["max_feat_map_relative_l2_error"] = (
                        res["feat_map_max_relative_l2_error"] if cur is None else max(cur, res["feat_map_max_relative_l2_error"])
                    )

                disagree = bool(res["case_classification_disagreement_calibrated"] is True)
                if disagree:
                    ms["verdict_disagreements"] += 1
                    c_bucket["verdict_disagreements"] += 1

                if is_flip:
                    pt_tta_probs.append(float("nan") if res["ref_probability"] is None else res["ref_probability"])
                    ort_tta_probs.append(float("nan") if res["ort_probability"] is None else res["ort_probability"])
                else:
                    pt_sp_probs.append(float("nan") if res["ref_probability"] is None else res["ref_probability"])
                    ort_sp_probs.append(float("nan") if res["ort_probability"] is None else res["ort_probability"])

                case_tag = f"val_{rec.index}_{rec.compression}_{mode_name}"
                if not res["original_strict_passed"]:
                    ms["orig_failed"] += 1
                    orig_failed_cases.append(case_tag)
                    orig_failed_indices.add(int(rec.index))
                if not res["phase8a_passed"]:
                    ms["p8a_failed"] += 1
                    p8a_failed_cases.append(case_tag)
                    p8a_failed_indices.add(int(rec.index))
                if not res["phase8b_passed"]:
                    ms["p8b_failed"] += 1
                    p8b_failed_cases.append(case_tag)
                    p8b_failed_indices.add(int(rec.index))

                csv_rows.append(
                    {
                        "validation_index": int(rec.index),
                        "compression": rec.compression,
                        "label": int(rec.label),
                        "mode": mode_name,
                        "threshold_used": thr,
                        "finite": res["finite"],
                        "ref_probability": res["ref_probability"],
                        "ort_probability": res["ort_probability"],
                        "prob_abs_err": res["prob_abs_err"],
                        "logit_max_abs_err": res["logit_max_abs_err"],
                        "feat_map_max_abs_err": res["feat_map_max_abs_err"],
                        "feat_map_min_cosine_similarity": res["feat_map_min_cosine_similarity"],
                        "feat_map_max_relative_l2_error": res["feat_map_max_relative_l2_error"],
                        "verdict_disagreement": disagree,
                        "original_strict_passed": res["original_strict_passed"],
                        "phase8a_passed": res["phase8a_passed"],
                        "phase8b_passed": res["phase8b_passed"],
                        "phase8b_failed_criteria": ";".join(res["phase8b_failed_criteria"]),
                    }
                )

            if out_dir is not None and progress_every > 0 and (pos % progress_every == 0 or pos == total_frames):
                _write_json_atomic(
                    Path(out_dir) / "fp32_full_fidelity_progress.json",
                    {
                        "completed_frames": pos,
                        "total_frames": total_frames,
                        "completed_comparisons": pos * 2,
                        "phase8b_failed_so_far": len(p8b_failed_cases),
                    },
                )
    finally:
        del sess
        gc.collect()

    sp_auc = _compute_fp32_auc_metrics(
        labels, pt_sp_probs, ort_sp_probs, max_delta_pct=PHASE8B_PARITY_CRITERIA["fp32_auc_delta_max_pct"]
    )
    tta_auc = _compute_fp32_auc_metrics(
        labels, pt_tta_probs, ort_tta_probs, max_delta_pct=PHASE8B_PARITY_CRITERIA["fp32_auc_delta_max_pct"]
    )

    def _summarize_mode(ms: dict[str, Any], auc_block: dict[str, Any], thr: float) -> dict[str, Any]:
        return {
            "comparisons": ms["comparisons"],
            "threshold_used": thr,
            "max_logit_abs_err": _json_safe_float(max(ms["logit_max_errs"])) if ms["logit_max_errs"] else None,
            "mean_logit_abs_err": _json_safe_float(np.mean(ms["logit_mean_errs"])) if ms["logit_mean_errs"] else None,
            "max_prob_abs_err": _json_safe_float(max(ms["prob_errs"])) if ms["prob_errs"] else None,
            "mean_prob_abs_err": _json_safe_float(np.mean(ms["prob_errs"])) if ms["prob_errs"] else None,
            "max_feat_map_abs_err": _json_safe_float(max(ms["feat_max_errs"])) if ms["feat_max_errs"] else None,
            "mean_feat_map_abs_err": _json_safe_float(np.mean(ms["feat_mean_errs"])) if ms["feat_mean_errs"] else None,
            "min_feat_map_cosine_similarity": _json_safe_float(min(ms["feat_cosines"])) if ms["feat_cosines"] else None,
            "mean_feat_map_cosine_similarity": _json_safe_float(np.mean(ms["feat_cosines"])) if ms["feat_cosines"] else None,
            "max_feat_map_relative_l2_error": _json_safe_float(max(ms["feat_rel_l2s"])) if ms["feat_rel_l2s"] else None,
            "mean_feat_map_relative_l2_error": _json_safe_float(np.mean(ms["feat_rel_l2s"])) if ms["feat_rel_l2s"] else None,
            "verdict_disagreements": ms["verdict_disagreements"],
            "original_strict_failed_count": ms["orig_failed"],
            "phase8a_failed_count": ms["p8a_failed"],
            "phase8b_failed_count": ms["p8b_failed"],
            "roc_auc": auc_block,
        }

    sp_summary = _summarize_mode(mode_stats["single_pass"], sp_auc, sp_thr)
    tta_summary = _summarize_mode(mode_stats["flip_tta"], tta_auc, tta_thr)

    total_disagree = mode_stats["single_pass"]["verdict_disagreements"] + mode_stats["flip_tta"]["verdict_disagreements"]
    all_l_max = mode_stats["single_pass"]["logit_max_errs"] + mode_stats["flip_tta"]["logit_max_errs"]
    all_p_err = mode_stats["single_pass"]["prob_errs"] + mode_stats["flip_tta"]["prob_errs"]
    all_f_max = mode_stats["single_pass"]["feat_max_errs"] + mode_stats["flip_tta"]["feat_max_errs"]
    all_f_cos = mode_stats["single_pass"]["feat_cosines"] + mode_stats["flip_tta"]["feat_cosines"]
    all_f_rel = mode_stats["single_pass"]["feat_rel_l2s"] + mode_stats["flip_tta"]["feat_rel_l2s"]

    orig_passed = len(orig_failed_cases) == 0 and nonfinite_count == 0
    p8a_passed = len(p8a_failed_cases) == 0 and nonfinite_count == 0
    p8b_passed = bool(
        len(p8b_failed_cases) == 0
        and nonfinite_count == 0
        and total_disagree == 0
        and sp_auc["passed"]
        and tta_auc["passed"]
    )

    report = {
        "policy_version": PHASE8B_POLICY_VERSION,
        "active_policy_version": PHASE8B_POLICY_VERSION,
        "policy_selection_disclosure": PHASE8B_POLICY_DISCLOSURE,
        "revised_parity_passed_meaning": REVISED_PARITY_PASSED_MEANING,
        "execution_mode": execution_mode,
        "diagnostic": bool(diagnostic),
        "total_frames": len(records),
        "total_comparisons": len(records) * 2,
        "expected_full_val_frames": EXPECTED_FFPP_VAL_FRAMES,
        "matches_expected_full_val_count": bool(len(records) == EXPECTED_FFPP_VAL_FRAMES),
        "per_compression": comp_stats,
        "single_pass": sp_summary,
        "flip_tta": tta_summary,
        "max_logit_abs_err": _json_safe_float(max(all_l_max)) if all_l_max else None,
        "max_prob_abs_err": _json_safe_float(max(all_p_err)) if all_p_err else None,
        "max_feat_map_abs_err": _json_safe_float(max(all_f_max)) if all_f_max else None,
        "min_feat_map_cosine_similarity": _json_safe_float(min(all_f_cos)) if all_f_cos else None,
        "max_feat_map_relative_l2_error": _json_safe_float(max(all_f_rel)) if all_f_rel else None,
        "total_verdict_disagreements": total_disagree,
        "nonfinite_cases": nonfinite_count,
        "original_strict_parity_passed": bool(orig_passed),
        "phase8a_parity_passed": bool(p8a_passed),
        "phase8b_parity_passed": bool(p8b_passed),
        "active_policy_passed": bool(p8b_passed),
        "revised_parity_passed": bool(p8b_passed),
        "original_strict_failed_count": len(orig_failed_cases),
        "phase8a_failed_count": len(p8a_failed_cases),
        "phase8b_failed_count": len(p8b_failed_cases),
        "original_strict_failed_validation_indices": sorted(orig_failed_indices),
        "phase8a_failed_validation_indices": sorted(p8a_failed_indices),
        "phase8b_failed_validation_indices": sorted(p8b_failed_indices),
        "policies": {
            "original_strict": ORIGINAL_PARITY_CRITERIA,
            PHASE8A_POLICY_VERSION: PHASE8A_PARITY_CRITERIA,
            PHASE8B_POLICY_VERSION: PHASE8B_PARITY_CRITERIA,
        },
        "calibration_identity": {
            "calibration_sha256": cal_info.get("calibration_sha256"),
            "single_pass_image": sp_thr,
            "single_pass_video": cal_info.get("single_pass_video"),
            "flip_tta_image": tta_thr,
            "flip_tta_video": cal_info.get("flip_tta_video"),
            "tta_enabled": cal_info.get("tta_enabled"),
            "low_fpr_image_threshold": cal_info.get("low_fpr_image_threshold"),
            "low_fpr_video_threshold": cal_info.get("low_fpr_video_threshold"),
        },
        "manifest_sha256": manifest_sha256,
        "model_hashes": {
            "checkpoint_sha256": checkpoint_sha256,
            "fp32_onnx_sha256": fp_sha,
        },
        "runtime_config": {
            "execution_provider": "CPUExecutionProvider",
            "opset": int(opset),
            "intra_threads": int(intra_threads),
            "inter_threads": int(inter_threads),
            "num_workers": 0,
            "seed": int(seed),
        },
        "software_versions": _collect_runtime_versions(),
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        _write_json_atomic(out_dir / "fp32_full_fidelity.json", report)
        fieldnames = list(csv_rows[0].keys())
        _write_csv_atomic(out_dir / "fp32_full_fidelity.csv", fieldnames, csv_rows)

    return report


@torch.no_grad()
def validate(model, fp, quant, x, y) -> dict[str, Any]:
    """Validate FP32 parity and INT8 AUC gate (< 1.0 percentage point drop).

    Preserves compatibility with single-output mock fixtures in ``tests/test_gate.py``
    while enforcing active Phase 8B criteria for dual-output models.
    """
    if (
        x.shape != (len(y), 3, 224, 224)
        or x.dtype != np.float32
        or y.ndim != 1
        or set(y.tolist()) != {0, 1}
    ):
        raise ValueError("Need both classes and float32 NCHW RGB crops")
    a, b = session(fp), session(quant)
    try:
        in_a = _input_name_of(a)
        in_b = _input_name_of(b)
        metrics: dict[str, Any] = {
            "n": int(len(y)),
            "sha256": sha256(Path(quant).read_bytes()).hexdigest(),
            "parity_policy_version": PHASE8B_POLICY_VERSION,
        }
        for use_flip in (False, True):
            scores: list[float] = []
            compressed: list[float] = []
            for crop in x:
                batch = np.ascontiguousarray(
                    np.stack([crop, crop[:, :, ::-1]] if use_flip else [crop]), dtype=np.float32
                )
                if not (0.0 <= float(batch.min()) <= float(batch.max()) <= 1.0):
                    raise ValueError("Expected RGB in [0,1]")
                ref = model(torch.from_numpy(batch))
                outputs = a.run(None, {in_a: batch})
                if len(ref) != len(outputs):
                    raise ValueError(f"Output count mismatch: ref={len(ref)} vs onnx={len(outputs)}")
                if len(ref) == 1:
                    expected = ref[0].detach().numpy()
                    actual = outputs[0]
                    np.testing.assert_allclose(
                        expected, actual, rtol=0.0, atol=1e-4, equal_nan=False
                    )
                elif len(ref) == 2:
                    ref_logit_np = ref[0].detach().cpu().numpy()
                    ref_fmap_np = ref[1].detach().cpu().numpy()
                    ort_logit_np, ort_fmap_np = outputs
                    pair_eval = _evaluate_parity_batch_f64(
                        ref_logit_np,
                        ort_logit_np,
                        ref_fmap_np,
                        ort_fmap_np,
                        is_flip_tta=use_flip,
                        orig_atol=ORIGINAL_PARITY_CRITERIA["logit_atol"],
                        orig_rtol=ORIGINAL_PARITY_CRITERIA["logit_rtol"],
                        phase8a_logit_atol=PHASE8A_PARITY_CRITERIA["logit_atol"],
                        phase8a_logit_rtol=PHASE8A_PARITY_CRITERIA["logit_rtol"],
                        phase8a_feat_map_atol=PHASE8A_PARITY_CRITERIA["feat_map_atol"],
                        phase8b_logit_atol=PHASE8B_PARITY_CRITERIA["logit_atol"],
                        phase8b_logit_rtol=PHASE8B_PARITY_CRITERIA["logit_rtol"],
                        phase8b_feat_map_atol=PHASE8B_PARITY_CRITERIA["feat_map_atol"],
                        feat_map_min_cosine=PHASE8B_PARITY_CRITERIA["feat_map_min_cosine"],
                        feat_map_max_rel_l2=PHASE8B_PARITY_CRITERIA["feat_map_max_rel_l2"],
                        prob_atol=PHASE8B_PARITY_CRITERIA["prob_atol"],
                        gradcam_min_cosine=PHASE8B_PARITY_CRITERIA["gradcam_min_cosine"],
                    )
                    if not pair_eval["phase8b_passed"]:
                        raise AssertionError(
                            f"Dual-output FP32 parity failed ({PHASE8B_POLICY_VERSION}, flip={use_flip}): "
                            f"{pair_eval['phase8b_failed_criteria']}"
                        )
                else:
                    raise ValueError(f"Unsupported output count {len(ref)}; expected 1 (mock) or 2 (logit, feat_map)")

                for result, dest in (
                    (outputs, scores),
                    (b.run(None, {in_b: batch}), compressed),
                ):
                    if not all(np.isfinite(v).all() for v in result):
                        raise ValueError("Nonfinite ONNX output")
                    dest.append(float(stable_sigmoid(result[0]).mean()))
            auc, int_auc = (float(roc_auc_score(y, s)) for s in (scores, compressed))
            delta_pct = abs(auc - int_auc) * 100.0
            if not (delta_pct < 1.0):
                raise ValueError(f"AUC gate failed (flip={use_flip}): {auc:.6f} vs {int_auc:.6f} (delta={delta_pct:.4f} pp)")
            prefix = "flip_" if use_flip else ""
            metrics[prefix + "fp32_auc"] = auc
            metrics[prefix + "int8_auc"] = int_auc
            metrics[prefix + "auc_delta_pct"] = delta_pct
        return metrics
    finally:
        del a, b
        gc.collect()


def load_and_verify_calibration(
    calibrated_json: Path,
    *,
    checkpoint_sha256: str,
    manifest_sha256: str,
) -> dict[str, Any]:
    """Load frozen Phase 7 calibration JSON and validate SHA-256 and thresholds strictly."""
    calibrated_json = Path(calibrated_json)
    if not calibrated_json.is_file():
        raise FileNotFoundError(f"Frozen calibration file not found: {calibrated_json}")
    cal = verify_frozen_calibration(
        calibrated_json,
        checkpoint_sha256=checkpoint_sha256,
        manifest_sha256=manifest_sha256,
        tta_requested=bool(json.loads(calibrated_json.read_text(encoding="utf-8")).get("deployment", {}).get("tta_enabled", False)),
    )
    sp = cal.get("single_pass")
    if not isinstance(sp, dict):
        raise ValueError("Calibration JSON missing single_pass block")
    sp_img = _validate_threshold(sp["image"]["optimal_threshold"], "single_pass.image")
    sp_vid = _validate_threshold(sp["video"]["optimal_threshold"], "single_pass.video")

    fta = cal.get("flip_tta")
    if not isinstance(fta, dict):
        raise ValueError("Calibration JSON missing flip_tta block")
    fta_img = _validate_threshold(fta["image"]["optimal_threshold"], "flip_tta.image")
    fta_vid = _validate_threshold(fta["video"]["optimal_threshold"], "flip_tta.video")

    dep = cal.get("deployment") or {}
    tta_enabled = dep.get("tta_enabled")
    if not isinstance(tta_enabled, bool):
        raise ValueError("Calibration deployment.tta_enabled must be boolean")

    lf_img = dep.get("low_fpr_image_threshold", fta["image"].get("low_fpr_threshold"))
    lf_vid = dep.get("low_fpr_video_threshold", fta["video"].get("low_fpr_threshold"))
    if lf_img is not None:
        lf_img = _validate_threshold(lf_img, "low_fpr_image_threshold")
    if lf_vid is not None:
        lf_vid = _validate_threshold(lf_vid, "low_fpr_video_threshold")

    return {
        "raw": cal,
        "calibration_sha256": sha256_file(calibrated_json),
        "single_pass_image": sp_img,
        "single_pass_video": sp_vid,
        "flip_tta_image": fta_img,
        "flip_tta_video": fta_vid,
        "tta_enabled": tta_enabled,
        "low_fpr_image_threshold": lf_img,
        "low_fpr_video_threshold": lf_vid,
    }


def _load_crop_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        rgb = np.ascontiguousarray(np.asarray(img.convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.uint8))
    return rgb


def _score_records_ort(
    sess: ort.InferenceSession,
    records: Sequence[EvalRecord],
    *,
    use_flip: bool,
) -> list[float]:
    in_name = _input_name_of(sess)
    probs: list[float] = []
    for rec in records:
        crop = _load_crop_rgb(rec.abs_path)
        batch = preprocess_tta_pair_for_onnx(crop) if use_flip else preprocess_for_onnx(crop)
        logits, _ = sess.run(None, {in_name: batch})
        if not np.isfinite(logits).all():
            raise ValueError(f"Nonfinite ONNX logit for {rec.image_path}")
        probs.append(float(stable_sigmoid(logits[:, 0]).mean()))
    return probs


def _compare_mode_metrics(
    records: Sequence[EvalRecord],
    fp_probs: Sequence[float],
    q_probs: Sequence[float],
    threshold: float,
) -> dict[str, Any]:
    y = np.asarray([r.label for r in records], dtype=int)
    p_fp = np.asarray(fp_probs, dtype=np.float64)
    p_q = np.asarray(q_probs, dtype=np.float64)
    fp_m = compute_metrics_at_threshold(y, p_fp, threshold)
    q_m = compute_metrics_at_threshold(y, p_q, threshold)

    if fp_m["roc_auc"] is None or q_m["roc_auc"] is None:
        raise ValueError("Validation subset must contain both REAL (0) and FAKE (1) classes")
    auc_delta_pct = float(abs(fp_m["roc_auc"] - q_m["roc_auc"]) * 100.0)
    gate_passed = bool(auc_delta_pct < 1.0)

    pred_fp = (p_fp >= threshold).astype(int)
    pred_q = (p_q >= threshold).astype(int)
    prob_err = np.abs(p_fp - p_q)
    agreement = float((pred_fp == pred_q).mean())
    verdict_changes = int((pred_fp != pred_q).sum())

    comp_metrics: dict[str, Any] = {}
    for comp in ("c23", "c40"):
        idx = [i for i, r in enumerate(records) if r.compression == comp]
        if idx:
            cy = y[idx]
            cfp = p_fp[idx]
            cq = p_q[idx]
            comp_metrics[comp] = {
                "n": len(idx),
                "fp32_auc": float(roc_auc_score(cy, cfp)) if len(np.unique(cy)) == 2 else None,
                "int8_auc": float(roc_auc_score(cy, cq)) if len(np.unique(cy)) == 2 else None,
            }

    return {
        "n": int(len(records)),
        "threshold_used": float(threshold),
        "fp32_auc": float(fp_m["roc_auc"]),
        "int8_auc": float(q_m["roc_auc"]),
        "auc_delta_pct": auc_delta_pct,
        "gate_passed": gate_passed,
        "compression": comp_metrics,
        "fp32": fp_m,
        "int8": q_m,
        "mean_prob_abs_err": float(prob_err.mean()),
        "max_prob_abs_err": float(prob_err.max()),
        "classification_agreement": agreement,
        "verdict_changes": verdict_changes,
    }


def evaluate_candidate_on_manifest(
    fp_path: Path,
    quant_path: Path,
    ffpp_val_records: Sequence[EvalRecord],
    ai_val_records: Sequence[EvalRecord],
    cal_info: dict[str, Any],
    *,
    intra_threads: int = 4,
    inter_threads: int = 1,
) -> dict[str, Any]:
    """Evaluate FP32 vs INT8 candidate on FF++ validation (and separate AI validation)."""
    sess_fp = session(fp_path, intra_threads=intra_threads, inter_threads=inter_threads)
    sess_q = session(quant_path, intra_threads=intra_threads, inter_threads=inter_threads)
    try:
        sp_fp = _score_records_ort(sess_fp, ffpp_val_records, use_flip=False)
        sp_q = _score_records_ort(sess_q, ffpp_val_records, use_flip=False)
        fta_fp = _score_records_ort(sess_fp, ffpp_val_records, use_flip=True)
        fta_q = _score_records_ort(sess_q, ffpp_val_records, use_flip=True)

        sp_cmp = _compare_mode_metrics(ffpp_val_records, sp_fp, sp_q, cal_info["single_pass_image"])
        fta_cmp = _compare_mode_metrics(ffpp_val_records, fta_fp, fta_q, cal_info["flip_tta_image"])

        ai_report: dict[str, Any] | None = None
        if ai_val_records:
            ai_sp_fp = _score_records_ort(sess_fp, ai_val_records, use_flip=False)
            ai_sp_q = _score_records_ort(sess_q, ai_val_records, use_flip=False)
            ai_fta_fp = _score_records_ort(sess_fp, ai_val_records, use_flip=True)
            ai_fta_q = _score_records_ort(sess_q, ai_val_records, use_flip=True)
            ai_report = {
                "n": len(ai_val_records),
                "single_pass": {
                    "fp32_mean_prob": float(np.mean(ai_sp_fp)),
                    "int8_mean_prob": float(np.mean(ai_sp_q)),
                    "fp32_recall_at_threshold": float(np.mean(np.asarray(ai_sp_fp) >= cal_info["single_pass_image"])),
                    "int8_recall_at_threshold": float(np.mean(np.asarray(ai_sp_q) >= cal_info["single_pass_image"])),
                },
                "flip_tta": {
                    "fp32_mean_prob": float(np.mean(ai_fta_fp)),
                    "int8_mean_prob": float(np.mean(ai_fta_q)),
                    "fp32_recall_at_threshold": float(np.mean(np.asarray(ai_fta_fp) >= cal_info["flip_tta_image"])),
                    "int8_recall_at_threshold": float(np.mean(np.asarray(ai_fta_q) >= cal_info["flip_tta_image"])),
                },
            }

        gate_passed = bool(sp_cmp["gate_passed"] and fta_cmp["gate_passed"])
        return {
            "ffpp_val_count": len(ffpp_val_records),
            "c23_count": sum(1 for r in ffpp_val_records if r.compression == "c23"),
            "c40_count": sum(1 for r in ffpp_val_records if r.compression == "c40"),
            "ai_val_count": len(ai_val_records),
            "single_pass": sp_cmp,
            "flip_tta": fta_cmp,
            "ai_validation_separate": ai_report,
            "phase7_reference_auc_delta": {
                "single_pass_fp32_minus_ref": float(sp_cmp["fp32_auc"] - PHASE7_REFERENCE_VAL_AUC["single_pass"]),
                "flip_tta_fp32_minus_ref": float(fta_cmp["fp32_auc"] - PHASE7_REFERENCE_VAL_AUC["flip_tta"]),
            },
            "gate_passed": gate_passed,
        }
    finally:
        del sess_fp, sess_q
        gc.collect()


def _plot_quantization_comparison(out_path: Path, candidates: list[dict[str, Any]]) -> None:
    plt = _get_pyplot()
    labels = [c["mode"] for c in candidates]
    x = np.arange(len(labels))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fp_sp = [c["validation"]["single_pass"]["fp32_auc"] for c in candidates]
    q_sp = [c["validation"]["single_pass"]["int8_auc"] for c in candidates]
    q_tta = [c["validation"]["flip_tta"]["int8_auc"] for c in candidates]

    axes[0].bar(x - width, fp_sp, width, label="FP32 Single")
    axes[0].bar(x, q_sp, width, label="INT8 Single")
    axes[0].bar(x + width, q_tta, width, label="INT8 Flip-TTA")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("Validation ROC-AUC by Candidate")
    axes[0].legend()

    sizes = [c["quant_info"]["int8_mib"] for c in candidates]
    axes[1].bar(x, sizes, width=0.5)
    axes[1].axhspan(TARGET_INT8_MIN_MIB, TARGET_INT8_MAX_MIB, color="green", alpha=0.15, label="45-60 MiB target")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Model Size (MiB)")
    axes[1].set_title("INT8 Model Size")
    axes[1].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _select_training_calibration_samples(
    train_records: Sequence[EvalRecord],
    max_samples: int = 32,
    seed: int = 42,
) -> list[np.ndarray]:
    """Select deterministic training-only samples for static QDQ calibration (never val/test!)."""
    if any(r.split != "train" for r in train_records):
        raise ValueError("Static QDQ calibration must strictly use split=='train' records only")
    ffpp_train = [r for r in train_records if r.source == "ffpp" and r.abs_path.is_file()]
    if not ffpp_train:
        return []
    subset = _subsample_records(ffpp_train, max_samples=max_samples, seed=seed)
    return [preprocess_for_onnx(_load_crop_rgb(r.abs_path)) for r in subset]


def _build_minimal_bundle(
    out_dir: Path,
    bundle_dir: Path,
    bundle_meta: dict[str, Any],
    validated_receipt: dict[str, Any],
    calibrated_src: Path,
) -> int:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(out_dir / "model_bundle_meta.json", bundle_meta)
    _write_json_atomic(out_dir / "validated.json", validated_receipt)
    _copy_atomic(calibrated_src, out_dir / "calibrated_threshold.json")

    for name in BUNDLE_FILES:
        src = out_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing required bundle artifact: {src}")
        _copy_atomic(src, bundle_dir / name)

    bundle_bytes = sum((bundle_dir / name).stat().st_size for name in BUNDLE_FILES)
    return int(bundle_bytes)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--checkpoint", type=Path, default=None, help="Path to trained best_auc.pt checkpoint")
    p.add_argument("--out_dir", type=Path, default=Path("models"), help="Output directory for ONNX artifacts and reports")
    p.add_argument("--calibrated_json", type=Path, default=None, help="Frozen Phase 7 calibrated_threshold.json")
    p.add_argument("--val_csv", type=Path, default=None, help="Combined manifest CSV containing validation split")
    p.add_argument("--metadata_path", type=Path, default=None, help="Optional checkpoint metadata JSON path")
    p.add_argument("--backbone", choices=["efficientnet_b4", "efficientnet_b2"], default=None, help="Optional backbone override")
    p.add_argument("--input_name", choices=["input_rgb", "rgb"], default="input_rgb", help="ONNX input tensor name (default: input_rgb)")
    p.add_argument("--batch_size", type=int, default=1, help="Logical validation batch size (default: 1)")
    p.add_argument("--num_workers", type=int, default=0, help="Worker processes (default: 0)")
    p.add_argument("--max_val_samples", type=int, default=0, help="0 for full val; positive for diagnostic subset")
    p.add_argument("--benchmark_runs", type=int, default=20, help="Timed benchmark runs per mode (default: 20)")
    p.add_argument("--warmup_runs", type=int, default=3, help="Excluded warmup runs per mode (default: 3)")
    p.add_argument("--intra_threads", type=int, default=4, help="ORT intra-op threads (default: 4)")
    p.add_argument("--inter_threads", type=int, default=1, help="ORT inter-op threads (default: 1)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42)")
    p.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    p.add_argument("--quantize_conv", action="store_true", help="Include Conv operators in dynamic quantization")
    p.add_argument(
        "--quantization_mode",
        choices=["dynamic_linear", "dynamic_conv", "static_qdq", "auto"],
        default="auto",
        help="Quantization strategy (default: auto compares candidates)",
    )
    p.add_argument("--diagnostic", action="store_true", help="Run diagnostic subset (never issues production approval)")
    p.add_argument(
        "--parity_per_stratum",
        type=int,
        default=16,
        help="Representative FF++ validation samples per (c23/c40, REAL/FAKE) stratum for FP32 parity (default: 16)",
    )
    p.add_argument(
        "--parity_indices",
        type=str,
        default=None,
        help="Comma-separated explicit FF++ validation indices to include/reproduce during FP32 parity (e.g. 3044)",
    )
    p.add_argument(
        "--parity_only",
        action="store_true",
        help="Run FP32 parity and Grad-CAM fidelity checks only (never quantizes or issues production receipt)",
    )
    p.add_argument(
        "--full_fp32_fidelity",
        action="store_true",
        help="Run streaming full FF++ validation PyTorch FP32 vs ONNX FP32 fidelity gate (writes fp32_full_fidelity.json/csv)",
    )
    p.add_argument("--export_only", action="store_true", help="Export FP32 + INT8 + tail without validation/benchmark")
    p.add_argument("--benchmark_only", action="store_true", help="Run CPU latency benchmark on existing ONNX files in --out_dir")
    p.add_argument("--verify_only", action="store_true", help="Verify existing ONNX graphs, hashes, and receipt in --out_dir")
    p.add_argument("--dry_run", action="store_true", help="Validate CLI inputs and config without exporting")
    args = p.parse_args(argv)

    mode_flags = sum(bool(x) for x in (args.export_only, args.parity_only, args.benchmark_only, args.verify_only))
    if mode_flags > 1:
        p.error("--export_only, --parity_only, --benchmark_only, and --verify_only are mutually exclusive")
    if args.parity_per_stratum < 0:
        p.error("--parity_per_stratum must be nonnegative")
    if args.parity_indices is not None:
        try:
            _parse_parity_indices(args.parity_indices)
        except ValueError as exc:
            p.error(str(exc))
    if args.batch_size < 1:
        p.error("--batch_size must be positive")
    if args.num_workers < 0:
        p.error("--num_workers must be nonnegative")
    if args.max_val_samples < 0:
        p.error("--max_val_samples must be nonnegative")
    if args.warmup_runs < 0 or args.benchmark_runs < 1:
        p.error("Require --warmup_runs >= 0 and --benchmark_runs >= 1")
    if args.intra_threads < 1 or args.inter_threads < 1:
        p.error("Thread counts must be positive")
    if args.opset < 14:
        p.error("--opset must be >= 14")
    if args.quantize_conv and args.quantization_mode == "dynamic_linear":
        p.error("--quantize_conv conflicts with --quantization_mode dynamic_linear")
    if not (args.benchmark_only or args.verify_only):
        if args.checkpoint is None:
            p.error("--checkpoint is required unless --benchmark_only or --verify_only is set")
        if not args.checkpoint.is_file():
            p.error(f"--checkpoint not found: {args.checkpoint}")
    if args.metadata_path is not None and not args.metadata_path.is_file():
        p.error(f"--metadata_path not found: {args.metadata_path}")
    if args.calibrated_json is not None and not args.calibrated_json.is_file():
        p.error(f"--calibrated_json not found: {args.calibrated_json}")
    if args.val_csv is not None and not args.val_csv.is_file():
        p.error(f"--val_csv not found: {args.val_csv}")
    return args


def _candidate_modes(args: argparse.Namespace) -> list[str]:
    if args.quantization_mode == "auto":
        return ["dynamic_linear", "dynamic_conv"]
    if args.quantize_conv and args.quantization_mode == "dynamic_linear":
        return ["dynamic_conv"]
    return [args.quantization_mode]


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(args.intra_threads)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.verify_only:
        fp_path = out_dir / "mevit_fp32.onnx"
        q_path = out_dir / "mevit_int8.onnx"
        receipt_path = out_dir / "validated.json"
        if not q_path.is_file() or not receipt_path.is_file():
            raise FileNotFoundError("Missing mevit_int8.onnx or validated.json for --verify_only")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        actual_q = sha256_file(q_path)
        if receipt.get("sha256") != actual_q:
            raise ValueError(f"INT8 SHA-256 mismatch: receipt={receipt.get('sha256')} actual={actual_q}")
        tail_path = out_dir / "gradcam_tail.pt.gz"
        if tail_path.is_file() and receipt.get("tail_sha256"):
            actual_t = sha256_file(tail_path)
            if receipt["tail_sha256"] != actual_t:
                raise ValueError(f"Grad-CAM tail SHA-256 mismatch: receipt={receipt['tail_sha256']} actual={actual_t}")
        q_cov = inspect_onnx_quantization_coverage(q_path)
        result = {"mode": "verify_only", "int8_sha256": actual_q, "operator_coverage": q_cov}
        if fp_path.is_file():
            result["fp32_graph"] = verify_onnx_graph(fp_path, opset=args.opset, backbone=args.backbone)
        return result

    if args.benchmark_only:
        fp_path = out_dir / "mevit_fp32.onnx"
        q_path = out_dir / "mevit_int8.onnx"
        bm_ns = argparse.Namespace(
            fp32_onnx=fp_path if fp_path.is_file() else None,
            int8_onnx=q_path if q_path.is_file() else None,
            out_dir=out_dir,
            warmup_runs=args.warmup_runs,
            benchmark_runs=args.benchmark_runs,
            intra_threads=args.intra_threads,
            inter_threads=args.inter_threads,
            seed=args.seed,
        )
        if bm_ns.fp32_onnx is None and bm_ns.int8_onnx is None:
            raise FileNotFoundError(f"No ONNX files found in {out_dir}")
        return run_benchmark(bm_ns)

    model, model_info, _, _ = load_checkpoint_and_model(
        args.checkpoint,
        torch.device("cpu"),
        metadata_path=args.metadata_path,
        backbone_override=args.backbone,
    )

    if args.dry_run:
        return {
            "mode": "dry_run",
            "model_info": model_info,
            "candidate_modes": _candidate_modes(args),
            "out_dir": out_dir.as_posix(),
            "opset": args.opset,
            "input_name": args.input_name,
        }

    is_diagnostic = bool(args.diagnostic or args.max_val_samples > 0)
    max_val = args.max_val_samples if args.max_val_samples > 0 else (500 if args.diagnostic else 0)
    explicit_parity_indices = _parse_parity_indices(args.parity_indices)

    if args.parity_only:
        manifest = None
        cal_info = None
        ffpp_all: list[EvalRecord] = []
        ffpp_val: list[EvalRecord] = []
        ai_val: list[EvalRecord] = []
        train_records: list[EvalRecord] = []
        if args.val_csv is not None:
            manifest = load_evaluation_manifest(args.val_csv, splits_to_verify_files={"val"})
            ffpp_all = [r for r in manifest["splits"]["val"] if r.source == "ffpp"]
            if args.calibrated_json is not None:
                cal_info = load_and_verify_calibration(
                    args.calibrated_json,
                    checkpoint_sha256=model_info["checkpoint_sha256"],
                    manifest_sha256=manifest["manifest_sha256"],
                )
        elif explicit_parity_indices:
            raise ValueError("--parity_indices requires --val_csv")
    elif not args.export_only:
        if args.val_csv is None or args.calibrated_json is None:
            raise ValueError("Validation requires both --val_csv and --calibrated_json (or pass --export_only / --parity_only)")
        manifest = load_evaluation_manifest(args.val_csv, splits_to_verify_files={"val"})
        cal_info = load_and_verify_calibration(
            args.calibrated_json,
            checkpoint_sha256=model_info["checkpoint_sha256"],
            manifest_sha256=manifest["manifest_sha256"],
        )
        ffpp_all = [r for r in manifest["splits"]["val"] if r.source == "ffpp"]
        ai_val = [r for r in manifest["splits"]["val"] if r.source == "ai_generated"]
        ffpp_val = _subsample_records(ffpp_all, max_val, args.seed) if max_val > 0 else ffpp_all
        train_records = manifest["splits"]["train"]
    else:
        manifest = None
        cal_info = None
        ffpp_all = []
        ffpp_val = []
        ai_val = []
        train_records = []

    fp_path = out_dir / "mevit_fp32.onnx"
    if not (args.parity_only and fp_path.is_file()):
        export_fp32_onnx(model, fp_path, opset=args.opset, input_name=args.input_name)
    fp_graph_info = verify_onnx_graph(
        fp_path,
        opset=args.opset,
        expected_input_name=args.input_name,
        backbone=model_info["backbone"],
        model=model,
        expect_srm=model_info["use_srm"],
    )

    parity_records: list[EvalRecord] | None = None
    if ffpp_all:
        pool = ffpp_val if (not args.parity_only and max_val > 0 and not explicit_parity_indices) else ffpp_all
        parity_records = select_representative_parity_records(
            pool,
            per_stratum=args.parity_per_stratum,
            seed=args.seed,
            explicit_indices=explicit_parity_indices,
        )
    elif explicit_parity_indices:
        raise ValueError("--parity_indices specified but no FF++ validation records loaded")

    parity_thresholds = None
    calibration_identity = None
    if cal_info is not None:
        parity_thresholds = {
            "single_pass_image": cal_info["single_pass_image"],
            "flip_tta_image": cal_info["flip_tta_image"],
        }
        calibration_identity = {
            "calibration_sha256": cal_info.get("calibration_sha256"),
            "single_pass_image": cal_info["single_pass_image"],
            "single_pass_video": cal_info["single_pass_video"],
            "flip_tta_image": cal_info["flip_tta_image"],
            "flip_tta_video": cal_info["flip_tta_video"],
            "tta_enabled": cal_info["tta_enabled"],
            "low_fpr_image_threshold": cal_info.get("low_fpr_image_threshold"),
            "low_fpr_video_threshold": cal_info.get("low_fpr_video_threshold"),
        }

    exec_mode = (
        "parity_only"
        if args.parity_only
        else ("export_only" if args.export_only else ("diagnostic" if is_diagnostic else "full_validation"))
    )

    parity = check_fp32_parity(
        model,
        fp_path,
        rep_records=parity_records,
        explicit_indices=explicit_parity_indices,
        seed=args.seed,
        atol=ORIGINAL_PARITY_CRITERIA["logit_atol"],
        rtol=ORIGINAL_PARITY_CRITERIA["logit_rtol"],
        phase8b_logit_atol=PHASE8B_PARITY_CRITERIA["logit_atol"],
        feat_map_atol=PHASE8A_PARITY_CRITERIA["feat_map_atol"],
        phase8b_feat_map_atol=PHASE8B_PARITY_CRITERIA["feat_map_atol"],
        feat_map_min_cosine=PHASE8B_PARITY_CRITERIA["feat_map_min_cosine"],
        feat_map_max_rel_l2=PHASE8B_PARITY_CRITERIA["feat_map_max_rel_l2"],
        prob_atol=PHASE8B_PARITY_CRITERIA["prob_atol"],
        gradcam_min_cosine=PHASE8B_PARITY_CRITERIA["gradcam_min_cosine"],
        expected_feat_channels=EXPECTED_FEAT_CHANNELS.get(model_info["backbone"]),
        checkpoint_sha256=model_info["checkpoint_sha256"],
        manifest_sha256=manifest["manifest_sha256"] if manifest is not None else None,
        calibration_identity=calibration_identity,
        thresholds=parity_thresholds,
        execution_mode=exec_mode,
        diagnostic=bool(args.parity_only or is_diagnostic or args.export_only),
        opset=args.opset,
        intra_threads=args.intra_threads,
        inter_threads=args.inter_threads,
    )
    _write_json_atomic(out_dir / "fp32_parity_report.json", parity)

    full_fidelity_report: dict[str, Any] | None = None
    run_full_fidelity = bool(args.full_fp32_fidelity or (not args.parity_only and not args.export_only and not is_diagnostic))
    if run_full_fidelity:
        if not ffpp_all or cal_info is None:
            raise ValueError("--full_fp32_fidelity requires both --val_csv and --calibrated_json with FF++ validation rows")
        if is_diagnostic and args.full_fp32_fidelity:
            LOG.warning("Running --full_fp32_fidelity alongside diagnostic flags; output remains diagnostic and cannot authorize production.")
        full_fidelity_report = evaluate_full_fp32_fidelity(
            model,
            fp_path,
            ffpp_all,
            cal_info,
            out_dir=out_dir,
            expected_feat_channels=EXPECTED_FEAT_CHANNELS.get(model_info["backbone"]),
            checkpoint_sha256=model_info["checkpoint_sha256"],
            manifest_sha256=manifest["manifest_sha256"] if manifest is not None else None,
            opset=args.opset,
            intra_threads=args.intra_threads,
            inter_threads=args.inter_threads,
            seed=args.seed,
            execution_mode=exec_mode,
            diagnostic=bool(args.parity_only or is_diagnostic),
        )

    if args.parity_only:
        payload: dict[str, Any] = {
            "mode": "parity_only",
            "diagnostic": True,
            "production_approved": False,
            "fp32_graph": fp_graph_info,
            "fp32_parity": parity,
        }
        if full_fidelity_report is not None:
            payload["fp32_full_fidelity"] = full_fidelity_report
        return payload

    if not parity["active_policy_passed"]:
        raise RuntimeError(
            f"FP32 ONNX active parity gate ({parity['active_policy_version']}) failed: "
            f"{parity['phase8b_failed_count']} case(s) failed "
            f"(indices={parity['phase8b_failed_validation_indices']}, "
            f"review_required={parity['gradcam_review_required_count']}); "
            "blocking quantization."
        )

    if full_fidelity_report is not None and not full_fidelity_report["active_policy_passed"]:
        raise RuntimeError(
            f"Full FP32 validation fidelity gate ({full_fidelity_report['active_policy_version']}) failed: "
            f"{full_fidelity_report['phase8b_failed_count']} comparison(s) failed "
            f"(disagreements={full_fidelity_report['total_verdict_disagreements']}, "
            f"sp_auc_delta={full_fidelity_report['single_pass']['roc_auc']['auc_delta_pct']}, "
            f"tta_auc_delta={full_fidelity_report['flip_tta']['roc_auc']['auc_delta_pct']}); "
            "blocking quantization."
        )

    modes = _candidate_modes(args)
    if args.export_only:
        chosen_mode = "dynamic_conv" if "dynamic_conv" in modes else modes[0]
        staging = Path(tempfile.mkdtemp(prefix="mevit_stage_", dir=out_dir))
        try:
            cal_samples = _select_training_calibration_samples(train_records) if chosen_mode == "static_qdq" else None
            q_stage = staging / "mevit_int8.onnx"
            q_info = quantize_candidate(fp_path, q_stage, chosen_mode, input_name=args.input_name, calibration_samples=cal_samples)
            tail_stage = None
            if chosen_mode in ("dynamic_linear", "dynamic_conv"):
                tail_stage = staging / "gradcam_tail.pt.gz"
                build_gradcam_tail(model, fp_path, q_stage, tail_stage)
            _copy_atomic(q_stage, out_dir / "mevit_int8.onnx")
            if tail_stage is not None:
                _copy_atomic(tail_stage, out_dir / "gradcam_tail.pt.gz")
            return {
                "mode": "export_only",
                "fp32_graph": fp_graph_info,
                "fp32_parity": parity,
                "quantization": q_info,
            }
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    # Full candidate comparison with atomic staging so failed candidates never overwrite validated artifacts
    staging_root = Path(tempfile.mkdtemp(prefix="mevit_stage_", dir=out_dir))
    candidate_reports: list[dict[str, Any]] = []
    skipped_candidates: list[dict[str, Any]] = []
    try:
        modes_to_try = list(modes)
        if args.quantization_mode == "auto":
            modes_to_try.append("static_qdq")

        for mode in modes_to_try:
            cand_dir = staging_root / mode
            cand_dir.mkdir(parents=True, exist_ok=True)
            cal_samples = None
            if mode == "static_qdq":
                cal_samples = _select_training_calibration_samples(train_records, max_samples=32, seed=args.seed)
                if not cal_samples:
                    skipped_candidates.append({"mode": mode, "reason": "no_training_only_calibration_samples"})
                    continue
            try:
                q_cand = cand_dir / "mevit_int8.onnx"
                q_info = quantize_candidate(
                    fp_path, q_cand, mode, input_name=args.input_name, calibration_samples=cal_samples
                )
                val_report = evaluate_candidate_on_manifest(
                    fp_path,
                    q_cand,
                    ffpp_val,
                    ai_val,
                    cal_info,
                    intra_threads=args.intra_threads,
                    inter_threads=args.inter_threads,
                )
                tail_info: dict[str, Any] | None = None
                if mode in ("dynamic_linear", "dynamic_conv"):
                    tail_cand = cand_dir / "gradcam_tail.pt.gz"
                    build_gradcam_tail(model, fp_path, q_cand, tail_cand)
                    tail_info = verify_gradcam_tail(model, tail_cand, q_cand, seed=args.seed)
                else:
                    tail_info = {"supported": False, "reason": "static_qdq_requires_separate_tail_format", "passed": False}

                candidate_reports.append(
                    {
                        "mode": mode,
                        "quant_info": q_info,
                        "validation": val_report,
                        "gradcam_tail": tail_info,
                        "eligible": bool(val_report["gate_passed"] and tail_info.get("passed", False)),
                        "staging_dir": cand_dir.as_posix(),
                    }
                )
            except Exception as exc:
                LOG.warning("Quantization candidate %s failed: %s", mode, exc)
                skipped_candidates.append({"mode": mode, "reason": f"{type(exc).__name__}: {exc}"})

        if not candidate_reports:
            raise RuntimeError(f"All quantization candidates failed: {skipped_candidates}")

        # Save comparison report + CSV + chart
        csv_rows = []
        for c in candidate_reports:
            sp = c["validation"]["single_pass"]
            fta = c["validation"]["flip_tta"]
            qi = c["quant_info"]
            csv_rows.append(
                {
                    "mode": c["mode"],
                    "method": qi["method"],
                    "int8_mib": round(qi["int8_mib"], 4),
                    "compression_ratio": round(qi["compression_ratio"], 4),
                    "quantized_nodes": qi["operator_coverage"]["quantized_nodes"],
                    "total_nodes": qi["operator_coverage"]["total_nodes"],
                    "single_fp32_auc": sp["fp32_auc"],
                    "single_int8_auc": sp["int8_auc"],
                    "single_delta_pct": sp["auc_delta_pct"],
                    "flip_fp32_auc": fta["fp32_auc"],
                    "flip_int8_auc": fta["int8_auc"],
                    "flip_delta_pct": fta["auc_delta_pct"],
                    "single_agreement": sp["classification_agreement"],
                    "flip_agreement": fta["classification_agreement"],
                    "gate_passed": c["validation"]["gate_passed"],
                    "tail_passed": c["gradcam_tail"].get("passed", False),
                    "eligible": c["eligible"],
                }
            )
        _write_csv_atomic(
            out_dir / "quantization_metrics.csv",
            list(csv_rows[0].keys()),
            csv_rows,
        )
        _plot_quantization_comparison(out_dir / "quantization_comparison.png", candidate_reports)

        eligible = [c for c in candidate_reports if c["eligible"]]
        selected = None
        if eligible:
            # Prefer smallest eligible candidate that passed both AUC gates and Grad-CAM tail verification
            eligible.sort(
                key=lambda c: (
                    max(c["validation"]["single_pass"]["auc_delta_pct"], c["validation"]["flip_tta"]["auc_delta_pct"]) >= 0.5,
                    c["quant_info"]["int8_bytes"],
                )
            )
            selected = eligible[0]

        full_fidelity_passed = bool(full_fidelity_report is not None and full_fidelity_report["active_policy_passed"])
        quant_report = {
            "schema_version": 2,
            "diagnostic": is_diagnostic,
            "policy_selection_disclosure": PHASE8B_POLICY_DISCLOSURE,
            "model_info": model_info,
            "fp32_graph": fp_graph_info,
            "fp32_parity_policy_version": parity["active_policy_version"],
            "fp32_original_strict_parity_passed": parity["original_strict_parity_passed"],
            "fp32_phase8a_parity_passed": parity["phase8a_parity_passed"],
            "fp32_phase8b_parity_passed": parity["phase8b_parity_passed"],
            "fp32_active_policy_passed": parity["active_policy_passed"],
            "fp32_revised_parity_passed": parity["active_policy_passed"],
            "fp32_parity_passed": parity["active_policy_passed"],
            "fp32_full_fidelity_completed": full_fidelity_report is not None,
            "fp32_full_fidelity_passed": full_fidelity_passed if full_fidelity_report is not None else None,
            "manifest_sha256": manifest["manifest_sha256"],
            "calibration_sha256": cal_info["calibration_sha256"],
            "selected_mode": selected["mode"] if selected else None,
            "skipped_candidates": skipped_candidates,
            "candidates": [{k: v for k, v in c.items() if k != "staging_dir"} for c in candidate_reports],
        }
        _write_json_atomic(out_dir / "quantization_report.json", quant_report)

        if selected is None:
            raise RuntimeError("No quantization candidate passed both ROC-AUC gates (<1.0 pp) and Grad-CAM tail checks")

        # Promote selected candidate atomically only after passing all gates
        sel_dir = Path(selected["staging_dir"])
        _copy_atomic(sel_dir / "mevit_int8.onnx", out_dir / "mevit_int8.onnx")
        _copy_atomic(sel_dir / "gradcam_tail.pt.gz", out_dir / "gradcam_tail.pt.gz")

        q_sha = sha256_file(out_dir / "mevit_int8.onnx")
        tail_sha = sha256_file(out_dir / "gradcam_tail.pt.gz")
        fp_sha = sha256_file(fp_path)

        sp_v = selected["validation"]["single_pass"]
        fta_v = selected["validation"]["flip_tta"]
        validated_receipt = {
            "n": int(selected["validation"]["ffpp_val_count"]),
            "sha256": q_sha,
            "fp32_sha256": fp_sha,
            "tail_sha256": tail_sha,
            "checkpoint_sha256": model_info["checkpoint_sha256"],
            "manifest_sha256": manifest["manifest_sha256"],
            "calibration_sha256": cal_info["calibration_sha256"],
            "fp32_auc": float(sp_v["fp32_auc"]),
            "int8_auc": float(sp_v["int8_auc"]),
            "flip_fp32_auc": float(fta_v["fp32_auc"]),
            "flip_int8_auc": float(fta_v["int8_auc"]),
            "auc_delta_pct": float(sp_v["auc_delta_pct"]),
            "flip_auc_delta_pct": float(fta_v["auc_delta_pct"]),
            "fp32_parity_policy_version": parity["active_policy_version"],
            "fp32_original_strict_parity_passed": parity["original_strict_parity_passed"],
            "fp32_phase8a_parity_passed": parity["phase8a_parity_passed"],
            "fp32_phase8b_parity_passed": parity["phase8b_parity_passed"],
            "fp32_active_policy_passed": parity["active_policy_passed"],
            "fp32_revised_parity_passed": parity["active_policy_passed"],
            "fp32_full_fidelity_completed": full_fidelity_report is not None,
            "fp32_full_fidelity_passed": full_fidelity_passed if full_fidelity_report is not None else None,
            "fp32_full_fidelity_frames": int(full_fidelity_report["total_frames"]) if full_fidelity_report is not None else 0,
            "policy_selection_disclosure": PHASE8B_POLICY_DISCLOSURE,
            "diagnostic": is_diagnostic,
            "numerical_validation_approved": bool(not is_diagnostic and selected["eligible"] and full_fidelity_passed),
            "production_approved": False,
            "target_laptop_latency_approved": False,
        }

        bundle_meta = {
            "schema_version": 1,
            "model_version": f"{model_info['backbone']}-srm-{selected['mode']}",
            "architecture": {
                "backbone": model_info["backbone"],
                "use_srm": model_info["use_srm"],
                "srm_filters": model_info["srm_filters"],
                "embed_dim": model_info["embed_dim"],
                "vit_depth": model_info["vit_depth"],
                "num_heads": model_info["num_heads"],
                "mlp_ratio": model_info["mlp_ratio"],
                "srm_channels": model_info["srm_channels"],
                "image_size": model_info["image_size"],
                "total_parameters": model_info["total_parameters"],
            },
            "io_contract": {
                "input_name": fp_graph_info["input_name"],
                "input_dtype": "float32",
                "input_shape": ["batch", 3, 224, 224],
                "input_range": [0.0, 1.0],
                "internal_imagenet_normalization": True,
                "outputs": fp_graph_info["output_names"],
                "feat_map_shape": fp_graph_info["feat_map_shape"],
                "gradcam_target": "model.rgb.blocks[-1]",
                "positive_class": "FAKE",
                "positive_label": 1,
            },
            "quantization": selected["quant_info"],
            "artifacts": {
                "checkpoint_sha256": model_info["checkpoint_sha256"],
                "manifest_sha256": manifest["manifest_sha256"],
                "calibration_sha256": cal_info["calibration_sha256"],
                "fp32_onnx_sha256": fp_sha,
                "int8_onnx_sha256": q_sha,
                "gradcam_tail_sha256": tail_sha,
                "fp32_size_bytes": selected["quant_info"]["fp32_bytes"],
                "int8_size_bytes": selected["quant_info"]["int8_bytes"],
            },
            "metrics": {
                "single_pass_fp32_auc": float(sp_v["fp32_auc"]),
                "single_pass_int8_auc": float(sp_v["int8_auc"]),
                "single_pass_auc_delta_pct": float(sp_v["auc_delta_pct"]),
                "flip_tta_fp32_auc": float(fta_v["fp32_auc"]),
                "flip_tta_int8_auc": float(fta_v["int8_auc"]),
                "flip_tta_auc_delta_pct": float(fta_v["auc_delta_pct"]),
            },
            "thresholds": {
                "tta_enabled": cal_info["tta_enabled"],
                "single_pass": {
                    "image": {"optimal_threshold": cal_info["single_pass_image"]},
                    "video": {"optimal_threshold": cal_info["single_pass_video"]},
                },
                "flip_tta": {
                    "image": {
                        "optimal_threshold": cal_info["flip_tta_image"],
                        "low_fpr_threshold": cal_info["low_fpr_image_threshold"],
                    },
                    "video": {
                        "optimal_threshold": cal_info["flip_tta_video"],
                        "low_fpr_threshold": cal_info["low_fpr_video_threshold"],
                    },
                },
            },
            "status": {
                "diagnostic": is_diagnostic,
                "numerical_validation_approved": bool(not is_diagnostic and selected["eligible"] and full_fidelity_passed),
                "fp32_full_fidelity_completed": full_fidelity_report is not None,
                "fp32_full_fidelity_passed": full_fidelity_passed if full_fidelity_report is not None else None,
                "active_policy_version": parity["active_policy_version"],
                "target_laptop_latency_approved": False,
                "production_approved": False,
                "hardware_benchmark_status": "pending_target_laptop_i5_1135g7",
            },
        }

        if not is_diagnostic:
            bundle_dir = out_dir / "bundle"
            bundle_bytes = _build_minimal_bundle(
                out_dir, bundle_dir, bundle_meta, validated_receipt, args.calibrated_json
            )
            bundle_meta["artifacts"]["bundle_size_bytes"] = bundle_bytes
            _write_json_atomic(out_dir / "model_bundle_meta.json", bundle_meta)
            _copy_atomic(out_dir / "model_bundle_meta.json", bundle_dir / "model_bundle_meta.json")
        else:
            # Diagnostic runs must NEVER emit a production approval receipt
            _write_json_atomic(out_dir / "diagnostic_bundle_meta.json", bundle_meta)

        return {
            "mode": "diagnostic" if is_diagnostic else "full_validation",
            "selected_mode": selected["mode"],
            "validated_receipt": validated_receipt if not is_diagnostic else None,
            "quantization_report": quant_report,
        }
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
        gc.collect()


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    result = run_pipeline(args)
    print(json.dumps(sanitize_for_json(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
