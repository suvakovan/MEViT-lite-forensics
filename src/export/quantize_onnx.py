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


def check_fp32_parity(
    model: CompactMEViT,
    fp_path: Path,
    *,
    rep_crops: Sequence[np.ndarray] | None = None,
    seed: int = 42,
    atol: float = 1e-4,
    rtol: float = 0.0,
    intra_threads: int = 4,
    inter_threads: int = 1,
) -> dict[str, Any]:
    """Compare PyTorch FP32 and ONNX FP32 on random B=1/2, constant/zero, flip, and crop batches."""
    model.cpu().eval()
    rng = np.random.default_rng(seed)
    cases: list[tuple[str, np.ndarray]] = [
        ("random_batch_1", rng.random((1, 3, 224, 224), dtype=np.float32)),
        ("random_batch_2", rng.random((2, 3, 224, 224), dtype=np.float32)),
        ("zeros_batch_1", np.zeros((1, 3, 224, 224), dtype=np.float32)),
        ("constant_half_batch_1", np.full((1, 3, 224, 224), 0.5, dtype=np.float32)),
    ]
    base_crop = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    cases.append(("flip_tta_batch_2", preprocess_tta_pair_for_onnx(base_crop)))
    if rep_crops:
        for idx, crop in enumerate(rep_crops[:4]):
            cases.append((f"val_crop_{idx}", preprocess_for_onnx(crop)))
            if idx == 0:
                cases.append((f"val_crop_{idx}_flip_tta", preprocess_tta_pair_for_onnx(crop)))

    sess = session(fp_path, intra_threads=intra_threads, inter_threads=inter_threads)
    in_name = _input_name_of(sess)
    report: dict[str, Any] = {
        "atol": float(atol),
        "rtol": float(rtol),
        "input_name": in_name,
        "cases": {},
        "max_logit_abs_err": 0.0,
        "max_feat_map_abs_err": 0.0,
        "passed": True,
    }
    try:
        with torch.no_grad():
            for name, batch in cases:
                ref_logit, ref_fmap = model(torch.from_numpy(batch))
                ref_logit_np = ref_logit.numpy()
                ref_fmap_np = ref_fmap.numpy()
                ort_logit, ort_fmap = sess.run(None, {in_name: batch})
                finite = bool(
                    np.isfinite(ref_logit_np).all()
                    and np.isfinite(ref_fmap_np).all()
                    and np.isfinite(ort_logit).all()
                    and np.isfinite(ort_fmap).all()
                )
                l_diff = np.abs(ref_logit_np - ort_logit)
                f_diff = np.abs(ref_fmap_np - ort_fmap)
                l_max, l_mean = float(l_diff.max()), float(l_diff.mean())
                f_max, f_mean = float(f_diff.max()), float(f_diff.mean())
                case_ok = bool(
                    finite
                    and np.allclose(ref_logit_np, ort_logit, rtol=rtol, atol=atol, equal_nan=False)
                    and np.allclose(ref_fmap_np, ort_fmap, rtol=rtol, atol=atol, equal_nan=False)
                )
                report["cases"][name] = {
                    "batch_size": int(batch.shape[0]),
                    "finite": finite,
                    "logit_max_abs_err": l_max,
                    "logit_mean_abs_err": l_mean,
                    "feat_map_max_abs_err": f_max,
                    "feat_map_mean_abs_err": f_mean,
                    "passed": case_ok,
                }
                report["max_logit_abs_err"] = max(report["max_logit_abs_err"], l_max)
                report["max_feat_map_abs_err"] = max(report["max_feat_map_abs_err"], f_max)
                if not case_ok:
                    report["passed"] = False
    finally:
        del sess
        gc.collect()
    return report


@torch.no_grad()
def validate(model, fp, quant, x, y) -> dict[str, Any]:
    """Validate FP32 parity and INT8 AUC gate (< 1.0 percentage point drop).

    Preserves the exact contract expected by ``tests/test_gate.py``.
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
        metrics: dict[str, Any] = {"n": int(len(y)), "sha256": sha256(Path(quant).read_bytes()).hexdigest()}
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
                for expected, actual in zip(ref, outputs, strict=True):
                    np.testing.assert_allclose(
                        expected.detach().numpy(), actual, rtol=0.0, atol=1e-4, equal_nan=False
                    )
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
    p.add_argument("--export_only", action="store_true", help="Export FP32 + INT8 + tail without validation/benchmark")
    p.add_argument("--benchmark_only", action="store_true", help="Run CPU latency benchmark on existing ONNX files in --out_dir")
    p.add_argument("--verify_only", action="store_true", help="Verify existing ONNX graphs, hashes, and receipt in --out_dir")
    p.add_argument("--dry_run", action="store_true", help="Validate CLI inputs and config without exporting")
    args = p.parse_args(argv)

    mode_flags = sum(bool(x) for x in (args.export_only, args.benchmark_only, args.verify_only))
    if mode_flags > 1:
        p.error("--export_only, --benchmark_only, and --verify_only are mutually exclusive")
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

    if not args.export_only:
        if args.val_csv is None or args.calibrated_json is None:
            raise ValueError("Validation requires both --val_csv and --calibrated_json (or pass --export_only)")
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
        ffpp_val = []
        ai_val = []
        train_records = []

    fp_path = out_dir / "mevit_fp32.onnx"
    export_fp32_onnx(model, fp_path, opset=args.opset, input_name=args.input_name)
    fp_graph_info = verify_onnx_graph(
        fp_path,
        opset=args.opset,
        expected_input_name=args.input_name,
        backbone=model_info["backbone"],
        model=model,
        expect_srm=model_info["use_srm"],
    )
    rep_crops = [_load_crop_rgb(r.abs_path) for r in ffpp_val[:4]] if ffpp_val else None
    parity = check_fp32_parity(
        model,
        fp_path,
        rep_crops=rep_crops,
        seed=args.seed,
        atol=1e-4,
        rtol=0.0,
        intra_threads=args.intra_threads,
        inter_threads=args.inter_threads,
    )
    _write_json_atomic(out_dir / "fp32_parity_report.json", parity)
    if not parity["passed"]:
        raise RuntimeError("FP32 ONNX numerical parity gate failed (atol=1e-4, rtol=0)")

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

        quant_report = {
            "schema_version": 1,
            "diagnostic": is_diagnostic,
            "model_info": model_info,
            "fp32_graph": fp_graph_info,
            "fp32_parity_passed": parity["passed"],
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
            "diagnostic": is_diagnostic,
            "numerical_validation_approved": bool(not is_diagnostic and selected["eligible"]),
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
                "numerical_validation_approved": bool(not is_diagnostic and selected["eligible"]),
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
