"""Comprehensive Phase 8 tests for ONNX export, INT8 quantization, tail sharing, benchmark, and pure-CPU engine."""

from __future__ import annotations

import csv
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import onnx
from PIL import Image
import pytest
import torch

from src.explain.gradcam_ela import gradcam
from src.explain.tail import load_tail
from src.export import benchmark_cpu as bm
from src.export import onnx_inference as inf
from src.export import quantize_onnx as q
from src.models.compact_mevit import CompactMEViT
from src.training.evaluate import load_checkpoint_and_model, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_RUNTIME_IMPORTS = ("torch", "torchvision", "timm", "albumentations", "sklearn", "transformers")


def _make_sample_crop(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)


def _write_rgb_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


def _build_phase7_calibration(ckpt_sha: str, manifest_sha: str, *, tta_enabled: bool = True) -> dict:
    return {
        "schema_version": 1,
        "exp_name": "synthetic_phase8",
        "checkpoint_sha256": ckpt_sha,
        "manifest_sha256": manifest_sha,
        "calibration_split": "val",
        "calibration_source": "ffpp",
        "positive_class": "FAKE",
        "positive_label": 1,
        "default_threshold": 0.5,
        "optimal_threshold": 0.74 if tta_enabled else 0.88,
        "low_fpr_threshold": None if tta_enabled else 0.90,
        "single_pass": {
            "image": {"optimal_threshold": 0.88, "low_fpr_threshold": 0.92},
            "video": {"optimal_threshold": 0.48, "low_fpr_threshold": 0.65},
        },
        "flip_tta": {
            "image": {"optimal_threshold": 0.74, "low_fpr_threshold": None},
            "video": {"optimal_threshold": 0.58, "low_fpr_threshold": 0.79},
        },
        "deployment": {
            "tta_enabled": tta_enabled,
            "image_threshold": 0.74 if tta_enabled else 0.88,
            "video_threshold": 0.58 if tta_enabled else 0.48,
            "low_fpr_image_threshold": None,
            "low_fpr_video_threshold": 0.79,
            "selection_basis": "validation_ffpp_only",
        },
    }


def _make_bundle_meta(
    onnx_path: Path,
    cal_path: Path,
    *,
    input_name: str = "input_rgb",
    tta_enabled: bool = True,
    sp_img: float = 0.88,
    sp_vid: float = 0.48,
    fta_img: float = 0.74,
    fta_vid: float = 0.58,
) -> dict:
    is_fp32 = "fp32" in onnx_path.name.lower()
    digest = sha256_file(onnx_path)
    return {
        "schema_version": 1,
        "model_version": "synthetic-test-v1",
        "io_contract": {"input_name": input_name, "outputs": ["logit", "feat_map"]},
        "artifacts": {
            "fp32_onnx_sha256": digest if is_fp32 else "0" * 64,
            "int8_onnx_sha256": "0" * 64 if is_fp32 else digest,
            "calibration_sha256": sha256_file(cal_path),
        },
        "thresholds": {
            "tta_enabled": tta_enabled,
            "single_pass": {
                "image": {"optimal_threshold": sp_img},
                "video": {"optimal_threshold": sp_vid},
            },
            "flip_tta": {
                "image": {"optimal_threshold": fta_img, "low_fpr_threshold": None},
                "video": {"optimal_threshold": fta_vid, "low_fpr_threshold": 0.79},
            },
        },
    }


@pytest.fixture(scope="session")
def b2_shallow_bundle(tmp_path_factory):
    """Session-scoped lightweight vit_depth=1 B2 model exported once (both input_rgb and quantized candidates)."""
    torch.set_num_threads(4)
    torch.manual_seed(11)
    folder = tmp_path_factory.mktemp("p8_b2_shallow")
    model = CompactMEViT(backbone_name="efficientnet_b2", pretrained=False, use_srm=True, vit_depth=1).eval()
    fp_path = folder / "mevit_fp32.onnx"
    q_lin_path = folder / "mevit_int8_linear.onnx"
    q_conv_path = folder / "mevit_int8_conv.onnx"

    q.export_fp32_onnx(model, fp_path, opset=17, input_name="input_rgb")
    lin_info = q.quantize_candidate(fp_path, q_lin_path, "dynamic_linear", input_name="input_rgb")
    conv_info = q.quantize_candidate(fp_path, q_conv_path, "dynamic_conv", input_name="input_rgb")

    # Save raw unwrapped checkpoint + metadata
    ckpt_path = folder / "best_auc.pt"
    torch.save(model.state_dict(), ckpt_path)
    meta_path = folder / "best_auc_metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "model_config": {
                    "backbone": "efficientnet_b2",
                    "use_srm": True,
                    "image_size": 224,
                    "embed_dim": 512,
                    "vit_depth": 1,
                    "num_heads": 8,
                    "mlp_ratio": 4.0,
                    "dropout": 0.1,
                    "srm_channels": 128,
                }
            }
        ),
        encoding="utf-8",
    )

    yield {
        "dir": folder,
        "model": model,
        "fp": fp_path,
        "q_lin": q_lin_path,
        "q_conv": q_conv_path,
        "lin_info": lin_info,
        "conv_info": conv_info,
        "ckpt": ckpt_path,
        "ckpt_meta": meta_path,
    }
    gc.collect()


@pytest.fixture(scope="session")
def b2_full_depth_bundle(tmp_path_factory):
    """Session-scoped full-depth vit_depth=6 B2 fixture exported ONCE for genuine Grad-CAM tail sharing."""
    torch.set_num_threads(4)
    torch.manual_seed(7)
    folder = tmp_path_factory.mktemp("p8_b2_depth6")
    model = CompactMEViT(backbone_name="efficientnet_b2", pretrained=False, use_srm=True, vit_depth=6).eval()
    fp_path = folder / "mevit_fp32.onnx"
    q_path = folder / "mevit_int8.onnx"
    tail_path = folder / "gradcam_tail.pt.gz"
    q.export_fp32_onnx(model, fp_path, opset=17, input_name="rgb")
    q.quantize_candidate(fp_path, q_path, "dynamic_conv", input_name="rgb")
    q.build_gradcam_tail(model, fp_path, q_path, tail_path)
    yield {
        "dir": folder,
        "model": model,
        "fp": fp_path,
        "q": q_path,
        "tail": tail_path,
    }
    gc.collect()


@pytest.fixture(scope="session")
def b4_contract_fp32(tmp_path_factory):
    """Session-scoped B4 vit_depth=1 FP32 export to verify 448-channel final-block feat_map contract."""
    torch.set_num_threads(4)
    torch.manual_seed(3)
    folder = tmp_path_factory.mktemp("p8_b4_contract")
    model = CompactMEViT(backbone_name="efficientnet_b4", pretrained=False, use_srm=True, vit_depth=1).eval()
    fp_path = folder / "mevit_fp32.onnx"
    q.export_fp32_onnx(model, fp_path, opset=17, input_name="input_rgb")
    yield {"model": model, "fp": fp_path}
    gc.collect()


# ---------------------------------------------------------------------------
# 1. CLI parsing & validation
# ---------------------------------------------------------------------------


def test_quantize_cli_parse_and_validation(tmp_path):
    ckpt = tmp_path / "m.pt"
    ckpt.write_bytes(b"placeholder")
    args = q.parse_args(
        [
            "--checkpoint",
            str(ckpt),
            "--out_dir",
            str(tmp_path / "out"),
            "--quantization_mode",
            "dynamic_conv",
            "--diagnostic",
            "--max_val_samples",
            "50",
            "--intra_threads",
            "4",
            "--inter_threads",
            "1",
            "--opset",
            "17",
        ]
    )
    assert args.quantization_mode == "dynamic_conv"
    assert args.diagnostic and args.max_val_samples == 50

    with pytest.raises(SystemExit):
        q.parse_args(["--checkpoint", str(ckpt), "--export_only", "--verify_only"])
    with pytest.raises(SystemExit):
        q.parse_args(["--checkpoint", str(ckpt), "--export_only", "--parity_only"])
    with pytest.raises(SystemExit):
        q.parse_args(["--checkpoint", str(ckpt), "--parity_per_stratum", "-1"])
    with pytest.raises(SystemExit):
        q.parse_args(["--checkpoint", str(ckpt), "--parity_indices", "abc"])
    with pytest.raises(SystemExit):
        q.parse_args(["--checkpoint", str(ckpt), "--quantize_conv", "--quantization_mode", "dynamic_linear"])
    with pytest.raises(SystemExit):
        q.parse_args(["--checkpoint", str(tmp_path / "missing.pt")])
    with pytest.raises(SystemExit):
        q.parse_args([])

    p_args = q.parse_args(
        [
            "--checkpoint",
            str(ckpt),
            "--parity_only",
            "--parity_per_stratum",
            "16",
            "--parity_indices",
            "3044, 12",
        ]
    )
    assert p_args.parity_only is True
    assert p_args.parity_per_stratum == 16
    assert q._parse_parity_indices(p_args.parity_indices) == [3044, 12]


def test_benchmark_cli_parse_and_validation(tmp_path):
    f = tmp_path / "model.onnx"
    f.write_bytes(b"x")
    args = bm.parse_args(["--int8_onnx", str(f), "--warmup_runs", "2", "--benchmark_runs", "5"])
    assert args.warmup_runs == 2 and args.benchmark_runs == 5
    with pytest.raises(SystemExit):
        bm.parse_args([])
    with pytest.raises(SystemExit):
        bm.parse_args(["--int8_onnx", str(f), "--benchmark_runs", "0"])


# ---------------------------------------------------------------------------
# 2. Checkpoint loading (raw, wrapped, DataParallel prefix)
# ---------------------------------------------------------------------------


def test_checkpoint_loading_raw_wrapped_and_dataparallel(b2_shallow_bundle, tmp_path):
    model = b2_shallow_bundle["model"]
    meta_path = b2_shallow_bundle["ckpt_meta"]

    # Raw state_dict
    loaded_raw, info_raw, _, _ = load_checkpoint_and_model(
        b2_shallow_bundle["ckpt"], torch.device("cpu"), metadata_path=meta_path
    )
    assert info_raw["backbone"] == "efficientnet_b2" and info_raw["use_srm"] is True

    # Wrapped checkpoint with DataParallel module. prefix
    dp_state = {f"module.{k}": v for k, v in model.state_dict().items()}
    wrapped = {
        "model_state_dict": dp_state,
        "model_config": json.loads(meta_path.read_text(encoding="utf-8"))["model_config"],
    }
    wrapped_path = tmp_path / "wrapped_dp.pt"
    torch.save(wrapped, wrapped_path)
    loaded_dp, info_dp, _, _ = load_checkpoint_and_model(wrapped_path, torch.device("cpu"))
    assert info_dp["total_parameters"] == info_raw["total_parameters"]
    for k in loaded_raw.state_dict():
        torch.testing.assert_close(loaded_raw.state_dict()[k], loaded_dp.state_dict()[k])


# ---------------------------------------------------------------------------
# 3. ONNX graph contracts (opset, dynamic batch, dual outputs, B2/B4, SRM)
# ---------------------------------------------------------------------------


def test_b2_and_b4_graph_contracts_and_srm(b2_shallow_bundle, b4_contract_fp32):
    b2_info = q.verify_onnx_graph(
        b2_shallow_bundle["fp"],
        opset=17,
        expected_input_name="input_rgb",
        backbone="efficientnet_b2",
        model=b2_shallow_bundle["model"],
        expect_srm=True,
    )
    assert b2_info["feat_map_shape"] == ["batch", 352, 7, 7]
    assert b2_info["dynamic_batch"] is True
    assert b2_info["srm_preserved"] is True

    b4_info = q.verify_onnx_graph(
        b4_contract_fp32["fp"],
        opset=17,
        expected_input_name="input_rgb",
        backbone="efficientnet_b4",
        model=b4_contract_fp32["model"],
        expect_srm=True,
    )
    assert b4_info["feat_map_shape"] == ["batch", 448, 7, 7]
    assert b4_info["srm_preserved"] is True

    # Reject wrong backbone channel contract (never allow conv_head mismatch)
    with pytest.raises(ValueError, match="channels 448"):
        q.verify_onnx_graph(b2_shallow_bundle["fp"], backbone="efficientnet_b4")


def test_fp32_parity_strict_tolerance(b2_shallow_bundle):
    crop = _make_sample_crop(10)
    report = q.check_fp32_parity(
        b2_shallow_bundle["model"],
        b2_shallow_bundle["fp"],
        rep_crops=[crop],
        seed=42,
        atol=1e-4,
        rtol=0.0,
    )
    assert report["policy_version"] == q.PHASE8B_POLICY_VERSION
    assert report["active_policy_version"] == q.PHASE8B_POLICY_VERSION
    assert report["passed"] is True
    assert report["active_policy_passed"] is True
    assert report["revised_parity_passed"] is True
    assert report["phase8b_parity_passed"] is True
    assert report["phase8a_parity_passed"] is True
    assert report["original_strict_parity_passed"] is True
    assert report["atol"] == 1e-4 and report["rtol"] == 0.0
    assert {"random_batch_1", "random_batch_2", "zeros_batch_1", "constant_half_batch_1", "flip_tta_batch_2"}.issubset(
        report["cases"]
    )
    assert all(c["finite"] and c["passed"] for c in report["cases"].values())
    assert "original_criteria" in report and "phase8a_criteria" in report and "phase8b_criteria" in report
    assert "original_strict" in report["policies"]
    assert q.PHASE8A_POLICY_VERSION in report["policies"]
    assert q.PHASE8B_POLICY_VERSION in report["policies"]
    assert "policy_selection_disclosure" in report
    assert "revised_parity_passed_meaning" in report
    assert "model_hashes" in report and "software_versions" in report and "runtime_config" in report
    assert report["min_feat_map_cosine_similarity"] >= 0.99999
    assert report["max_feat_map_relative_l2_error"] <= 1e-4
    # Report must serialize strictly with allow_nan=False
    json.dumps(report, allow_nan=False)


# ---------------------------------------------------------------------------
# 3b. Phase 8A / 8B versioned numerical parity criteria, Grad-CAM fidelity & blocking
# ---------------------------------------------------------------------------


def _make_base_fmap(batch: int = 1, channels: int = 352, value: float = 10.0) -> np.ndarray:
    rng = np.random.default_rng(123)
    arr = rng.normal(loc=value, scale=1.0, size=(batch, channels, 7, 7)).astype(np.float32)
    return arr


def test_phase8a_logit_failure_above_1e4():
    ref_l = np.array([[0.25]], dtype=np.float32)
    ort_l = np.array([[0.25 + 0.00011628866195678711]], dtype=np.float32)  # Historical Kaggle index 3044 error
    ref_f = _make_base_fmap(1, 448, value=100.0)
    ort_f = ref_f.copy()
    res = q._evaluate_parity_batch_f64(ref_l, ort_l, ref_f, ort_f, expected_feat_channels=448)
    assert res["original_strict_passed"] is False
    assert res["phase8a_passed"] is False
    assert "logit_abs_err" in res["phase8a_failed_criteria"]
    assert res["phase8b_passed"] is True  # <= 5e-4 logit and prob error <= 1e-4
    assert res["logit_max_abs_err"] > 1e-4


def test_phase8a_feature_abs_err_failure_above_0_01():
    ref_l = np.array([[0.1]], dtype=np.float32)
    ort_l = ref_l.copy()
    ref_f = np.full((1, 448, 7, 7), 1000.0, dtype=np.float32)
    ort_f = ref_f.copy()
    ort_f[0, 0, 0, 0] += np.float32(0.015)  # > 0.01 (fails Phase 8A), <= 0.02 (passes Phase 8B)
    res = q._evaluate_parity_batch_f64(ref_l, ort_l, ref_f, ort_f, expected_feat_channels=448)
    assert res["original_strict_passed"] is False
    assert res["phase8a_passed"] is False
    assert "feat_map_abs_err" in res["phase8a_failed_criteria"]
    assert res["phase8b_passed"] is True
    assert res["feat_map_min_cosine_similarity"] >= 0.99999
    assert res["feat_map_max_relative_l2_error"] <= 1e-4


def test_phase8b_distinguishes_all_three_policies():
    # Historical-like error magnitude: logit=3.83e-4, feat=0.0125, high cos, low rel L2, low prob err
    ref_l = np.array([[2.0]], dtype=np.float32)
    ort_l = np.array([[2.0 + 0.000383]], dtype=np.float32)
    ref_f = np.full((1, 448, 7, 7), 1000.0, dtype=np.float32)
    ort_f = ref_f.copy()
    ort_f[0, 0, 0, 0] += np.float32(0.0124893188476562)
    res = q._evaluate_parity_batch_f64(
        ref_l, ort_l, ref_f, ort_f, expected_feat_channels=448, calibrated_threshold=0.74
    )
    assert res["original_strict_passed"] is False
    assert res["phase8a_passed"] is False
    assert res["phase8b_passed"] is True
    assert res["active_policy_version"] == "phase8b_v1"
    assert res["active_policy_passed"] is True
    assert res["revised_passed"] is True
    assert res["prob_abs_err"] <= 1e-4
    json.dumps(res, allow_nan=False)


def test_phase8b_logit_failure_above_5e4():
    ref_l = np.array([[2.0]], dtype=np.float32)
    ort_l = np.array([[2.0 + 5.5e-4]], dtype=np.float32)
    ref_f = np.full((1, 448, 7, 7), 10.0, dtype=np.float32)
    res = q._evaluate_parity_batch_f64(ref_l, ort_l, ref_f, ref_f.copy(), expected_feat_channels=448)
    assert res["original_strict_passed"] is False
    assert res["phase8a_passed"] is False
    assert res["phase8b_passed"] is False
    assert "logit_abs_err" in res["phase8b_failed_criteria"]


def test_phase8b_feature_abs_err_failure_above_0_02():
    ref_l = np.array([[0.1]], dtype=np.float32)
    ref_f = np.full((1, 448, 7, 7), 1000.0, dtype=np.float32)
    ort_f = ref_f.copy()
    ort_f[0, 0, 0, 0] += np.float32(0.025)
    res = q._evaluate_parity_batch_f64(ref_l, ref_l.copy(), ref_f, ort_f, expected_feat_channels=448)
    assert res["phase8a_passed"] is False
    assert res["phase8b_passed"] is False
    assert "feat_map_abs_err" in res["phase8b_failed_criteria"]
    assert res["feat_map_min_cosine_similarity"] >= 0.99999
    assert res["feat_map_max_relative_l2_error"] <= 1e-4


def test_phase8b_probability_error_failure_above_1e4():
    # Near logit 0.0, sigmoid'(0) = 0.25, so logit delta 4.5e-4 <= 5e-4 gives prob delta ~1.125e-4 > 1e-4
    ref_l = np.array([[0.0]], dtype=np.float32)
    ort_l = np.array([[4.5e-4]], dtype=np.float32)
    ref_f = np.full((1, 448, 7, 7), 10.0, dtype=np.float32)
    res = q._evaluate_parity_batch_f64(ref_l, ort_l, ref_f, ref_f.copy(), expected_feat_channels=448)
    assert res["logit_max_abs_err"] <= 5e-4
    assert res["prob_abs_err"] > 1e-4
    assert res["phase8b_passed"] is False
    assert "prob_abs_err" in res["phase8b_failed_criteria"]


def test_phase8b_verdict_disagreement_fails():
    # Straddle calibrated Flip-TTA threshold 0.74 with tiny logit delta (prob delta << 1e-4)
    thr = 0.74
    boundary_logit = float(np.log(thr / (1.0 - thr)))
    ref_l = np.array([[boundary_logit - 1e-5]], dtype=np.float32)
    ort_l = np.array([[boundary_logit + 1e-5]], dtype=np.float32)
    ref_f = np.full((1, 448, 7, 7), 10.0, dtype=np.float32)
    res = q._evaluate_parity_batch_f64(
        ref_l, ort_l, ref_f, ref_f.copy(), expected_feat_channels=448, calibrated_threshold=thr
    )
    assert res["logit_max_abs_err"] <= 5e-4
    assert res["prob_abs_err"] <= 1e-4
    assert res["case_classification_disagreement_calibrated"] is True
    assert res["phase8b_passed"] is False
    assert "verdict_disagreement" in res["phase8b_failed_criteria"]


def test_phase8b_flip_tta_uses_mean_of_sigmoids_not_sigmoid_of_mean():
    # For asymmetric logits [-2.0, +4.0], mean(sigmoid) != sigmoid(mean)
    ref_l = np.array([[-2.0], [4.0]], dtype=np.float32)
    ref_f = np.full((2, 448, 7, 7), 10.0, dtype=np.float32)
    res = q._evaluate_parity_batch_f64(
        ref_l, ref_l.copy(), ref_f, ref_f.copy(), is_flip_tta=True, expected_feat_channels=448
    )
    expected_mean_sig = float(np.mean(inf.stable_sigmoid(ref_l.ravel())))
    wrong_sig_mean = float(inf.stable_sigmoid(np.mean(ref_l)))
    assert abs(expected_mean_sig - wrong_sig_mean) > 0.1
    assert np.isclose(res["ref_probability"], expected_mean_sig, atol=1e-12)
    assert res["phase8b_passed"] is True


def test_phase8b_fp32_auc_delta_gate_exact_boundary():
    # 200 negatives, 200 positives -> 40,000 pairs.
    # Inverting exactly 4 pairs -> delta = 4 / 40,000 = 0.0001 = 0.01 percentage points exactly -> MUST FAIL strict < 0.01 pp
    n_half = 200
    y = [0] * n_half + [1] * n_half
    pt_probs = [0.1] * n_half + [0.9] * n_half
    # One negative exceeds 4 positives (0.9 > 0.85 > 0.80) -> exactly 4 inversions -> delta = 0.01 pp
    ort_boundary = [0.1] * (n_half - 1) + [0.85] + [0.80] * 4 + [0.9] * (n_half - 4)
    res_fail = q._compute_fp32_auc_metrics(y, pt_probs, ort_boundary, max_delta_pct=0.01)
    assert res_fail["auc_delta_pct"] == pytest.approx(0.01)
    assert res_fail["passed"] is False

    # 3 inversions -> delta = 0.0075 pp < 0.01 pp -> PASS
    ort_pass = [0.1] * (n_half - 1) + [0.85] + [0.80] * 3 + [0.9] * (n_half - 3)
    res_pass = q._compute_fp32_auc_metrics(y, pt_probs, ort_pass, max_delta_pct=0.01)
    assert res_pass["auc_delta_pct"] < 0.01
    assert res_pass["passed"] is True


def test_phase8b_invalid_dtype_and_shape_rejected():
    ref_l_bad_shape = np.array([0.1], dtype=np.float32)  # [1] instead of [1,1]
    ref_f = np.ones((1, 448, 7, 7), dtype=np.float32)
    res_shape = q._evaluate_parity_batch_f64(
        ref_l_bad_shape, ref_l_bad_shape.copy(), ref_f, ref_f.copy(), expected_feat_channels=448
    )
    assert res_shape["logit_shape_ok"] is False
    assert res_shape["phase8b_passed"] is False
    assert "shape_mismatch" in res_shape["phase8b_failed_criteria"]

    ref_l_int = np.array([[1]], dtype=np.int64)
    res_dtype = q._evaluate_parity_batch_f64(
        ref_l_int, ref_l_int.copy(), ref_f, ref_f.copy(), expected_feat_channels=448
    )
    assert res_dtype["logit_dtype_ok"] is False
    assert res_dtype["phase8b_passed"] is False
    assert "invalid_dtype" in res_dtype["phase8b_failed_criteria"]


def test_phase8a_feature_cosine_failure():
    ref_l = np.array([[0.0]], dtype=np.float32)
    ort_l = ref_l.copy()
    ref_f = np.zeros((1, 448, 7, 7), dtype=np.float32)
    ref_f[0, 0, 0, 0] = 1.0
    ort_f = np.zeros((1, 448, 7, 7), dtype=np.float32)
    ort_f[0, 0, 0, 0] = 1.0
    # Add orthogonal tiny component so abs err <= 0.01 but cosine < 0.99999 and rel L2 > 1e-4
    ort_f[0, 1, 0, 0] = 0.008
    res = q._evaluate_parity_batch_f64(ref_l, ort_l, ref_f, ort_f, expected_feat_channels=448)
    assert res["feat_map_max_abs_err"] <= 0.01
    assert res["feat_map_min_cosine_similarity"] < 0.99999
    assert res["phase8a_passed"] is False
    assert res["phase8b_passed"] is False
    assert "feat_map_cosine" in res["phase8b_failed_criteria"]


def test_phase8a_feature_relative_l2_failure():
    ref_l = np.array([[0.0]], dtype=np.float32)
    ort_l = ref_l.copy()
    # Parallel scaling preserves cosine == 1.0 and abs err <= 0.01, but violates rel L2 <= 1e-4
    ref_f = np.full((1, 448, 7, 7), 1.0, dtype=np.float32)
    ort_f = np.full((1, 448, 7, 7), 1.0005, dtype=np.float32)
    res = q._evaluate_parity_batch_f64(ref_l, ort_l, ref_f, ort_f, expected_feat_channels=448)
    assert res["feat_map_max_abs_err"] <= 0.01
    assert res["feat_map_min_cosine_similarity"] >= 0.99999
    assert res["feat_map_max_relative_l2_error"] > 1e-4
    assert res["phase8a_passed"] is False
    assert res["phase8b_passed"] is False
    assert "feat_map_rel_l2" in res["phase8b_failed_criteria"]


def test_phase8a_original_strict_fail_with_revised_pass():
    ref_l = np.array([[-0.5]], dtype=np.float32)
    ort_l = np.array([[-0.5 + 6.0e-5]], dtype=np.float32)  # <= 1e-4
    ref_f = np.full((1, 448, 7, 7), 5.0, dtype=np.float32)
    ort_f = ref_f.copy()
    ort_f[0, 0, 0, 0] += np.float32(0.00311279296875)  # > 1e-4 strict, <= 0.01 8A & <= 0.02 8B
    res = q._evaluate_parity_batch_f64(ref_l, ort_l, ref_f, ort_f, expected_feat_channels=448)
    assert res["original_strict_passed"] is False
    assert res["phase8a_passed"] is True
    assert res["phase8b_passed"] is True
    assert "feat_map_abs_err" in res["original_strict_failed_criteria"]
    assert res["phase8b_failed_criteria"] == []


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_phase8a_nonfinite_rejection_and_json_safety(bad_val):
    ref_l = np.array([[0.2]], dtype=np.float32)
    ort_l = np.array([[bad_val]], dtype=np.float32)
    ref_f = np.ones((1, 352, 7, 7), dtype=np.float32)
    ort_f = np.ones((1, 352, 7, 7), dtype=np.float32)
    res_l = q._evaluate_parity_batch_f64(ref_l, ort_l, ref_f, ort_f, expected_feat_channels=352)
    assert res_l["finite"] is False
    assert res_l["original_strict_passed"] is False
    assert res_l["revised_passed"] is False
    assert "nonfinite" in res_l["revised_failed_criteria"]
    # Must serialize strictly without NaN/Infinity
    json.dumps(res_l, allow_nan=False)

    ort_f_bad = ref_f.copy()
    ort_f_bad[0, 0, 0, 0] = bad_val
    res_f = q._evaluate_parity_batch_f64(ref_l, ref_l.copy(), ref_f, ort_f_bad, expected_feat_channels=352)
    assert res_f["finite"] is False
    assert res_f["revised_passed"] is False
    json.dumps(res_f, allow_nan=False)


def test_phase8a_zero_norm_handling():
    z = np.zeros((352, 7, 7), dtype=np.float32)
    nz = np.ones((352, 7, 7), dtype=np.float32) * 1e-3

    both_zero = q._vector_metrics_f64(z, z)
    assert both_zero["finite"] is True
    assert both_zero["zero_norm_case"] == "both_zero"
    assert both_zero["cosine_similarity"] == 1.0
    assert both_zero["relative_l2_error"] == 0.0
    json.dumps(both_zero, allow_nan=False)

    ref_zero = q._vector_metrics_f64(z, nz)
    assert ref_zero["zero_norm_case"] == "ref_zero_ort_nonzero"
    assert ref_zero["cosine_similarity"] is None
    assert ref_zero["relative_l2_error"] is None
    json.dumps(ref_zero, allow_nan=False)

    ort_zero = q._vector_metrics_f64(nz, z)
    assert ort_zero["zero_norm_case"] == "ref_nonzero_ort_zero"
    assert ort_zero["cosine_similarity"] is None
    assert ort_zero["relative_l2_error"] == pytest.approx(1.0)
    json.dumps(ort_zero, allow_nan=False)

    # Zero-norm mismatch must fail revised parity
    res = q._evaluate_parity_batch_f64(
        np.array([[0.0]], dtype=np.float32),
        np.array([[0.0]], dtype=np.float32),
        z[None],
        nz[None],
        expected_feat_channels=352,
    )
    assert res["revised_passed"] is False
    assert "feat_map_cosine" in res["revised_failed_criteria"]
    assert "feat_map_rel_l2" in res["revised_failed_criteria"]


def test_phase8a_per_view_failure_detection():
    # View 0 passes all criteria; view 1 (flipped) exceeds Phase 8A (1e-4) and Phase 8B (5e-4) logit tolerances
    ref_l = np.array([[0.1], [-0.2]], dtype=np.float32)
    ort_l = np.array([[0.1 + 1e-5], [-0.2 + 6e-4]], dtype=np.float32)
    ref_f = np.full((2, 448, 7, 7), 10.0, dtype=np.float32)
    ort_f = ref_f.copy()
    res = q._evaluate_parity_batch_f64(
        ref_l, ort_l, ref_f, ort_f, is_flip_tta=True, expected_feat_channels=448
    )
    assert res["per_view"][0]["phase8a_passed"] is True
    assert res["per_view"][0]["phase8b_passed"] is True
    assert res["per_view"][0]["view_label"] == "original"
    assert res["per_view"][1]["phase8a_passed"] is False
    assert res["per_view"][1]["phase8b_passed"] is False
    assert res["per_view"][1]["view_label"] == "flipped"
    assert "logit_abs_err" in res["per_view"][1]["phase8b_failed_criteria"]
    assert res["phase8b_passed"] is False


def test_phase8a_gradcam_fidelity_and_unflip_alignment():
    # Simple differentiable linear spatial tail so gradient is deterministic and non-trivial
    class _LinearTail(torch.nn.Module):
        def forward(self, x, fmap):
            # Weight left columns higher to test horizontal unflip alignment
            w = torch.linspace(2.0, 0.5, steps=7, device=fmap.device).view(1, 1, 1, 7)
            return (fmap * w).mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1), None

    tail = _LinearTail().eval()
    batch = np.zeros((2, 3, 224, 224), dtype=np.float32)
    ref_f = np.zeros((2, 448, 7, 7), dtype=np.float32)
    # Place asymmetric positive activation on left in view 0, and mirrored on right in view 1
    ref_f[0, :, :, :2] = 5.0
    ref_f[1, :, :, 5:] = 5.0
    ort_f_good = ref_f.copy()
    ort_f_good[0, 0, 0, 0] += np.float32(0.002)

    ref_l = np.array([[1.0], [1.0]], dtype=np.float32)
    res_good = q._evaluate_parity_batch_f64(
        ref_l, ref_l.copy(), ref_f, ort_f_good, batch_np=batch, tail=tail, is_flip_tta=True, expected_feat_channels=448
    )
    assert res_good["gradcam_passed"] is True
    assert res_good["gradcam"][0]["unflipped_second_view"] is True
    assert res_good["gradcam"][0]["target_class"] == "FAKE"
    assert res_good["gradcam_min_cosine_similarity"] >= 0.99

    # Corrupt spatial layout of ort_f -> Grad-CAM cosine drops below 0.99
    ort_f_bad = np.zeros_like(ref_f)
    ort_f_bad[0, :, :, 5:] = 5.0
    ort_f_bad[1, :, :, :2] = 5.0
    ref_cams = q._compute_spatial_gradcam_batch_f64(tail, batch, ref_f, target_fake=True)
    ort_cams = q._compute_spatial_gradcam_batch_f64(tail, batch, ort_f_bad, target_fake=True)
    ref_avg = (ref_cams[0] + ref_cams[1, :, ::-1]) / 2.0
    ort_avg = (ort_cams[0] + ort_cams[1, :, ::-1]) / 2.0
    cmp_bad = q._compare_gradcam_maps_f64(ref_avg, ort_avg, min_cosine=0.99)
    assert cmp_bad["passed"] is False
    assert cmp_bad["status"] == "cosine_below_threshold"
    assert cmp_bad["cosine_similarity"] < 0.99


def test_phase8a_gradcam_flat_heatmap_handling():
    flat = np.zeros((7, 7), dtype=np.float64)
    active = np.ones((7, 7), dtype=np.float64)

    one_sided = q._compare_gradcam_maps_f64(active, flat)
    assert one_sided["passed"] is False
    assert one_sided["one_sided_flat"] is True
    assert one_sided["both_flat"] is False
    assert one_sided["status"] == "one_sided_flat"
    json.dumps(one_sided, allow_nan=False)

    both_flat = q._compare_gradcam_maps_f64(flat, flat)
    assert both_flat["passed"] is False
    assert both_flat["both_flat"] is True
    assert both_flat["review_required"] is True
    assert both_flat["status"] == "both_flat_review_required"
    json.dumps(both_flat, allow_nan=False)


def test_phase8a_representative_selection_and_test_rejection(tmp_path):
    from src.training.evaluate import EvalRecord

    records = []
    idx = 0
    for comp in ("c23", "c40"):
        for label in (0, 1):
            for vid_i in range(25):
                records.append(
                    EvalRecord(
                        idx,
                        f"val/{comp}_{label}_{vid_i}.png",
                        tmp_path / f"val_{idx}.png",
                        label,
                        0 if comp == "c23" else 1,
                        "val",
                        f"v_{comp}_{label}_{vid_i}",
                        f"src_{comp}_{label}_{vid_i}",
                        0,
                        "",
                        comp,
                        "original" if label == 0 else "Deepfakes",
                        "ffpp",
                        "",
                    )
                )
                idx += 1
    # Explicit index outside normal sample count (e.g. simulate 3044)
    records.append(
        EvalRecord(3044, "val/c23_0_3044.png", tmp_path / "val_3044.png", 0, 0, "val", "v3044", "s3044", 0, "", "c23", "original", "ffpp", "")
    )

    sel = q.select_representative_parity_records(records, per_stratum=16, seed=42, explicit_indices=[3044])
    sel_indices = {r.index for r in sel}
    assert 3044 in sel_indices
    # Balanced strata: at least 16 in each of the 4 strata (plus 3044 if not already picked)
    for comp in ("c23", "c40"):
        for label in (0, 1):
            count = sum(1 for r in sel if r.compression == comp and r.label == label)
            assert count >= 16
            # Source-video diversity check
            vids = {r.source_video_id for r in sel if r.compression == comp and r.label == label}
            assert len(vids) == count

    # Deterministic repeatability
    sel2 = q.select_representative_parity_records(records, per_stratum=16, seed=42, explicit_indices=[3044])
    assert [r.index for r in sel] == [r.index for r in sel2]

    # Reject held-out test records
    test_rec = EvalRecord(0, "test/x.png", tmp_path / "x.png", 0, 0, "test", "t1", "t1", 0, "", "c23", "original", "ffpp", "")
    with pytest.raises(ValueError, match="split=='val'"):
        q.select_representative_parity_records([test_rec])


def test_phase8a_dual_output_validate_enforces_separate_criteria(tmp_path, monkeypatch):
    x = np.stack([np.zeros((3, 224, 224)), np.ones((3, 224, 224))]).astype("float32")
    y = np.array([0, 1])
    fp_path = tmp_path / "fp.onnx"
    q_path = tmp_path / "q.onnx"
    q_path.write_bytes(b"dual-output-fixture")

    class _DualSession:
        def __init__(self, logit_delta=0.0, fmap_delta=0.0):
            self.logit_delta = logit_delta
            self.fmap_delta = fmap_delta

        def run(self, _, feeds):
            t = feeds["rgb"]
            l = np.where(t[:, 0, 0, 0] > 0.5, 5.0, -5.0).astype(np.float32)[:, None] + np.float32(self.logit_delta)
            f = np.full((len(t), 448, 7, 7), 10.0, dtype=np.float32) + np.float32(self.fmap_delta)
            return [l, f]

    def _dual_model(t):
        l = torch.where(t[:, 0, 0, 0] > 0.5, torch.tensor(5.0), torch.tensor(-5.0))[:, None]
        f = torch.full((len(t), 448, 7, 7), 10.0, dtype=torch.float32)
        return l, f

    # Passes when logit <= 5e-4 and feat_map abs err 0.0005 (<= 0.02 & rel L2 5e-5 <= 1e-4)
    s_pass = _DualSession(logit_delta=2e-4, fmap_delta=5e-4)
    monkeypatch.setattr(q, "session", lambda p: s_pass)
    metrics = q.validate(_dual_model, fp_path, q_path, x, y)
    assert metrics["parity_policy_version"] == q.PHASE8B_POLICY_VERSION
    assert metrics["int8_auc"] == 1.0 and metrics["flip_int8_auc"] == 1.0

    # Fails when logit > 5e-4 (Phase 8B)
    s_bad_logit = _DualSession(logit_delta=6e-4, fmap_delta=0.0)
    monkeypatch.setattr(q, "session", lambda p: s_bad_logit)
    with pytest.raises(AssertionError, match="phase8b_v1"):
        q.validate(_dual_model, fp_path, q_path, x, y)

    # Fails when feat_map violates Phase 8B criteria (0.025 > 0.02)
    s_bad_feat = _DualSession(logit_delta=0.0, fmap_delta=0.025)
    monkeypatch.setattr(q, "session", lambda p: s_bad_feat)
    with pytest.raises(AssertionError, match="Dual-output FP32 parity failed"):
        q.validate(_dual_model, fp_path, q_path, x, y)


def test_phase8a_revised_parity_failure_blocks_quantization(b2_shallow_bundle, tmp_path, monkeypatch):
    out_dir = tmp_path / "blocked_out"
    called = {"quantized": False}

    def _fail_parity(*args, **kwargs):
        return {
            "policy_version": q.PHASE8B_POLICY_VERSION,
            "active_policy_version": q.PHASE8B_POLICY_VERSION,
            "original_strict_parity_passed": False,
            "phase8a_parity_passed": False,
            "phase8b_parity_passed": False,
            "active_policy_passed": False,
            "revised_parity_passed": False,
            "passed": False,
            "phase8b_failed_count": 1,
            "revised_failed_count": 1,
            "phase8b_failed_validation_indices": [3044],
            "failed_validation_indices": [3044],
            "gradcam_review_required_count": 0,
            "cases": {},
        }

    def _spy_quantize(*args, **kwargs):
        called["quantized"] = True
        raise AssertionError("quantize_candidate must not be called when active parity fails")

    monkeypatch.setattr(q, "check_fp32_parity", _fail_parity)
    monkeypatch.setattr(q, "quantize_candidate", _spy_quantize)

    args = q.parse_args(
        [
            "--checkpoint",
            str(b2_shallow_bundle["ckpt"]),
            "--metadata_path",
            str(b2_shallow_bundle["ckpt_meta"]),
            "--out_dir",
            str(out_dir),
            "--export_only",
        ]
    )
    with pytest.raises(RuntimeError, match="blocking quantization"):
        q.run_pipeline(args)

    assert called["quantized"] is False
    assert (out_dir / "fp32_parity_report.json").is_file()
    saved = json.loads((out_dir / "fp32_parity_report.json").read_text(encoding="utf-8"))
    assert saved["original_strict_parity_passed"] is False
    assert saved["phase8a_parity_passed"] is False
    assert saved["phase8b_parity_passed"] is False
    assert saved["active_policy_passed"] is False
    assert saved["failed_validation_indices"] == [3044]
    assert not (out_dir / "mevit_int8.onnx").exists()
    assert not (out_dir / "validated.json").exists()
    assert not (out_dir / "bundle").exists()


def test_phase8b_full_fp32_fidelity_and_diagnostic_isolation(b2_shallow_bundle, tmp_path):
    # Create synthetic FF++ validation manifest (4 records across c23/c40, REAL/FAKE)
    data_dir = tmp_path / "ffpp_val"
    rows = []
    for i, (comp, label) in enumerate((("c23", 0), ("c23", 1), ("c40", 0), ("c40", 1))):
        rel = f"val/{i}_{comp}_{label}.png"
        _write_rgb_png(data_dir / rel, _make_sample_crop(200 + i))
        rows.append(
            {
                "image_path": rel,
                "label": label,
                "domain_id": 0 if comp == "c23" else 1,
                "split": "val",
                "video_id": f"{100 + i:03d}",
                "source_video_id": f"{100 + i:03d}",
                "frame_index": 0,
                "pair_id": f"p{i}",
                "compression": comp,
                "manipulation_method": "original" if label == 0 else "Deepfakes",
                "source": "ffpp",
            }
        )
    csv_path = data_dir / "manifest.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ckpt_sha = sha256_file(b2_shallow_bundle["ckpt"])
    manifest_sha = sha256_file(csv_path)
    cal_path = tmp_path / "calibrated_threshold.json"
    cal_path.write_text(json.dumps(_build_phase7_calibration(ckpt_sha, manifest_sha)), encoding="utf-8")

    # --parity_only --full_fp32_fidelity writes both JSON and CSV, stays diagnostic, never emits validated.json
    out_dir = tmp_path / "fidelity_out"
    args = q.parse_args(
        [
            "--checkpoint",
            str(b2_shallow_bundle["ckpt"]),
            "--metadata_path",
            str(b2_shallow_bundle["ckpt_meta"]),
            "--val_csv",
            str(csv_path),
            "--calibrated_json",
            str(cal_path),
            "--out_dir",
            str(out_dir),
            "--parity_only",
            "--full_fp32_fidelity",
            "--parity_indices",
            "0,3",
        ]
    )
    res = q.run_pipeline(args)
    assert res["mode"] == "parity_only"
    assert res["diagnostic"] is True
    assert res["production_approved"] is False
    assert (out_dir / "fp32_parity_report.json").is_file()
    assert (out_dir / "fp32_full_fidelity.json").is_file()
    assert (out_dir / "fp32_full_fidelity.csv").is_file()
    assert not (out_dir / "mevit_int8.onnx").exists()
    assert not (out_dir / "validated.json").exists()
    assert not (out_dir / "bundle").exists()

    fid = json.loads((out_dir / "fp32_full_fidelity.json").read_text(encoding="utf-8"))
    assert fid["active_policy_version"] == "phase8b_v1"
    assert fid["total_frames"] == 4
    assert fid["total_comparisons"] == 8
    assert fid["matches_expected_full_val_count"] is False  # 4 != 3518
    assert "c23" in fid["per_compression"] and "c40" in fid["per_compression"]
    assert fid["calibration_identity"]["single_pass_image"] == 0.88
    assert fid["calibration_identity"]["flip_tta_image"] == 0.74
    assert fid["calibration_identity"]["low_fpr_image_threshold"] is None
    assert fid["calibration_identity"]["low_fpr_video_threshold"] == 0.79
    assert "policy_selection_disclosure" in fid
    # Strict JSON check
    json.dumps(fid, allow_nan=False)

    # Full fidelity must reject held-out test records
    from src.training.evaluate import EvalRecord

    test_rec = EvalRecord(0, "t.png", tmp_path / "t.png", 0, 0, "test", "t1", "t1", 0, "", "c23", "original", "ffpp", "")
    with pytest.raises(ValueError, match="split=='val'"):
        q.evaluate_full_fp32_fidelity(
            b2_shallow_bundle["model"],
            b2_shallow_bundle["fp"],
            [test_rec],
            q.load_and_verify_calibration(cal_path, checkpoint_sha256=ckpt_sha, manifest_sha256=manifest_sha),
        )


def test_phase8b_reproduce_all_33_historical_indices():
    raw = (
        "361,418,572,584,585,588,780,781,907,978,1004,1067,1262,1347,1459,1467,"
        "1675,1822,1977,2105,2435,2539,2551,2587,2717,2823,2888,3044,3097,3228,"
        "3343,3430,3505"
    )
    parsed = q._parse_parity_indices(raw)
    assert len(parsed) == 33
    assert parsed[0] == 361 and 3044 in parsed and parsed[-1] == 3505


# ---------------------------------------------------------------------------
# 4. Quantization candidates & honest operator coverage
# ---------------------------------------------------------------------------


def test_quantization_candidates_and_operator_counts(b2_shallow_bundle, tmp_path):
    lin_cov = b2_shallow_bundle["lin_info"]["operator_coverage"]
    conv_cov = b2_shallow_bundle["conv_info"]["operator_coverage"]
    assert lin_cov["quantized_nodes"] > 0 and lin_cov["conv_quantized"] == 0
    assert conv_cov["conv_quantized"] > 0
    assert conv_cov["is_fully_int8"] is False  # Honest partial quantization reporting
    assert b2_shallow_bundle["conv_info"]["int8_bytes"] < b2_shallow_bundle["lin_info"]["int8_bytes"]

    # Static QDQ requires training-only calibration samples
    with pytest.raises(ValueError, match="training-only"):
        q.quantize_candidate(b2_shallow_bundle["fp"], tmp_path / "bad_qdq.onnx", "static_qdq", input_name="input_rgb")

    # Reject overwriting FP32 onto itself
    with pytest.raises(ValueError, match="overwrite FP32"):
        q.quantize_candidate(b2_shallow_bundle["fp"], b2_shallow_bundle["fp"], "dynamic_conv")

    # Static QDQ succeeds when given training-only calibration tensors
    qdq_path = tmp_path / "mevit_qdq.onnx"
    samples = [np.random.default_rng(i).random((1, 3, 224, 224), dtype=np.float32) for i in range(2)]
    qdq_info = q.quantize_candidate(
        b2_shallow_bundle["fp"], qdq_path, "static_qdq", input_name="input_rgb", calibration_samples=samples
    )
    assert qdq_info["operator_coverage"]["quantized_nodes"] > 0

    # Reject non-train records for static calibration selector
    from src.training.evaluate import EvalRecord

    bad_rec = EvalRecord(0, "a.png", tmp_path / "a.png", 0, 0, "val", "001", "001", 0, "", "c23", "original", "ffpp", "")
    with pytest.raises(ValueError, match="split=='train'"):
        q._select_training_calibration_samples([bad_rec])


# ---------------------------------------------------------------------------
# 5. AUC gate (including exact 1.0 pp boundary rejection)
# ---------------------------------------------------------------------------


def test_auc_gate_accepts_and_rejects_exact_boundary(tmp_path, monkeypatch):
    # Construct 100 positives + 100 negatives where FP32 AUC=1.0 and INT8 swaps enough pairs to get AUC=0.99 exactly
    n_half = 100
    y = np.array([0] * n_half + [1] * n_half)
    x = np.stack([np.zeros((3, 224, 224), np.float32) if label == 0 else np.ones((3, 224, 224), np.float32) for label in y])
    fp_path = tmp_path / "fp.onnx"
    q_path = tmp_path / "q.onnx"
    q_path.write_bytes(b"int8-bytes")

    # Track call index per session
    class _SeqSession:
        def __init__(self, scores):
            self.scores = scores
            self.idx = 0

        def run(self, _, feeds):
            b = len(feeds["rgb"])
            val = self.scores[self.idx]
            self.idx += 1
            return [np.full((b, 1), val, dtype=np.float32)]

    # With 100 neg and 100 pos, there are 10,000 pairs. Swapping scores so exactly 100 pairs are inverted -> AUC = 0.99 (delta = 1.0 pp)
    fp_scores = [-5.0] * n_half + [5.0] * n_half
    # All negatives score 0.0 except last negative scores 10.0 (100 inversions: 1 neg > all 100 pos -> delta = 100/10000 = 0.01 exactly!)
    q_scores_boundary = [0.0] * (n_half - 1) + [10.0] + [5.0] * n_half
    # Pass case: 1 neg ties/exceeds only 50 pos? Even simpler: 0 inversions -> delta = 0.0
    q_scores_pass = [-4.9] * n_half + [4.9] * n_half

    def _ref_model(t):
        return [torch.where(t[:, 0, 0, 0] > 0.5, torch.tensor(5.0), torch.tensor(-5.0))[:, None]]

    # Exact 1.0 pp boundary MUST be rejected (strict < 1.0 pp)
    monkeypatch.setattr(q, "session", lambda p: _SeqSession(q_scores_boundary * 2) if p == q_path else _SeqSession(fp_scores * 2))
    with pytest.raises(ValueError, match="AUC gate failed"):
        q.validate(_ref_model, fp_path, q_path, x, y)

    # Pass case (< 1.0 pp)
    monkeypatch.setattr(q, "session", lambda p: _SeqSession(q_scores_pass * 2) if p == q_path else _SeqSession(fp_scores * 2))
    res = q.validate(_ref_model, fp_path, q_path, x, y)
    assert res["fp32_auc"] == 1.0 and res["int8_auc"] == 1.0 and res["auc_delta_pct"] == 0.0


# ---------------------------------------------------------------------------
# 6. Calibration preservation, diagnostic vs production, stale receipt
# ---------------------------------------------------------------------------


def test_calibration_preservation_and_stale_receipt(tmp_path):
    ckpt_sha = "a" * 64
    manifest_sha = "b" * 64
    cal = _build_phase7_calibration(ckpt_sha, manifest_sha, tta_enabled=True)
    cal_path = tmp_path / "calibrated_threshold.json"
    cal_path.write_text(json.dumps(cal), encoding="utf-8")

    loaded = q.load_and_verify_calibration(cal_path, checkpoint_sha256=ckpt_sha, manifest_sha256=manifest_sha)
    assert loaded["single_pass_image"] == 0.88
    assert loaded["single_pass_video"] == 0.48
    assert loaded["flip_tta_image"] == 0.74
    assert loaded["flip_tta_video"] == 0.58
    assert loaded["tta_enabled"] is True
    assert loaded["low_fpr_image_threshold"] is None
    assert loaded["low_fpr_video_threshold"] == 0.79

    # Reject mismatched checkpoint or manifest hash
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        q.load_and_verify_calibration(cal_path, checkpoint_sha256="c" * 64, manifest_sha256=manifest_sha)
    with pytest.raises(ValueError, match="manifest_sha256"):
        q.load_and_verify_calibration(cal_path, checkpoint_sha256=ckpt_sha, manifest_sha256="d" * 64)

    # Stale validation receipt rejection via --verify_only
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    q_file = out_dir / "mevit_int8.onnx"
    q_file.write_bytes(b"modified-bytes")
    (out_dir / "validated.json").write_text(json.dumps({"sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        q.run_pipeline(q.parse_args(["--verify_only", "--out_dir", str(out_dir)]))


def test_diagnostic_run_never_writes_production_receipt(b2_shallow_bundle, tmp_path):
    # Create tiny synthetic manifest with train/val/test (val has 2 real + 2 fake across c23/c40)
    data_dir = tmp_path / "data"
    rows = []
    for split, vids in (("train", ("001", "002")), ("val", ("003", "004")), ("test", ("005", "006"))):
        for i, vid in enumerate(vids):
            label = i % 2
            for dom, comp in ((0, "c23"), (1, "c40")):
                rel = f"{split}/{vid}_{comp}.png"
                _write_rgb_png(data_dir / rel, _make_sample_crop(hash((split, vid, dom)) % 1000))
                rows.append(
                    {
                        "image_path": rel,
                        "label": label,
                        "domain_id": dom,
                        "split": split,
                        "video_id": vid,
                        "source_video_id": vid,
                        "frame_index": 0,
                        "pair_id": f"{vid}_0",
                        "compression": comp,
                        "manipulation_method": "original" if label == 0 else "Deepfakes",
                        "source": "ffpp",
                    }
                )
    csv_path = data_dir / "manifest.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ckpt_sha = sha256_file(b2_shallow_bundle["ckpt"])
    manifest_sha = sha256_file(csv_path)
    cal_path = tmp_path / "calibrated_threshold.json"
    cal_path.write_text(json.dumps(_build_phase7_calibration(ckpt_sha, manifest_sha)), encoding="utf-8")

    # Even if synthetic weights fail the 1pp AUC gate, diagnostic mode must NEVER leave validated.json behind
    out_dir = tmp_path / "diag_out"
    args = q.parse_args(
        [
            "--checkpoint",
            str(b2_shallow_bundle["ckpt"]),
            "--metadata_path",
            str(b2_shallow_bundle["ckpt_meta"]),
            "--val_csv",
            str(csv_path),
            "--calibrated_json",
            str(cal_path),
            "--out_dir",
            str(out_dir),
            "--quantization_mode",
            "dynamic_conv",
            "--diagnostic",
            "--max_val_samples",
            "4",
        ]
    )
    try:
        q.run_pipeline(args)
    except RuntimeError:
        pass
    assert not (out_dir / "validated.json").exists()
    assert not (out_dir / "bundle").exists()


# ---------------------------------------------------------------------------
# 7. Pure-CPU inference engine & stable sigmoid & video aggregation
# ---------------------------------------------------------------------------


def test_stable_sigmoid_extreme_and_nonfinite_inputs():
    out = inf.stable_sigmoid(np.array([-1e9, -1000.0, -20.0, 0.0, 20.0, 1000.0, 1e9]))
    assert np.isfinite(out).all()
    assert out[0] == 0.0 and out[1] == 0.0 and out[3] == 0.5 and out[-2] == 1.0 and out[-1] == 1.0
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="Nonfinite"):
            inf.stable_sigmoid(bad)


def test_onnx_engine_crop_tta_video_and_validation(b2_shallow_bundle, tmp_path):
    q_path = b2_shallow_bundle["q_conv"]
    cal_path = tmp_path / "calibrated_threshold.json"
    cal_path.write_text(json.dumps(_build_phase7_calibration("a" * 64, "b" * 64)), encoding="utf-8")
    meta_path = tmp_path / "model_bundle_meta.json"
    meta_path.write_text(json.dumps(_make_bundle_meta(q_path, cal_path, input_name="input_rgb")), encoding="utf-8")

    with inf.ONNXDeepfakeEngine(q_path, meta_path=meta_path, intra_threads=4) as engine:
        assert engine.input_name == "input_rgb"
        assert engine.session.get_providers() == ["CPUExecutionProvider"]

        crop = _make_sample_crop(77)
        # Single-pass uses 0.88 image threshold
        r_sp = engine.predict_crop(crop, use_tta=False)
        assert r_sp["threshold_used"] == 0.88
        assert r_sp["tta_enabled"] is False
        assert r_sp["feat_map"].shape == (1, 352, 7, 7)
        assert r_sp["feature_maps"].shape == (1, 352, 7, 7)
        assert r_sp["verdict"] in ("REAL", "FAKE")
        assert 0.0 <= r_sp["fake_probability"] <= 1.0

        # Flip-TTA uses 0.74 image threshold and preserves both views' feature maps
        r_tta = engine.predict_crop(crop, use_tta=True)
        assert r_tta["threshold_used"] == 0.74
        assert r_tta["tta_enabled"] is True
        assert r_tta["feature_maps"].shape == (2, 352, 7, 7)
        assert r_tta["feat_map"].shape == (1, 352, 7, 7)

        # Video aggregation uses video threshold (0.48 single, 0.58 TTA) and mean probability
        r_vid = engine.predict_video_crops([crop, _make_sample_crop(78)], use_tta=False)
        assert r_vid["status"] == "ok"
        assert r_vid["threshold_used"] == 0.48
        assert np.isclose(r_vid["fake_probability"], np.mean(r_vid["frame_probabilities"]))

        r_vid_tta = engine.predict_video_crops([crop], use_tta=True)
        assert r_vid_tta["threshold_used"] == 0.58

        # No-face handling
        r_empty = engine.predict_video_crops([], use_tta=True)
        assert r_empty["status"] == "no_face" and r_empty["verdict"] is None and r_empty["fake_probability"] is None

        # RGB shape / dtype validation
        with pytest.raises(ValueError):
            engine.predict_crop(np.zeros((100, 100, 3), dtype=np.uint8))
        with pytest.raises(ValueError):
            engine.predict_crop(np.zeros((224, 224, 3), dtype=np.float32))

    # Engine refuses silent 0.50 fallback when unbundled and no threshold supplied
    with inf.ONNXDeepfakeEngine(q_path, meta_path=None) as bare_engine:
        with pytest.raises(ValueError, match="silent 0.50"):
            bare_engine.predict_crop(_make_sample_crop(1))

    # Reject malformed metadata & wrong model hash
    bad_meta = tmp_path / "bad_meta.json"
    bad_meta.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed"):
        inf.ONNXDeepfakeEngine(q_path, meta_path=bad_meta)

    wrong_hash = _make_bundle_meta(q_path, cal_path)
    wrong_hash["artifacts"]["int8_onnx_sha256"] = "f" * 64
    wrong_meta = tmp_path / "wrong_hash.json"
    wrong_meta.write_text(json.dumps(wrong_hash), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        inf.ONNXDeepfakeEngine(q_path, meta_path=wrong_meta)

    with pytest.raises(FileNotFoundError):
        inf.ONNXDeepfakeEngine(q_path, meta_path=tmp_path / "does_not_exist.json")


def test_video_aggregation_uses_mean_not_majority_vote(monkeypatch, b2_shallow_bundle):
    # Frame probs: [0.99, 0.45, 0.45] -> mean = 0.63 >= 0.58 => FAKE (majority vote at 0.58 would say REAL!)
    q_path = b2_shallow_bundle["q_conv"]
    probs_seq = iter([0.99, 0.45, 0.45])
    with inf.ONNXDeepfakeEngine(q_path, meta_path=None) as engine:
        def _fake_run(batch):
            p = next(probs_seq)
            logit = float(np.log(p / (1.0 - p)))
            return (
                np.full((batch.shape[0], 1), logit, dtype=np.float32),
                np.zeros((batch.shape[0], 352, 7, 7), dtype=np.float32),
                1.0,
            )

        monkeypatch.setattr(engine, "_run_batch", _fake_run)
        out = engine.predict_video_crops([_make_sample_crop(i) for i in range(3)], use_tta=False, threshold=0.58)
        assert out["verdict"] == "FAKE"
        assert np.isclose(out["fake_probability"], np.mean([0.99, 0.45, 0.45]), atol=1e-5)


# ---------------------------------------------------------------------------
# 8. Full-depth vit_depth=6 Grad-CAM tail reconstruction & TTA alignment
# ---------------------------------------------------------------------------


def test_full_depth_gradcam_tail_reconstruction_and_tta(b2_full_depth_bundle):
    m = b2_full_depth_bundle["model"]
    q_path = b2_full_depth_bundle["q"]
    tail_path = b2_full_depth_bundle["tail"]

    metrics = q.verify_gradcam_tail(m, tail_path, q_path, seed=7)
    assert metrics["passed"] is True
    for key in ("batch_1", "batch_2"):
        assert metrics["batches"][key]["max_logit_abs_diff"] < 0.1
        assert metrics["batches"][key]["min_gradient_cosine_similarity"] > 0.95

    # End-to-end Grad-CAM with legacy rgb input + Flip-TTA feature preservation
    tail = load_tail(tail_path.read_bytes(), q_path.read_bytes())
    crop = _make_sample_crop(99)
    with inf.ONNXDeepfakeEngine(q_path, meta_path=None) as engine:
        assert engine.input_name == "rgb"
        res = engine.predict_crop(crop, use_tta=True, threshold=0.74)
        from src.data.augmentations import preprocess_tta_pair_for_onnx

        batch = preprocess_tta_pair_for_onnx(crop)
        cam_img = gradcam(crop, batch, res["feature_maps"], tail, res["verdict"] == "FAKE")
        assert cam_img.shape == (224, 224, 3) and cam_img.dtype == np.uint8
    del tail
    gc.collect()


# ---------------------------------------------------------------------------
# 9. Standalone CPU benchmark & strict JSON serialization
# ---------------------------------------------------------------------------


def test_benchmark_warmup_exclusion_and_strict_json(b2_shallow_bundle, tmp_path):
    args = bm.parse_args(
        [
            "--fp32_onnx",
            str(b2_shallow_bundle["fp"]),
            "--int8_onnx",
            str(b2_shallow_bundle["q_conv"]),
            "--out_dir",
            str(tmp_path / "bm"),
            "--warmup_runs",
            "2",
            "--benchmark_runs",
            "3",
            "--intra_threads",
            "4",
            "--inter_threads",
            "1",
        ]
    )
    report = bm.run_benchmark(args)
    assert report["target_laptop_certified"] is False
    assert len(report["results"]) == 4  # FP32/INT8 x (single_pass, flip_tta)
    assert all(r["warmup_runs"] == 2 and r["timed_runs"] == 3 for r in report["results"])
    assert (tmp_path / "bm/cpu_benchmark.json").is_file()
    assert (tmp_path / "bm/cpu_benchmark.csv").is_file()

    # Strict JSON rejects NaN/Inf
    with pytest.raises(ValueError, match="Nonfinite"):
        bm._strict_json({"bad": float("nan")})
    with pytest.raises(ValueError, match="finite"):
        bm.summarize_timings([1.0, float("inf")], batch_size=1)


# ---------------------------------------------------------------------------
# 10. Fresh-process Torch-free imports & cross-env Streamlit check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module_name", ["src.export.onnx_inference", "src.export.benchmark_cpu"])
def test_fresh_process_zero_torch_imports(module_name):
    code = (
        f"import importlib, sys; "
        f"importlib.import_module('{module_name}'); "
        f"bad = [m for m in {FORBIDDEN_RUNTIME_IMPORTS!r} if m in sys.modules or any(k.startswith(m + '.') for k in sys.modules)]; "
        f"assert not bad, f'Forbidden runtime imports loaded: {{bad}}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{module_name} imported forbidden packages:\n{proc.stderr}\n{proc.stdout}"


def test_streamlit_compatibility_in_venv():
    venv_py = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    if not venv_py.is_file():
        pytest.skip(".venv not present on this host")
    basetemp = Path(os.environ.get("MEVIT_SUB_BASETEMP", str(Path(os.environ.get("TEMP", ".")) / "mevit_pytest_tmp" / "st_compat")))
    if basetemp.exists():
        shutil.rmtree(basetemp, ignore_errors=True)
    proc = subprocess.run(
        [
            str(venv_py),
            "-m",
            "pytest",
            "tests/test_local.py",
            "-k",
            "test_ui",
            "-q",
            f"--basetemp={basetemp}",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    shutil.rmtree(basetemp, ignore_errors=True)
    assert proc.returncode == 0, f"Streamlit UI test failed in .venv:\n{proc.stdout}\n{proc.stderr}"
