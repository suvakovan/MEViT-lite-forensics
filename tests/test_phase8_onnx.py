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
        q.parse_args(["--checkpoint", str(ckpt), "--quantize_conv", "--quantization_mode", "dynamic_linear"])
    with pytest.raises(SystemExit):
        q.parse_args(["--checkpoint", str(tmp_path / "missing.pt")])
    with pytest.raises(SystemExit):
        q.parse_args([])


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
    assert report["passed"] is True
    assert report["atol"] == 1e-4 and report["rtol"] == 0.0
    assert {"random_batch_1", "random_batch_2", "zeros_batch_1", "constant_half_batch_1", "flip_tta_batch_2"}.issubset(
        report["cases"]
    )
    assert all(c["finite"] and c["passed"] for c in report["cases"].values())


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
