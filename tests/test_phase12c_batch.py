"""Phase 12C automated tests — single-call batch inference, micro-batching & fidelity."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.benchmark_batch_inference as bbatch
import src.export.onnx_inference as inf


def _make_mock_engine(logit_fn=None, *, thr_sp_vid=0.48, thr_tta_vid=0.58):
    """Build an ONNXDeepfakeEngine backed by a deterministic fake ORT session."""
    eng = object.__new__(inf.ONNXDeepfakeEngine)
    eng.input_name = "input_rgb"
    eng.output_names = ("logit", "feat_map")
    eng._logit_idx = 0
    eng._fmap_idx = 1
    eng.model_version = "mock_v1"
    eng.default_tta_enabled = False
    eng.thresholds = {
        "single_pass": {"image": 0.88, "video": thr_sp_vid, "low_fpr_image": None, "low_fpr_video": None},
        "flip_tta": {"image": 0.74, "video": thr_tta_vid, "low_fpr_image": None, "low_fpr_video": None},
        "tta_enabled": True,
    }
    captured: list[np.ndarray] = []

    def _run(output_names, feed):
        assert list(output_names) == ["logit", "feat_map"]
        x = feed["input_rgb"]
        captured.append(x.copy())
        b = x.shape[0]
        if logit_fn is not None:
            logits = np.asarray(logit_fn(x), dtype=np.float32).reshape(b, 1)
        else:
            # Deterministic logit proportional to mean pixel value of each frame
            logits = (x.mean(axis=(1, 2, 3), keepdims=False) * 2.0 - 1.0).astype(np.float32).reshape(b, 1)
        fmaps = np.zeros((b, 448, 7, 7), dtype=np.float32)
        for i in range(b):
            fmaps[i, :, :, :] = float(i + 1)
        return [logits, fmaps]

    sess = MagicMock()
    sess.run.side_effect = _run
    eng.session = sess
    return eng, sess, captured


# ---------------------------------------------------------------------------
# Input validation & batch size limits
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("use_tta", [False, True])
def test_valid_batch_sizes_and_single_session_call(n, use_tta):
    crops = bbatch.make_synthetic_crops(n, seed=10 + n)
    eng, sess, captured = _make_mock_engine()
    res = eng.predict_batch_crops(crops, use_tta=use_tta)
    assert sess.run.call_count == 1
    expected_b = n * (2 if use_tta else 1)
    assert captured[0].shape == (expected_b, 3, 224, 224)
    assert captured[0].dtype == np.float32
    assert captured[0].flags["C_CONTIGUOUS"]
    assert res["status"] == "ok"
    assert res["frame_count"] == n
    assert res["session_calls"] == 1
    assert res["tensor_batch_size"] == expected_b
    assert len(res["frame_probabilities"]) == n
    assert res["feature_maps"].shape == (2 if use_tta else 1, 448, 7, 7)
    assert res["feat_map"].shape == (1, 448, 7, 7)
    # Must ALWAYS use video threshold even when N == 1
    assert res["threshold_used"] == pytest.approx(0.58 if use_tta else 0.48)


def test_invalid_inputs_rejected():
    eng, _, _ = _make_mock_engine()
    good = np.zeros((224, 224, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="1 to 8"):
        eng.predict_batch_crops([])
    with pytest.raises(ValueError, match="1 to 8"):
        eng.predict_batch_crops([good] * 9)
    with pytest.raises(ValueError, match="uint8"):
        eng.predict_batch_crops([good.astype(np.float32)])
    with pytest.raises(ValueError, match="shape"):
        eng.predict_batch_crops([np.zeros((112, 112, 3), dtype=np.uint8)])
    with pytest.raises(ValueError, match="shape"):
        eng.predict_batch_crops([np.zeros((224, 224, 4), dtype=np.uint8)])
    with pytest.raises(ValueError, match="boolean"):
        eng.predict_batch_crops([good], use_tta="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ndarray"):
        eng.predict_batch_crops([[[0]]])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        eng.predict_batch_crops(good)  # type: ignore[arg-type]


def test_non_contiguous_input_accepted():
    eng, sess, captured = _make_mock_engine()
    crop = bbatch.make_synthetic_crops(1, seed=7)[0][:, ::-1, :]  # non-contiguous view
    assert not crop.flags["C_CONTIGUOUS"]
    res = eng.predict_batch_crops([crop], use_tta=True)
    assert sess.run.call_count == 1
    assert captured[0].flags["C_CONTIGUOUS"]
    assert res["frame_count"] == 1


# ---------------------------------------------------------------------------
# TTA ordering, horizontal flip, sigmoid aggregation & alignment
# ---------------------------------------------------------------------------

def test_paired_tta_ordering_and_horizontal_flip():
    c0 = np.zeros((224, 224, 3), dtype=np.uint8)
    c0[:, 0, 0] = 255  # bright stripe on left edge
    c1 = np.zeros((224, 224, 3), dtype=np.uint8)
    c1[:, 10, 1] = 200  # green stripe near left
    eng, _, captured = _make_mock_engine()
    eng.predict_batch_crops([c0, c1], use_tta=True)
    batch = captured[0]
    assert batch.shape == (4, 3, 224, 224)
    # Paired ordering: f0_orig, f0_flip, f1_orig, f1_flip
    assert batch[0, 0, 0, 0] == pytest.approx(1.0)
    assert batch[1, 0, 0, 223] == pytest.approx(1.0)
    assert np.allclose(batch[1], batch[0, :, :, ::-1])
    assert batch[2, 1, 0, 10] == pytest.approx(200.0 / 255.0)
    assert batch[3, 1, 0, 213] == pytest.approx(200.0 / 255.0)
    assert np.allclose(batch[3], batch[2, :, :, ::-1])


def test_sigmoid_before_tta_averaging_and_tie_breaking():
    # Logits chosen so mean(sigmoid(a), sigmoid(b)) != sigmoid(mean(a, b))
    # Frame 0: logits [-2.0, +4.0] -> mean sigmoid = 0.5*(0.11920 + 0.98201) = 0.55061
    # Frame 1: exact tie with Frame 0 -> must select index 0
    # Frame 2: lower [-3.0, -3.0]
    def _logits(x):
        return np.array([-2.0, 4.0, -2.0, 4.0, -3.0, -3.0], dtype=np.float32)

    eng, _, _ = _make_mock_engine(logit_fn=_logits)
    crops = bbatch.make_synthetic_crops(3, seed=99)
    res = eng.predict_batch_crops(crops, use_tta=True)
    expected_p0 = float((inf.stable_sigmoid(-2.0) + inf.stable_sigmoid(4.0)) / 2.0)
    wrong_logit_avg = float(inf.stable_sigmoid(1.0))
    assert res["frame_probabilities"][0] == pytest.approx(expected_p0, abs=1e-6)
    assert abs(res["frame_probabilities"][0] - wrong_logit_avg) > 0.1
    assert res["representative_index"] == 0  # first match on tie
    # Representative feature maps must belong to frame 0 (indices 0, 1 -> values 1.0, 2.0)
    assert float(res["feature_maps"][0, 0, 0, 0]) == pytest.approx(1.0)
    assert float(res["feature_maps"][1, 0, 0, 0]) == pytest.approx(2.0)


def test_highest_prob_selection_and_explicit_threshold_override():
    # Frame 2 highest
    def _logits(x):
        return np.array([-1.0, 0.0, 3.0, -2.0], dtype=np.float32)

    eng, _, _ = _make_mock_engine(logit_fn=_logits)
    res = eng.predict_batch_crops(bbatch.make_synthetic_crops(4, seed=5), use_tta=False, threshold=0.99)
    assert res["representative_index"] == 2
    assert res["evidence_selection_mode"] == "highest_prob"
    assert res["threshold_used"] == pytest.approx(0.99)
    assert res["verdict"] == "REAL"
    # Feature map belongs to frame 2 (value 3.0 in mock)
    assert float(res["feature_maps"][0, 0, 0, 0]) == pytest.approx(3.0)


def test_nonfinite_output_and_closed_session_rejected():
    eng, _, _ = _make_mock_engine(logit_fn=lambda x: np.array([np.nan], dtype=np.float32))
    with pytest.raises(ValueError, match="nonfinite"):
        eng.predict_batch_crops(bbatch.make_synthetic_crops(1, seed=1))

    eng_closed, _, _ = _make_mock_engine()
    eng_closed.session = None
    with pytest.raises(RuntimeError, match="closed"):
        eng_closed.predict_batch_crops(bbatch.make_synthetic_crops(1, seed=1))


def test_microbatch_equal_frame_weighting_and_global_index():
    # 5 crops with chunk_size=2 -> chunks [2, 2, 1]; equal per-frame weighting != mean of chunk means
    vals = np.array([-3.0, -3.0, -3.0, -3.0, 5.0], dtype=np.float32)
    idx_counter = {"pos": 0}

    def _logits(x):
        k = x.shape[0]
        out = vals[idx_counter["pos"] : idx_counter["pos"] + k]
        idx_counter["pos"] += k
        return out

    eng, sess, _ = _make_mock_engine(logit_fn=_logits)
    res = bbatch.run_microbatch_strategy(eng, bbatch.make_synthetic_crops(5, seed=3), chunk_size=2, use_tta=False)
    assert sess.run.call_count == 3
    assert res["session_calls"] == 3
    assert res["representative_index"] == 4
    expected_mean = float(np.mean(inf.stable_sigmoid(vals)))
    assert res["fake_probability"] == pytest.approx(expected_mean, abs=1e-6)


# ---------------------------------------------------------------------------
# Sequential compatibility & zero forbidden imports
# ---------------------------------------------------------------------------

def test_existing_sequential_method_matches_mock_batch():
    eng, _, _ = _make_mock_engine()
    crops = bbatch.make_synthetic_crops(4, seed=12)
    seq = eng.predict_video_crops(crops, use_tta=True, evidence_frame="highest_prob")
    bat = eng.predict_batch_crops(crops, use_tta=True)
    assert seq["verdict"] == bat["verdict"]
    assert seq["representative_index"] == bat["representative_index"]
    assert seq["fake_probability"] == pytest.approx(bat["fake_probability"], abs=1e-7)
    assert seq["threshold_used"] == pytest.approx(bat["threshold_used"])


@pytest.mark.parametrize("rel_path", ["src/export/onnx_inference.py", "scripts/benchmark_batch_inference.py"])
def test_zero_forbidden_imports(rel_path):
    forbidden = {"torch", "torchvision", "timm", "albumentations", "tensorflow", "transformers"}
    tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(forbidden), f"Forbidden imports in {rel_path}: {imported & forbidden}"


# ---------------------------------------------------------------------------
# Real ONNX bundle smoke test
# ---------------------------------------------------------------------------

def test_real_onnx_batch_smoke():
    bundle = inf.load_and_verify_deployment_bundle(inf.resolve_bundle_dir(REPO_ROOT), project_root=REPO_ROOT, verify_session=False)
    if not bundle["ready"]:
        pytest.skip("Verified deployment bundle not present locally")

    crops = bbatch.make_synthetic_crops(4, seed=42)
    with inf.ONNXDeepfakeEngine(bundle["model_path"], meta_path=bundle["meta_path"], intra_threads=4) as eng:
        out_sp = eng.predict_batch_crops(crops, use_tta=False)
        out_tta = eng.predict_batch_crops(crops, use_tta=True)
        assert out_sp["session_calls"] == 1 and out_sp["tensor_batch_size"] == 4
        assert out_tta["session_calls"] == 1 and out_tta["tensor_batch_size"] == 8
        assert out_sp["feature_maps"].shape == (1, 448, 7, 7)
        assert out_tta["feature_maps"].shape == (2, 448, 7, 7)
        assert out_sp["threshold_used"] == pytest.approx(0.48)
        assert out_tta["threshold_used"] == pytest.approx(0.58)
        assert np.isfinite(out_sp["fake_probability"]) and np.isfinite(out_tta["fake_probability"])
