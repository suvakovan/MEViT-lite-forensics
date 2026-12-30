"""Phase 12B automated tests — CPU thread resolver, ORT session options, fidelity & selection."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import sys
from unittest.mock import MagicMock

import numpy as np
import onnxruntime as ort
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.benchmark_ort_optimization as bopt
import src.export.onnx_inference as inf


# ---------------------------------------------------------------------------
# Thread resolution tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "logical_cpus,expected",
    [
        (2, 1),
        (4, 2),
        (8, 4),
        (16, 4),
        (32, 4),
        (1, 1),
    ],
)
def test_auto_thread_resolution(monkeypatch, logical_cpus, expected):
    monkeypatch.delenv(inf.CPU_THREADS_ENV_VAR, raising=False)
    assert inf.resolve_cpu_threads(logical_cpu_count=logical_cpus) == expected


def test_cpu_count_none_fallback(monkeypatch):
    monkeypatch.delenv(inf.CPU_THREADS_ENV_VAR, raising=False)
    monkeypatch.setattr("os.cpu_count", lambda: None)
    assert inf.resolve_cpu_threads() == 2


def test_explicit_thread_priority_over_env(monkeypatch):
    monkeypatch.setenv(inf.CPU_THREADS_ENV_VAR, "6")
    assert inf.resolve_cpu_threads(explicit=3) == 3
    assert inf.resolve_cpu_threads(explicit=None) == 6
    # Verify env var is not mutated
    assert inf.os.environ[inf.CPU_THREADS_ENV_VAR] == "6"


@pytest.mark.parametrize("bad", [0, -1, -8, True, False, "0", "-2", "2.5", "abc", "4 threads", 65, 1000, 1.5])
def test_invalid_explicit_threads_rejected(bad):
    with pytest.raises(ValueError):
        inf.resolve_cpu_threads(explicit=bad)


@pytest.mark.parametrize("bad_env", ["0", "-1", "abc", "3.14", "999"])
def test_invalid_env_threads_rejected(monkeypatch, bad_env):
    monkeypatch.setenv(inf.CPU_THREADS_ENV_VAR, bad_env)
    with pytest.raises(ValueError):
        inf.resolve_cpu_threads()


def test_empty_env_falls_back_to_auto(monkeypatch):
    monkeypatch.setenv(inf.CPU_THREADS_ENV_VAR, "   ")
    assert inf.resolve_cpu_threads(logical_cpu_count=8) == 4


# ---------------------------------------------------------------------------
# SessionOptions & CPU-only provider enforcement
# ---------------------------------------------------------------------------

def test_create_cpu_session_options_defaults():
    opts = inf.create_cpu_session_options(intra_threads=3)
    assert isinstance(opts, ort.SessionOptions)
    assert opts.graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    assert opts.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert opts.intra_op_num_threads == 3
    assert opts.inter_op_num_threads == 1
    assert opts.enable_mem_pattern is True
    assert opts.enable_cpu_mem_arena is True


def test_create_cpu_session_options_custom_flags_and_spinning():
    opts = inf.create_cpu_session_options(
        intra_threads=2,
        inter_threads=1,
        graph_optimization_level="ORT_ENABLE_EXTENDED",
        execution_mode="ORT_SEQUENTIAL",
        enable_mem_pattern=False,
        enable_cpu_mem_arena=False,
        intra_op_allow_spinning=False,
        inter_op_allow_spinning=False,
    )
    assert opts.graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    assert opts.enable_mem_pattern is False
    assert opts.enable_cpu_mem_arena is False
    assert opts.intra_op_num_threads == 2


def test_create_cpu_session_options_rejects_bad_values():
    with pytest.raises(ValueError):
        inf.create_cpu_session_options(intra_threads=2, graph_optimization_level="INVALID")
    with pytest.raises(ValueError):
        inf.create_cpu_session_options(intra_threads=2, execution_mode="INVALID")
    with pytest.raises(ValueError):
        inf.create_cpu_session_options(intra_threads=2, enable_mem_pattern="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        inf.create_cpu_session_options(intra_threads=2, intra_op_allow_spinning=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        inf.create_cpu_session_options(intra_threads=2, inter_threads=False)  # type: ignore[arg-type]


def test_get_ort_default_session_options():
    info = inf.get_ort_default_session_options()
    assert info["onnxruntime_version"] == ort.__version__
    assert "CPUExecutionProvider" in info["available_providers"]
    assert info["graph_optimization_level"] in ("ORT_ENABLE_ALL", "ORT_ENABLE_EXTENDED", "ORT_ENABLE_BASIC", "ORT_DISABLE_ALL")


def test_cpu_only_provider_enforcement(monkeypatch, tmp_path):
    dummy = tmp_path / "dummy.onnx"
    dummy.write_bytes(b"fake")

    fake_sess = MagicMock()
    fake_sess.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    captured = {}

    def _fake_infer(path, opts, providers):
        captured["providers"] = providers
        return fake_sess

    monkeypatch.setattr(inf.ort, "InferenceSession", _fake_infer)
    with pytest.raises(RuntimeError, match="CPUExecutionProvider only"):
        inf._create_cpu_session(dummy, intra_threads=2)
    assert captured["providers"] == ["CPUExecutionProvider"]


def test_engine_init_api_compat_and_cleanup(monkeypatch, tmp_path):
    dummy = tmp_path / "dummy.onnx"
    dummy.write_bytes(b"fake")

    in_meta = MagicMock()
    in_meta.name = "input_rgb"
    out_logit = MagicMock()
    out_logit.name = "logit"
    out_fmap = MagicMock()
    out_fmap.name = "feat_map"
    fake_sess = MagicMock()
    fake_sess.get_inputs.return_value = [in_meta]
    fake_sess.get_outputs.return_value = [out_logit, out_fmap]
    fake_sess.get_providers.return_value = ["CPUExecutionProvider"]

    monkeypatch.setattr(inf, "_create_cpu_session", lambda *a, **kw: fake_sess)
    with inf.ONNXDeepfakeEngine(dummy, meta_path=None, intra_threads=2) as eng:
        assert eng.intra_threads == 2
        assert eng.inter_threads == 1
        assert eng.output_names == ("logit", "feat_map")
        assert eng.runtime_config["providers"] == ["CPUExecutionProvider"]
        assert eng.session is fake_sess
    assert eng.session is None


def test_predict_video_crops_remains_sequential():
    # Phase 12C introduced the experimental predict_batch_crops() method separately,
    # while predict_video_crops() MUST remain sequential and must not delegate to it.
    src = inspect.getsource(inf.ONNXDeepfakeEngine.predict_video_crops)
    assert "for crop in crops:" in src
    assert "predict_batch_crops" not in src


# ---------------------------------------------------------------------------
# Benchmark math, fidelity gates, and selection policy
# ---------------------------------------------------------------------------

def test_speedup_and_reduction_preserve_regressions():
    assert bopt.compute_speedup(100.0, 50.0) == pytest.approx(2.0)
    assert bopt.compute_latency_reduction_pct(100.0, 80.0) == pytest.approx(20.0)
    # Regression MUST stay negative
    assert bopt.compute_speedup(100.0, 125.0) == pytest.approx(0.8)
    assert bopt.compute_latency_reduction_pct(100.0, 125.0) == pytest.approx(-25.0)


def test_compute_stats_accuracy():
    st = bopt.compute_stats([10.0, 20.0, 30.0, 40.0], frames_per_call=2)
    assert st["runs"] == 4
    assert st["mean_ms"] == pytest.approx(25.0)
    assert st["median_ms"] == pytest.approx(25.0)
    assert st["min_ms"] == pytest.approx(10.0)
    assert st["max_ms"] == pytest.approx(40.0)
    assert st["throughput_fps"] == pytest.approx(80.0)


def test_safe_cosine_similarity_handles_zero_and_nonfinite():
    both_zero = bopt.safe_cosine_similarity(np.zeros((4,)), np.zeros((4,)))
    assert both_zero["both_zero"] is True and both_zero["cosine"] == 1.0

    one_zero = bopt.safe_cosine_similarity(np.zeros((4,)), np.ones((4,)))
    assert one_zero["one_zero"] is True and one_zero["cosine"] == 0.0

    nonfin = bopt.safe_cosine_similarity(np.array([np.nan, 1.0]), np.ones((2,)))
    assert nonfin["nonfinite"] is True and nonfin["cosine"] is None

    identical = bopt.safe_cosine_similarity(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0]))
    assert identical["degenerate"] is False and identical["cosine"] == pytest.approx(1.0)


def test_fidelity_gates_reject_violations():
    good = {
        "max_logit_abs_err": 1e-4,
        "max_prob_abs_err": 1e-5,
        "max_feat_abs_err": 1e-3,
        "min_feat_cos_sim": 0.999999,
        "non_degenerate_feature_comparisons": 4,
        "one_sided_zero_norm_count": 0,
        "nonfinite_outputs": 0,
        "verdict_disagreements": 0,
        "representative_frame_disagreements": 0,
        "threshold_changes": 0,
    }
    assert bopt.evaluate_fidelity_gates(good)["passed"] is True

    bad_logit = {**good, "max_logit_abs_err": 6e-4}
    assert bopt.evaluate_fidelity_gates(bad_logit)["passed"] is False

    bad_verdict = {**good, "verdict_disagreements": 1}
    assert bopt.evaluate_fidelity_gates(bad_verdict)["passed"] is False

    bad_cos = {**good, "min_feat_cos_sim": 0.999}
    assert bopt.evaluate_fidelity_gates(bad_cos)["passed"] is False

    bad_zero = {**good, "one_sided_zero_norm_count": 1}
    assert bopt.evaluate_fidelity_gates(bad_zero)["passed"] is False


def _mock_candidate(cid: str, medians: list[float], p95_add: float = 2.0, peak_ram: float = 250.0):
    return {
        "config": {"config_id": cid, "intra_threads": 4},
        "memory": {"peak_process_mib": peak_ram},
        "scenarios": [
            {"scenario": name, "median_ms": med, "p95_ms": med + p95_add}
            for name, med in zip(bopt.SCENARIO_ORDER, medians)
        ],
    }


def test_selection_rejects_failed_fidelity_and_preserves_baseline():
    base = _mock_candidate("base", [40.0, 60.0, 300.0, 600.0])
    fast_bad_fid = _mock_candidate("bad_fid", [20.0, 30.0, 150.0, 300.0])
    tiny_gain = _mock_candidate("tiny", [39.5, 59.5, 298.0, 598.0])

    sel = bopt.select_best_configuration(
        [base, fast_bad_fid, tiny_gain],
        baseline_id="base",
        fidelity_by_id={
            "bad_fid": {"passed": False},
            "tiny": {"passed": True},
        },
    )
    assert sel["baseline_preserved"] is True
    assert sel["selected_config_id"] == "base"
    reasons = {r["config_id"]: r["reason"] for r in sel["rejected"]}
    assert reasons["bad_fid"] == "fidelity_failed_or_missing"


def test_selection_chooses_repeatable_winner():
    base = _mock_candidate("base", [40.0, 60.0, 300.0, 600.0])
    winner = _mock_candidate("win", [35.0, 52.0, 260.0, 520.0])
    unvalidated = _mock_candidate("unval", [10.0, 15.0, 80.0, 160.0])
    rounds = {
        "win": [
            {"overall_median_speedup": 1.14, "worst_scenario_reduction_pct": 11.0, "candidate_faster": True},
            {"overall_median_speedup": 1.12, "worst_scenario_reduction_pct": 10.0, "candidate_faster": True},
            {"overall_median_speedup": 1.15, "worst_scenario_reduction_pct": 12.0, "candidate_faster": True},
        ]
    }
    sel = bopt.select_best_configuration(
        [base, winner, unvalidated],
        baseline_id="base",
        fidelity_by_id={"win": {"passed": True}, "unval": {"passed": True}},
        round_comparisons=rounds,
    )
    assert sel["baseline_preserved"] is False
    assert sel["selected_config_id"] == "win"
    reasons = {r["config_id"]: r["reason"] for r in sel["rejected"]}
    assert reasons["unval"] == "not_evaluated_in_stage_c"


# ---------------------------------------------------------------------------
# Dependency isolation & offline verification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "rel_path",
    [
        "src/export/onnx_inference.py",
        "scripts/benchmark_ort_optimization.py",
    ],
)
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
# Real ONNX bundle smoke test (runs when verified bundle is installed)
# ---------------------------------------------------------------------------

def test_real_onnx_smoke_and_thresholds():
    bdir = inf.resolve_bundle_dir(REPO_ROOT)
    bundle = inf.load_and_verify_deployment_bundle(bdir, project_root=REPO_ROOT, verify_session=False)
    if not bundle["ready"]:
        pytest.skip("Verified deployment bundle not present locally")

    crop = bopt.make_synthetic_crops(1, seed=42)[0]
    with inf.ONNXDeepfakeEngine(bundle["model_path"], meta_path=bundle["meta_path"], intra_threads=2) as eng_a:
        assert eng_a.session.get_providers() == ["CPUExecutionProvider"]
        out_sp = eng_a.predict_crop(crop, use_tta=False)
        out_tta = eng_a.predict_crop(crop, use_tta=True)
        assert out_sp["threshold_used"] == pytest.approx(0.88)
        assert out_tta["threshold_used"] == pytest.approx(0.74)
        assert out_sp["feature_maps"].shape == (1, 448, 7, 7)
        assert out_tta["feature_maps"].shape == (2, 448, 7, 7)
        assert np.isfinite(out_sp["fake_probability"]) and np.isfinite(out_tta["fake_probability"])

    # Compare against baseline spinning-off config via real model
    with inf.ONNXDeepfakeEngine(
        bundle["model_path"],
        meta_path=bundle["meta_path"],
        intra_threads=4,
        intra_op_allow_spinning=False,
        inter_op_allow_spinning=False,
    ) as eng_b:
        out_sp_b = eng_b.predict_crop(crop, use_tta=False)
        assert abs(out_sp["fake_probability"] - out_sp_b["fake_probability"]) <= 1e-4
        assert out_sp["verdict"] == out_sp_b["verdict"]
