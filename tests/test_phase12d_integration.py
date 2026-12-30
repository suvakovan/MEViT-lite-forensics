"""Phase 12D automated integration tests — CPU profiles, resource reuse, telemetry & AppTest."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import threading
from unittest.mock import MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.runtime.cpu_profiles as cp
from src.updates.preferences import load_update_preferences, save_update_preferences


# ---------------------------------------------------------------------------
# Runtime profiles & precedence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "profile,logical,expected",
    [
        ("automatic", 2, 1),
        ("automatic", 4, 2),
        ("automatic", 8, 4),
        ("automatic", 16, 4),
        ("power_saver", 1, 1),
        ("power_saver", 8, 2),
        ("balanced", 2, 2),
        ("balanced", 16, 4),
        ("performance", 4, 4),
        ("performance", 16, 8),
    ],
)
def test_profile_resolution_respects_hardware_caps(monkeypatch, profile, logical, expected):
    monkeypatch.delenv("CFN_CPU_THREADS", raising=False)
    res = cp.resolve_effective_threads({"schema_version": 1, "profile": profile, "custom_threads": None}, logical_cpus=logical)
    assert res["effective_threads"] == expected


def test_precedence_explicit_then_profile_then_env_then_auto(monkeypatch):
    monkeypatch.setenv("CFN_CPU_THREADS", "6")
    # 1. Explicit override wins over everything
    assert cp.resolve_effective_threads({"profile": "power_saver"}, explicit_override=3, logical_cpus=16)["effective_threads"] == 3
    # 2. Non-automatic user profile wins over env var
    assert cp.resolve_effective_threads({"profile": "power_saver"}, logical_cpus=16)["effective_threads"] == 2
    # 3. Automatic profile honors CFN_CPU_THREADS env var
    r_env = cp.resolve_effective_threads({"profile": "automatic"}, logical_cpus=16)
    assert r_env["effective_threads"] == 6 and r_env["source"] == "env:CFN_CPU_THREADS"
    # 4. Clearing env falls back to conservative auto
    monkeypatch.delenv("CFN_CPU_THREADS")
    assert cp.resolve_effective_threads({"profile": "automatic"}, logical_cpus=16)["effective_threads"] == 4


@pytest.mark.parametrize("bad_custom", [0, -2, True, False, "abc", 17, 999])
def test_custom_thread_validation_rejects_invalid(bad_custom):
    with pytest.raises(ValueError):
        cp.validate_runtime_preferences({"profile": "custom", "custom_threads": bad_custom}, logical_cpus=16)


# ---------------------------------------------------------------------------
# Atomic preference storage & preservation of update preferences
# ---------------------------------------------------------------------------

def test_preferences_atomic_roundtrip_and_update_prefs_preserved(tmp_path):
    rt_path = tmp_path / "settings" / "runtime_preferences.json"
    up_path = tmp_path / "settings" / "update_preferences.json"

    save_update_preferences({"channel": "stable", "dismissed_version": "9.9.9"}, up_path)
    ok, err = cp.save_runtime_preferences({"profile": "performance", "extra_secret": "drop_me"}, rt_path, logical_cpus=16)
    assert ok is True and err is None

    saved = json.loads(rt_path.read_text(encoding="utf-8"))
    assert set(saved.keys()) == {"schema_version", "profile", "custom_threads"}
    assert saved["profile"] == "performance"
    assert not rt_path.with_suffix(".json.tmp").exists()
    # Update prefs untouched
    assert load_update_preferences(up_path)["dismissed_version"] == "9.9.9"


def test_preferences_recover_from_corrupt_and_hardware_shrink(tmp_path):
    rt_path = tmp_path / "runtime_preferences.json"
    rt_path.parent.mkdir(parents=True, exist_ok=True)
    # Missing
    assert cp.load_runtime_preferences(rt_path)["profile"] == "automatic"
    # Corrupt JSON
    rt_path.write_text("{not-json", encoding="utf-8")
    assert cp.load_runtime_preferences(rt_path)["profile"] == "automatic"
    # Unsupported profile
    rt_path.write_text(json.dumps({"profile": "turbo_max"}), encoding="utf-8")
    assert cp.load_runtime_preferences(rt_path)["profile"] == "automatic"
    # Hardware shrink clamps custom_threads safely
    rt_path.write_text(json.dumps({"schema_version": 1, "profile": "custom", "custom_threads": 12}), encoding="utf-8")
    assert cp.load_runtime_preferences(rt_path, logical_cpus=4)["custom_threads"] == 4


def test_preferences_readonly_path_fails_gracefully(tmp_path):
    # Passing an existing directory as target file forces OSError on os.replace
    bad_target = tmp_path / "is_a_dir"
    bad_target.mkdir()
    ok, err = cp.save_runtime_preferences({"profile": "balanced"}, bad_target, logical_cpus=8)
    assert ok is False and err is not None


# ---------------------------------------------------------------------------
# EngineResourceManager & FaceCropperManager lifecycle
# ---------------------------------------------------------------------------

def test_engine_manager_reuse_invalidation_and_failed_replacement_recovery():
    created: list[tuple[int, MagicMock]] = []

    def _factory(mpath, mmeta, threads):
        if threads == 99:
            raise RuntimeError("boom init failure")
        eng = MagicMock()
        eng.threads = threads
        created.append((threads, eng))
        return eng

    mgr = cp.EngineResourceManager(engine_factory=_factory)

    # First load (miss)
    with mgr.acquire(model_path="m1", meta_path="mt1", model_sha="sha1", intra_threads=4) as (e1, init_ms, hit):
        assert hit is False and init_ms >= 0.0 and e1.threads == 4
    # Same config (hit)
    with mgr.acquire(model_path="m1", meta_path="mt1", model_sha="sha1", intra_threads=4) as (e2, _, hit):
        assert hit is True and e2 is e1
    assert mgr.cache_hits == 1 and mgr.cache_misses == 1

    # Failed replacement preserves existing engine e1!
    ok, _, err = mgr.try_reconfigure(model_path="m1", meta_path="mt1", model_sha="sha1", intra_threads=99)
    assert ok is False and "boom" in (err or "")
    with mgr.acquire(model_path="m1", meta_path="mt1", model_sha="sha1", intra_threads=4) as (e_still, _, hit):
        assert hit is True and e_still is e1

    # Thread change invalidates and retires old engine e1
    with mgr.acquire(model_path="m1", meta_path="mt1", model_sha="sha1", intra_threads=8) as (e3, _, hit):
        assert hit is False and e3 is not e1 and e3.threads == 8
    assert e1.close.call_count == 1

    # Model SHA change invalidates and retires e3
    with mgr.acquire(model_path="m1", meta_path="mt1", model_sha="sha2", intra_threads=8) as (e4, _, hit):
        assert hit is False and e4 is not e3
    assert e3.close.call_count == 1


def test_face_cropper_manager_reuses_and_synchronizes():
    active = {"count": 0, "max_concurrent": 0}
    lock = threading.Lock()
    inits = {"n": 0}

    def _factory(backend):
        inits["n"] += 1
        obj = MagicMock()
        obj.backend = backend
        obj.fallback_reason = None

        def _crop(frame, scale=1.3, out_size=224):
            with lock:
                active["count"] += 1
                active["max_concurrent"] = max(active["max_concurrent"], active["count"])
            with lock:
                active["count"] -= 1
            return {"face_detected": False, "crop_rgb": None, "bbox": None, "confidence": 0.0}

        obj.crop_face.side_effect = _crop
        return obj

    mgr = cp.FaceCropperManager(factory=_factory)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    threads = [threading.Thread(target=lambda: mgr.crop_face("haar", img)) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert inits["n"] == 1
    assert active["max_concurrent"] == 1
    assert mgr.cache_hits == 5 and mgr.cache_misses == 1


# ---------------------------------------------------------------------------
# Strict sequential enforcement, forbidden imports & offline checks
# ---------------------------------------------------------------------------

def test_streamlit_app_never_invokes_batch_inference_or_hardcoded_threads():
    src = (REPO_ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert "predict_batch_crops" not in src
    assert "predict_video_crops(" in src
    assert 'evidence_frame="highest_prob"' in src
    assert "intra_threads=4" not in src


@pytest.mark.parametrize(
    "rel_path",
    [
        "src/runtime/cpu_profiles.py",
        "scripts/benchmark_desktop_pipeline.py",
        "app/streamlit_app.py",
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
# Streamlit AppTest navigation & About CPU Performance UI smoke
# ---------------------------------------------------------------------------

def test_streamlit_apptest_about_cpu_section(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CONVFORMER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CONVFORMER_DESKTOP_MODE", "1")
    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    # Navigate to About page
    at.sidebar.radio[0].set_value("About").run()
    assert not at.exception
    labels = [b.label for b in at.button]
    assert "Apply Settings" in labels
    assert "Reset to Automatic" in labels
    # Navigate across all pages cleanly
    for page in ("Scan History", "Model Information", "Analyze Media"):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
