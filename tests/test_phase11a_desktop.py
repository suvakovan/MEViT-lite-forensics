"""Phase 11A tests for the ConvFormer-Nano PyWebView desktop application wrapper.

Uses isolated temporary directories so real user databases and history are never touched.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from desktop import (
    ARCH_BRAND,
    FORBIDDEN_RUNTIME_PACKAGES,
    OFFICIAL_TAGLINE,
    PRODUCT_NAME,
    PRODUCT_VERSION,
    WINDOW_TITLE,
)
from desktop import launcher, runtime_paths as rp, server_manager as sm, splash, window as win


# 1. Runtime path resolution, writable data directories, spaces & Unicode paths
def test_runtime_paths_spaces_unicode_and_isolation(tmp_path):
    unicode_dir = tmp_path / "Program Files (x64)" / "ConvFormer User \u00e9\u65e5"
    model_dir = tmp_path / "models dir" / "onnx"
    model_dir.mkdir(parents=True)
    paths = rp.resolve_desktop_paths(
        resource_root=REPO_ROOT,
        user_data_root=unicode_dir,
        model_bundle_dir=model_dir,
    )
    prefs = rp.ensure_user_directories(paths)
    assert paths.data_dir.is_dir()
    assert paths.gradcam_dir.is_dir()
    assert paths.ela_dir.is_dir()
    assert paths.pdf_dir.is_dir()
    assert paths.logs_dir.is_dir()
    assert paths.settings_dir.is_dir()
    assert paths.preferences_file.is_file()
    assert prefs["product_name"] == PRODUCT_NAME
    assert prefs["version"] == PRODUCT_VERSION
    assert paths.model_bundle_dir == model_dir.resolve()
    assert not paths.user_data_root.is_relative_to(REPO_ROOT / "data")


def test_mevit_model_dir_and_data_dir_env_overrides(monkeypatch, tmp_path):
    m_dir = tmp_path / "custom models"
    d_dir = tmp_path / "custom data"
    monkeypatch.setenv(rp.MODEL_DIR_ENV, str(m_dir))
    monkeypatch.setenv(rp.DATA_DIR_ENV, str(d_dir))
    monkeypatch.setenv(rp.DESKTOP_MODE_ENV, "1")
    assert rp.resolve_model_bundle_dir(REPO_ROOT) == m_dir.resolve()
    assert rp.resolve_user_data_root() == d_dir.resolve()
    assert rp.is_desktop_mode() is True


def test_existing_preferences_preserved(tmp_path):
    paths = rp.resolve_desktop_paths(resource_root=REPO_ROOT, user_data_root=tmp_path / "usr")
    rp.ensure_user_directories(paths)
    custom = {"default_tta": False, "window_width": 1440}
    paths.preferences_file.write_text(json.dumps(custom), encoding="utf-8")
    loaded = rp.ensure_user_directories(paths)
    assert loaded["default_tta"] is False
    assert loaded["window_width"] == 1440
    assert loaded["product_name"] == PRODUCT_NAME


# 2. Missing & corrupted model bundle handling (non-fatal startup reporting)
def test_missing_and_corrupted_bundle_detection(tmp_path):
    missing_paths = rp.resolve_desktop_paths(
        resource_root=REPO_ROOT,
        user_data_root=tmp_path / "usr1",
        model_bundle_dir=tmp_path / "does_not_exist",
    )
    rp.ensure_user_directories(missing_paths)
    rep_missing = launcher.run_dry_run_check(missing_paths)
    assert rep_missing["bundle_status"] == "missing"
    assert rep_missing["bundle_ready"] is False

    corrupt_dir = tmp_path / "corrupt_bundle"
    corrupt_dir.mkdir()
    for name in ("mevit_int8.onnx", "gradcam_tail.pt.gz", "model_bundle_meta.json", "calibrated_threshold.json", "validated.json"):
        (corrupt_dir / name).write_bytes(b"corrupt")
    corrupt_paths = rp.resolve_desktop_paths(
        resource_root=REPO_ROOT,
        user_data_root=tmp_path / "usr2",
        model_bundle_dir=corrupt_dir,
    )
    rep_corrupt = launcher.run_dry_run_check(corrupt_paths)
    assert rep_corrupt["bundle_status"] == "invalid"
    assert rep_corrupt["bundle_ready"] is False


# 3. Splash screen branding & zero external assets
def test_splash_html_offline_and_branded():
    html_out = splash.render_splash_html(REPO_ROOT / "desktop" / "assets" / "logo.svg")
    assert PRODUCT_NAME in html_out
    assert ARCH_BRAND in html_out
    assert OFFICIAL_TAGLINE in html_out
    # Allow only the standard non-fetched SVG XML namespace URI; forbid any external URLs.
    html_no_ns = html_out.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "http://" not in html_no_ns and "https://" not in html_no_ns
    assert "fonts.googleapis.com" not in html_out
    assert "100%" in html_out  # CSS width only; confirm no loading-percent text like "50%" or "Loading 75%"
    assert "Loading " not in html_out
    for stage in splash.STARTUP_STAGES:
        assert stage in html_out


# 4. Missing WebView2 behavior & localhost-only browser fallback
def test_browser_fallback_rejects_non_localhost(monkeypatch):
    opened = []
    monkeypatch.setattr(win.webbrowser, "open", lambda url, new=1: opened.append(url) or True)
    assert win.open_localhost_browser_fallback("http://127.0.0.1:8520") is True
    assert opened == ["http://127.0.0.1:8520"]
    with pytest.raises(ValueError):
        win.open_localhost_browser_fallback("https://example.com/")
    with pytest.raises(ValueError):
        win.open_localhost_browser_fallback("http://0.0.0.0:8520")


def test_missing_webview2_triggers_browser_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv(rp.DATA_DIR_ENV, str(tmp_path / "usr"))
    monkeypatch.setattr(launcher, "detect_webview2_version", lambda: None)
    called = {"fallback": 0}
    monkeypatch.setattr(launcher, "_run_browser_fallback", lambda *a, **kw: (called.__setitem__("fallback", 1) or 0))
    rc = launcher.launch_desktop(browser_fallback=False)
    assert rc == 0
    assert called["fallback"] == 1


# 5. Port conflicts & loopback-only binding
def test_port_conflict_skips_busy_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        busy_port = busy.getsockname()[1]
        assert sm.is_port_free(busy_port) is False
        chosen = sm.select_available_port(preferred_port=busy_port, max_tries=20)
        assert chosen != busy_port
        assert sm.is_port_free(chosen) is True
    with pytest.raises(ValueError):
        sm.is_port_free(8520, host="0.0.0.0")


def test_streamlit_args_bind_localhost_and_minimal_toolbar():
    args = sm.build_streamlit_args(REPO_ROOT / "app" / "streamlit_app.py", 8521)
    assert args[args.index("--server.address") + 1] == "127.0.0.1"
    assert args[args.index("--server.port") + 1] == "8521"
    assert args[args.index("--server.enableStaticServing") + 1] == "false"
    assert args[args.index("--server.enableCORS") + 1] == "true"
    assert args[args.index("--server.enableXsrfProtection") + 1] == "true"
    assert args[args.index("--browser.gatherUsageStats") + 1] == "false"
    assert args[args.index("--client.toolbarMode") + 1] == "minimal"


# 6. Duplicate instance lock & stale-PID recovery
def test_instance_lock_prevents_duplicate_and_recovers_stale(tmp_path):
    lock_file = tmp_path / "desktop_instance.lock"
    l1 = sm.InstanceLock(lock_file)
    ok1, existing1 = l1.acquire()
    assert ok1 is True and existing1 is None
    l1.update(port=8520)

    l2 = sm.InstanceLock(lock_file)
    ok2, existing2 = l2.acquire()
    assert ok2 is False and existing2 is not None and existing2["port"] == 8520
    l1.release()

    # Stale dead PID should be cleaned up and acquired cleanly
    lock_file.write_text(json.dumps({"pid": 99999999, "port": 8520}), encoding="utf-8")
    l3 = sm.InstanceLock(lock_file)
    ok3, _ = l3.acquire()
    assert ok3 is True
    l3.release()


# 7. Server ownership, timeout & graceful shutdown (no orphan process)
def test_server_manager_timeout_and_owned_shutdown(tmp_path):
    paths = rp.resolve_desktop_paths(resource_root=REPO_ROOT, user_data_root=tmp_path / "usr")
    rp.ensure_user_directories(paths)
    # Spawn a harmless sleeping child via patched command to test ownership + clean stop
    mgr = sm.ServerManager(paths)
    mgr._build_command = lambda port: [sys.executable, "-c", "import time; time.sleep(30)"]  # type: ignore[method-assign]
    with pytest.raises(TimeoutError):
        mgr.start(timeout_sec=0.8, poll_interval=0.1)
    assert mgr.is_running() is False
    assert mgr.process is None


def test_server_manager_unexpected_exit_raises(tmp_path):
    paths = rp.resolve_desktop_paths(resource_root=REPO_ROOT, user_data_root=tmp_path / "usr")
    rp.ensure_user_directories(paths)
    mgr = sm.ServerManager(paths)
    mgr._build_command = lambda port: [sys.executable, "-c", "raise SystemExit(7)"]  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="exited unexpectedly"):
        mgr.start(timeout_sec=5.0, poll_interval=0.1)
    assert mgr.is_running() is False


# 8. Export filename sanitization & payload validation
def test_export_sanitization_and_validation():
    assert win.sanitize_export_filename("..\\..\\evil:name?.pdf", ".pdf").endswith(".pdf")
    assert "/" not in win.sanitize_export_filename("../a/b.png", ".png")
    with pytest.raises(ValueError):
        win.sanitize_export_filename("script.exe", ".exe")
    with pytest.raises(ValueError):
        win.save_export_via_native_dialog(b"not-a-pdf", suggested_filename="x.pdf", extension=".pdf")


# 9. Torch-free desktop package imports in clean subprocess
def test_desktop_modules_torch_free_subprocess():
    code = (
        "import sys; "
        "import desktop, desktop.runtime_paths, desktop.server_manager, desktop.splash, desktop.window, desktop.launcher; "
        f"bad = [m for m in {FORBIDDEN_RUNTIME_PACKAGES!r} if m in sys.modules or any(k.startswith(m + '.') for k in sys.modules)]; "
        "assert not bad, f'Forbidden imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


# 10. Streamlit desktop data-dir separation preserves existing DB untouched
def test_streamlit_data_root_env_separation(monkeypatch, tmp_path):
    from app import streamlit_app as ui

    d_dir = tmp_path / "isolated desktop data"
    monkeypatch.setenv(rp.DESKTOP_MODE_ENV, "1")
    monkeypatch.setenv(rp.DATA_DIR_ENV, str(d_dir))
    assert ui._is_desktop_mode() is True
    assert ui._data_root() == d_dir.resolve()

    monkeypatch.delenv(rp.DESKTOP_MODE_ENV, raising=False)
    assert ui._is_desktop_mode() is False
    assert ui._data_root() == ui.ROOT


# 11. Branding & window title metadata
def test_branding_constants_and_assets():
    assert WINDOW_TITLE == "ConvFormer-Nano v1.1.0"
    assert (REPO_ROOT / "desktop" / "assets" / "logo.svg").is_file()
    assert (REPO_ROOT / "desktop" / "assets" / "app.ico").is_file()
    assert (REPO_ROOT / "run_desktop_windows.bat").is_file()
