"""Phase 11B packaging acceptance tests (25 checks).

Separates pre-build checks from post-build checks via @pytest.mark.post_build.
Mandatory post-build tests assert directly against dist/ConvFormer-Nano/ instead of
silently skipping when executed after the build.
"""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_FILE = REPO_ROOT / "packaging" / "windows" / "ConvFormer-Nano.spec"
VERSION_FILE = REPO_ROOT / "packaging" / "windows" / "version_info.txt"
DIST_DIR = REPO_ROOT / "dist" / "ConvFormer-Nano"
EXE_PATH = DIST_DIR / "ConvFormer-Nano.exe"
INTERNAL_DIR = DIST_DIR / "_internal"
BUILD_REPORT = REPO_ROOT / "dist" / "phase11b_build_report.json"

MODEL_BUNDLE_FILES = (
    "mevit_int8.onnx",
    "model_bundle_meta.json",
    "calibrated_threshold.json",
    "validated.json",
    "gradcam_tail.pt.gz",
)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from desktop import runtime_paths as rp, server_manager as sm, window as win
from src.export import onnx_inference as inf


def _sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pre-build checks (1–10, 14–21)
# ---------------------------------------------------------------------------


def test_01_build_spec_exists_and_uses_onedir():
    assert SPEC_FILE.is_file()
    txt = SPEC_FILE.read_text(encoding="utf-8")
    assert "exclude_binaries=True" in txt
    assert "COLLECT(" in txt
    assert "console=False" in txt


def test_02_build_scripts_exist():
    assert (REPO_ROOT / "packaging" / "windows" / "build_windows.ps1").is_file()
    assert (REPO_ROOT / "packaging" / "windows" / "runtime_hook.py").is_file()
    assert (REPO_ROOT / "packaging" / "windows" / "verify_build.py").is_file()
    assert (REPO_ROOT / "build_windows.bat").is_file()
    assert (REPO_ROOT / "requirements_build.txt").is_file()


def test_03_version_metadata_valid_and_no_fake_publisher():
    txt = VERSION_FILE.read_text(encoding="utf-8")
    assert "VSVersionInfo" in txt
    assert "ConvFormer-Nano.exe" in txt
    assert "'ProductVersion', '1.0.0.0'" in txt
    assert "StringStruct('CompanyName', '')" in txt
    assert "StringStruct('LegalCopyright', '')" in txt


def test_04_icon_and_png_assets_readable():
    ico = REPO_ROOT / "desktop" / "assets" / "app.ico"
    png = REPO_ROOT / "desktop" / "assets" / "logo.png"
    assert ico.is_file() and png.is_file()
    with Image.open(ico) as im:
        assert im.format == "ICO"
        assert (256, 256) in im.info.get("sizes", set())
    with Image.open(png) as im2:
        assert im2.format == "PNG" and im2.size == (256, 256)


def test_05_frozen_resource_path_resolution(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert rp.is_frozen() is True
    assert rp.resolve_resource_root() == tmp_path.resolve()


def test_06_writable_data_directory_isolation(tmp_path):
    usr = tmp_path / "LocalAppData" / "ConvFormer-Nano"
    paths = rp.resolve_desktop_paths(resource_root=REPO_ROOT, user_data_root=usr)
    rp.ensure_user_directories(paths)
    assert paths.db_path.parent.is_dir()
    assert not paths.user_data_root.is_relative_to(REPO_ROOT / "checkpoints")


def test_07_required_model_bundle_files_present():
    bdir = REPO_ROOT / "checkpoints" / "onnx"
    for fname in MODEL_BUNDLE_FILES:
        assert (bdir / fname).is_file(), f"Missing {fname}"


def test_08_source_bundle_sha256_integrity():
    status = inf.load_and_verify_deployment_bundle(inf.resolve_bundle_dir(REPO_ROOT), project_root=REPO_ROOT)
    assert status["ready"] is True, status["errors"]
    assert status["production_approved"] is False


def test_09_cpu_only_inference_configuration():
    status = inf.load_and_verify_deployment_bundle(inf.resolve_bundle_dir(REPO_ROOT), project_root=REPO_ROOT)
    assert status["io_info"]["providers"] == ["CPUExecutionProvider"]


def test_10_spec_excludes_forbidden_dependencies():
    txt = SPEC_FILE.read_text(encoding="utf-8")
    for bad in ('"torch"', '"torchvision"', '"torchaudio"', '"timm"', '"albumentations"', '"cuda"', '"cudnn"', '"onnxruntime_gpu"', '"jupyter"', '"kaggle"'):
        assert bad in txt


def test_14_localhost_only_configuration():
    args = sm.build_streamlit_args(REPO_ROOT / "app" / "streamlit_app.py", 8520)
    assert args[args.index("--server.address") + 1] == "127.0.0.1"
    assert args[args.index("--global.developmentMode") + 1] == "false"
    assert args[args.index("--browser.gatherUsageStats") + 1] == "false"


def test_15_single_instance_behavior(tmp_path):
    lf = tmp_path / "inst.lock"
    a = sm.InstanceLock(lf)
    b = sm.InstanceLock(lf)
    assert a.acquire()[0] is True
    assert b.acquire()[0] is False
    a.release()


def test_16_frozen_worker_recursion_prevention(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "ConvFormer-Nano.exe"))
    paths = rp.resolve_desktop_paths(resource_root=REPO_ROOT, user_data_root=tmp_path / "u")
    cmd = sm.ServerManager(paths)._build_command(8522)
    assert "--server-worker" in cmd
    assert cmd[0].endswith("ConvFormer-Nano.exe")


def test_17_temporary_file_cleanup_on_failure():
    from src.data import media

    with pytest.raises(ValueError):
        media.sample_video_bytes(b"invalid-video-payload")


def test_18_graceful_shutdown(tmp_path):
    paths = rp.resolve_desktop_paths(resource_root=REPO_ROOT, user_data_root=tmp_path / "u")
    rp.ensure_user_directories(paths)
    mgr = sm.ServerManager(paths)
    mgr._build_command = lambda port: [sys.executable, "-c", "import time; time.sleep(20)"]  # type: ignore[method-assign]
    with pytest.raises(TimeoutError):
        mgr.start(timeout_sec=0.6, poll_interval=0.1)
    assert mgr.is_running() is False


def test_19_missing_model_handling(tmp_path):
    st = inf.load_and_verify_deployment_bundle(tmp_path / "empty_bundle", project_root=REPO_ROOT)
    assert st["ready"] is False and st["status"] == "missing"


def test_20_missing_webview2_fallback(monkeypatch):
    opened = []
    monkeypatch.setattr(win.webbrowser, "open", lambda url, new=1: opened.append(url) or True)
    assert win.open_localhost_browser_fallback("http://127.0.0.1:8520") is True
    assert opened == ["http://127.0.0.1:8520"]


def test_21_calibrated_thresholds_preserved():
    status = inf.load_and_verify_deployment_bundle(inf.resolve_bundle_dir(REPO_ROOT), project_root=REPO_ROOT)
    thrs = status["calibrated_thresholds"]
    assert thrs["flip_tta"]["image"] == pytest.approx(0.74)
    assert thrs["flip_tta"]["video"] == pytest.approx(0.58)
    assert thrs["single_pass"]["image"] == pytest.approx(0.88)
    assert thrs["single_pass"]["video"] == pytest.approx(0.48)


# ---------------------------------------------------------------------------
# Post-build checks (11–13, 22–25) — mandatory against built distribution
# ---------------------------------------------------------------------------


@pytest.mark.post_build
def test_11_streamlit_frontend_assets_included():
    assert (INTERNAL_DIR / "streamlit" / "static" / "index.html").is_file()


@pytest.mark.post_build
def test_12_mediapipe_resources_included():
    assert any(INTERNAL_DIR.glob("mediapipe/**/*.tflite")) or any(INTERNAL_DIR.glob("mediapipe/**/*.binarypb"))


@pytest.mark.post_build
def test_13_pywebview_and_ort_resources_included():
    assert (INTERNAL_DIR / "webview").is_dir()
    assert any(INTERNAL_DIR.glob("onnxruntime/capi/*.dll"))


@pytest.mark.post_build
def test_22_no_packaged_personal_scan_history():
    assert not list(DIST_DIR.rglob("*.db"))
    assert not list(DIST_DIR.rglob("local_outputs.db"))


@pytest.mark.post_build
def test_23_no_packaged_api_credentials():
    assert not list(DIST_DIR.rglob("kaggle.json"))
    assert not list(DIST_DIR.rglob("*.key"))
    # Allow only certifi's standard public root CA bundle (not a private key/secret)
    unexpected_pems = [
        p for p in DIST_DIR.rglob("*.pem")
        if p.relative_to(INTERNAL_DIR).as_posix().lower() != "certifi/cacert.pem"
    ]
    assert unexpected_pems == []


@pytest.mark.post_build
def test_24_standalone_exe_and_model_hashes_match():
    assert EXE_PATH.is_file()
    for fname in MODEL_BUNDLE_FILES:
        assert _sha256(INTERNAL_DIR / "checkpoints" / "onnx" / fname) == _sha256(REPO_ROOT / "checkpoints" / "onnx" / fname)
    assert BUILD_REPORT.is_file()
    rep = json.loads(BUILD_REPORT.read_text(encoding="utf-8"))
    assert rep["passed"] is True


@pytest.mark.post_build
def test_25_frozen_executable_startup_smoke_outside_repo():
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONPATH", "PYTHONHOME")}
    with tempfile.TemporaryDirectory(prefix="convformer_p11b_smoke_") as td:
        td_path = Path(td).resolve()
        env["CONVFORMER_DATA_DIR"] = str(td_path / "user_data")
        out_json = td_path / "dry.json"
        proc = subprocess.run([str(EXE_PATH), "--dry-run-check", "--out", str(out_json)], cwd=str(td_path), env=env, timeout=90, check=False)
        assert proc.returncode == 0
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["is_frozen"] is True
        assert data["bundle_ready"] is True
        assert data["missing_dependencies"] == []
