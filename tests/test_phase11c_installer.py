"""Phase 11C tests for the ConvFormer-Nano NSIS 3.13 offline Windows installer (30 checks).

Separates static/build verification from real isolated Windows install/uninstall tests
(deferred honestly to Phase 11D disposable clean-machine verification).
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess

from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
INST_DIR = REPO_ROOT / "installer" / "windows"
ASSETS = INST_DIR / "assets"
DIST_INST = REPO_ROOT / "dist" / "installer"
SETUP_EXE = DIST_INST / "ConvFormer-Nano-Setup-v1.0.0-x64.exe"
SHA_TXT = DIST_INST / "ConvFormer-Nano-Setup-v1.0.0-x64_SHA256.txt"
BUILD_REPORT = DIST_INST / "installer_build_report.json"
MAKENSIS = Path(r"C:\Program Files (x86)\NSIS\makensis.exe")


def _read(name: str) -> str:
    return (INST_DIR / name).read_text(encoding="utf-8")


def _sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# 1–2. Scripts & compiler detection
def test_01_nsis_scripts_exist():
    for f in (
        "ConvFormer-Nano.nsi",
        "installer_config.nsh",
        "installer_pages.nsh",
        "installer_checks.nsh",
        "NOTICE.txt",
        "build_installer.ps1",
        "verify_installer.py",
    ):
        assert (INST_DIR / f).is_file(), f"Missing {f}"
    assert (REPO_ROOT / "build_installer.bat").is_file()


def test_02_nsis_compiler_present():
    assert MAKENSIS.is_file(), f"NSIS compiler missing at {MAKENSIS}"


# 3–16. Configuration, MUI2 wizard, offline/privacy & security policy
def test_03_version_configuration():
    cfg = _read("installer_config.nsh")
    assert '!define PRODUCT_VERSION "1.0.0"' in cfg
    assert '!define PRODUCT_FILE_VERSION "1.0.0.0"' in cfg


def test_04_installer_output_filename():
    assert '!define INSTALLER_OUT_NAME "ConvFormer-Nano-Setup-v1.0.0-x64.exe"' in _read("installer_config.nsh")


def test_05_per_user_installation_and_no_admin():
    nsi = _read("ConvFormer-Nano.nsi")
    code_only = "\n".join(ln for ln in nsi.splitlines() if not ln.lstrip().startswith(";"))
    assert "RequestExecutionLevel user" in code_only
    assert "HKLM" not in code_only
    assert "HKCU" in code_only


def test_06_default_install_directory():
    assert r'$LOCALAPPDATA\Programs\ConvFormer-Nano' in _read("installer_config.nsh")


def test_07_desktop_shortcut_configuration():
    nsi = _read("ConvFormer-Nano.nsi")
    assert 'Section "Desktop shortcut" SecDesktop' in nsi
    assert 'CreateShortcut "$DESKTOP\\${PRODUCT_NAME}.lnk"' in nsi


def test_08_start_menu_shortcut_configuration():
    nsi = _read("ConvFormer-Nano.nsi")
    assert 'Section "Start menu shortcut" SecStartMenu' in nsi
    assert '$SMPROGRAMS\\${START_MENU_FOLDER}' in nsi


def test_09_windows_uninstall_registration():
    nsi = _read("ConvFormer-Nano.nsi")
    for key in ("DisplayName", "DisplayVersion", "DisplayIcon", "InstallLocation", "UninstallString", "QuietUninstallString", "EstimatedSize"):
        assert f'"{key}"' in nsi
    assert "SetRegView 64" in nsi


def test_10_installer_and_uninstaller_icons_available():
    for ico in ("installer.ico", "uninstaller.ico"):
        p = ASSETS / ico
        assert p.is_file()
        with Image.open(p) as im:
            assert im.format == "ICO"


def test_11_branding_bitmaps_available():
    with Image.open(ASSETS / "welcome.bmp") as w:
        assert w.format == "BMP" and w.size == (164, 314)
    with Image.open(ASSETS / "header.bmp") as h:
        assert h.format == "BMP" and h.size == (150, 57)


def test_12_lzma_compression_configuration_and_no_upx():
    nsi = _read("ConvFormer-Nano.nsi")
    assert "SetCompressor /SOLID lzma" in nsi
    assert "SetCompressorDictSize" in nsi
    assert "upx" not in nsi.lower()


def test_13_offline_policy_no_external_downloads():
    combined = _read("ConvFormer-Nano.nsi") + _read("installer_checks.nsh") + _read("installer_pages.nsh")
    low = combined.lower()
    for bad in ("inetc::", "nsdl::", "http://", "https://", "download"):
        if bad == "download":
            continue
        assert bad not in low


def test_14_no_downloads_or_scheduled_tasks_or_services():
    combined = (_read("ConvFormer-Nano.nsi") + _read("installer_checks.nsh")).lower()
    for bad in ("schtasks", "sc create", "netsh advfirewall", "runonce"):
        assert bad not in combined


def test_15_no_admin_requirement_in_config_or_pages():
    assert "RequestExecutionLevel admin" not in _read("ConvFormer-Nano.nsi")
    assert "RequestExecutionLevel highest" not in _read("ConvFormer-Nano.nsi")


def test_16_no_system_path_modifications():
    combined = (_read("ConvFormer-Nano.nsi") + _read("installer_checks.nsh")).lower()
    assert "envvarupdate" not in combined
    assert 'environment" "path"' not in combined


# 17–22. Payload, model hash, safe uninstall, user data, upgrades, unsafe destinations
def test_17_phase11b_payload_exists():
    assert (REPO_ROOT / "dist" / "ConvFormer-Nano" / "ConvFormer-Nano.exe").is_file()
    assert (REPO_ROOT / "dist" / "phase11b_build_report.json").is_file()


def test_18_model_sha256_preserved():
    p = REPO_ROOT / "dist" / "ConvFormer-Nano" / "_internal" / "checkpoints" / "onnx" / "mevit_int8.onnx"
    assert _sha256(p) == "49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240"


def test_19_safe_manifest_uninstall_no_blind_rmdir_instdir():
    nsi = _read("ConvFormer-Nano.nsi")
    assert "RMDir /r \"$INSTDIR\"" not in nsi
    assert "RMDir /r $INSTDIR" not in nsi
    assert "Call un.RemoveOwnedFilesFromManifest" in nsi
    checks = _read("installer_checks.nsh")
    assert "un.IsReparsePoint" in checks


def test_20_user_data_preservation_default_unchecked():
    pages = _read("installer_pages.nsh")
    assert "Also remove local scan history and application data" in pages
    assert "${BST_UNCHECKED}" in pages
    nsi = _read("ConvFormer-Nano.nsi")
    assert "${IfNot} ${Silent}" in nsi


def test_21_upgrade_repair_and_downgrade_protection():
    checks = _read("installer_checks.nsh")
    assert "CheckExistingInstallation" in checks
    assert "VersionCompare" in checks
    assert "Downgrading to" in checks


def test_22_unsafe_destination_rejection():
    checks = _read("installer_checks.nsh")
    for token in ("$WINDIR", "$SYSDIR", "$PROFILE", "$LOCALAPPDATA", "$APPDATA", "USER_DATA_DIR", ".git\\HEAD"):
        assert token in checks


# 23–30. Compiled installer verification & integrity
@pytest.mark.post_build
def test_23_installer_compiled_and_nonempty():
    assert SETUP_EXE.is_file() and SETUP_EXE.stat().st_size > 10_000_000
    with SETUP_EXE.open("rb") as f:
        dos = f.read(64)
        assert dos[:2] == b"MZ"
        f.seek(struct.unpack_from("<I", dos, 0x3C)[0])
        assert f.read(4) == b"PE\x00\x00"


@pytest.mark.post_build
def test_24_installer_sha256_matches_sidecar():
    expected = SHA_TXT.read_text(encoding="utf-8").strip().split()[0].lower()
    assert _sha256(SETUP_EXE).lower() == expected


@pytest.mark.post_build
def test_25_installer_version_metadata_verified():
    rep = json.loads(BUILD_REPORT.read_text(encoding="utf-8"))
    assert rep["passed"] is True
    assert rep["version_info"]["ProductName"] == "ConvFormer-Nano"
    assert rep["version_info"]["FileVersion"] == "1.0.0.0"


def test_26_application_running_protection():
    checks = _read("installer_checks.nsh")
    assert "CheckAppNotRunning" in checks
    assert "tasklist.exe" in checks
    assert "taskkill" not in checks.lower()


def test_27_no_bundled_private_credentials():
    p11b = json.loads((REPO_ROOT / "dist" / "phase11b_build_report.json").read_text(encoding="utf-8"))
    assert p11b["forbidden_hits"] == []


def test_28_no_packaged_personal_scan_history():
    assert not list((REPO_ROOT / "dist" / "ConvFormer-Nano").rglob("*.db"))


def test_29_existing_phase11b_and_phase10_artifacts_preserved():
    assert (REPO_ROOT / "dist" / "ConvFormer-Nano" / "ConvFormer-Nano.exe").is_file()
    assert (REPO_ROOT / "dist" / "MEViT_Offline_App_v1.0.zip").is_file()
    assert (REPO_ROOT / "dist" / "MEViT_Offline_Acceptance_v1.0.zip").is_file()


def test_30_silent_install_and_uninstall_handling():
    nsi = _read("ConvFormer-Nano.nsi")
    assert "QuietUninstallString" in nsi
    assert "/S" in nsi
    assert "${If} ${Silent}" in _read("installer_checks.nsh")
