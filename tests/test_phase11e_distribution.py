"""Phase 11E automated tests for controlled distribution & release preparation (25 checks)."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import socket
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_release_manifest as brm
from scripts import prepare_distribution as pd
from scripts import verify_distribution as vd

DIST_DOCS = REPO_ROOT / "distribution"
RELEASE_DIR = REPO_ROOT / "dist" / "release" / "v1.0.0"
INSTALLER_SRC = REPO_ROOT / "dist" / "installer" / "ConvFormer-Nano-Setup-v1.0.0-x64.exe"


def _sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_01_distribution_files_exist():
    for name in (
        "README.md",
        "RELEASE_NOTES.md",
        "CHANGELOG.md",
        "INSTALLATION_GUIDE.md",
        "SYSTEM_REQUIREMENTS.md",
        "PRIVACY_NOTICE.md",
        "MODEL_CARD.md",
        "KNOWN_LIMITATIONS.md",
        "SECURITY.md",
        "THIRD_PARTY_NOTICES.md",
        "SOURCEFORGE_DESCRIPTION.md",
        "RELEASE_CHECKLIST.md",
        "release_metadata.json",
    ):
        assert (DIST_DOCS / name).is_file(), f"Missing {name}"
    for name in vd.REQUIRED_RELEASE_FILES:
        assert (RELEASE_DIR / name).is_file(), f"Missing staged {name}"
    assert (RELEASE_DIR / "distribution_verification.json").is_file()


def test_02_installer_checksum_matches():
    inst = RELEASE_DIR / "ConvFormer-Nano-Setup-v1.0.0-x64.exe"
    assert _sha256(inst) == vd.EXPECTED_INSTALLER_SHA256


def test_03_installer_size_matches():
    inst = RELEASE_DIR / "ConvFormer-Nano-Setup-v1.0.0-x64.exe"
    assert inst.stat().st_size == vd.EXPECTED_INSTALLER_SIZE


def test_04_all_payload_files_inventoried():
    inv = json.loads((RELEASE_DIR / "full_payload_inventory.json").read_text(encoding="utf-8"))
    assert inv["total_file_count"] == 3768
    assert len(inv["files"]) == 3768
    assert inv["total_uncompressed_bytes"] == 1055063668
    assert "cannot independently establish historical build provenance" in inv["provenance_disclosure"]


def test_05_missing_payload_file_detected(tmp_path):
    pdir = tmp_path / "payload"
    pdir.mkdir()
    (pdir / "a.txt").write_text("hello", encoding="utf-8")
    (pdir / "b.txt").write_text("world", encoding="utf-8")
    inv = brm.build_inventory(pdir, source_commit="abc123")
    (pdir / "b.txt").unlink()
    cmp_res = brm.compare_against_inventory(pdir, inv)
    assert cmp_res["status"] == "FAIL"
    assert cmp_res["missing"] == ["b.txt"]


def test_06_modified_payload_file_detected(tmp_path):
    pdir = tmp_path / "payload"
    pdir.mkdir()
    (pdir / "a.txt").write_text("hello", encoding="utf-8")
    inv = brm.build_inventory(pdir, source_commit="abc123")
    (pdir / "a.txt").write_text("HELLO", encoding="utf-8")
    cmp_res = brm.compare_against_inventory(pdir, inv)
    assert cmp_res["status"] == "FAIL"
    assert len(cmp_res["mismatched"]) == 1


def test_07_unexpected_payload_file_detected(tmp_path):
    pdir = tmp_path / "payload"
    pdir.mkdir()
    (pdir / "a.txt").write_text("hello", encoding="utf-8")
    inv = brm.build_inventory(pdir, source_commit="abc123")
    (pdir / "extra.tmp").write_text("x", encoding="utf-8")
    (pdir / "Uninstall.exe").write_bytes(b"mz")
    cmp_res = brm.compare_against_inventory(pdir, inv, allow_installer_files=True)
    assert cmp_res["status"] == "FAIL"
    assert cmp_res["unexpected"] == ["extra.tmp"]
    assert cmp_res["installer_generated_present"] == ["Uninstall.exe"]


def test_08_release_metadata_valid_json():
    meta = json.loads((RELEASE_DIR / "release_metadata.json").read_text(encoding="utf-8"))
    for key in (
        "product_name",
        "version",
        "architecture",
        "platform",
        "installer_filename",
        "installer_size_bytes",
        "installer_sha256",
        "model_size_bytes",
        "model_sha256",
        "source_commit",
        "build_date",
        "release_status",
        "offline_supported",
        "digital_signature_present",
        "production_approved",
        "public_distribution_approved",
        "target_laptop_benchmark_passed",
        "clean_installation_passed",
        "license_review_completed",
        "acceptance_tests_completed",
    ):
        assert key in meta, f"Missing metadata key: {key}"


def test_09_docs_contain_correct_version():
    for name in ("README.md", "RELEASE_NOTES.md", "INSTALLATION_GUIDE.md", "MODEL_CARD.md"):
        assert "1.0.0" in (DIST_DOCS / name).read_text(encoding="utf-8")


def test_10_no_hardcoded_credentials():
    patterns = (re.compile(r"ghp_[A-Za-z0-9]{20,}"), re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), re.compile(r"AIza[0-9A-Za-z\-_]{30,}"), re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"))
    for folder in (DIST_DOCS, RELEASE_DIR):
        for p in folder.iterdir():
            if p.is_file() and p.suffix.lower() in (".md", ".txt", ".json"):
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for rx in patterns:
                    assert not rx.search(txt), f"Credential pattern in {p}"


def test_11_no_private_development_paths_in_public_docs():
    for folder in (DIST_DOCS, RELEASE_DIR):
        for p in folder.iterdir():
            if p.is_file() and p.suffix.lower() in (".md", ".txt", ".json"):
                txt = p.read_text(encoding="utf-8", errors="ignore")
                assert not re.search(r"C:\\\\?Users\\\\?haric", txt, re.IGNORECASE), f"Private path in {p}"


def test_12_no_personal_databases():
    assert not list(RELEASE_DIR.rglob("*.db"))
    assert not list(RELEASE_DIR.rglob("*.sqlite"))


def test_13_no_personal_forensic_reports():
    assert not list(RELEASE_DIR.rglob("*.pdf"))


def test_14_no_training_checkpoints():
    assert not list(RELEASE_DIR.rglob("*.pt"))
    assert not list(RELEASE_DIR.rglob("*.pth"))


def test_15_model_card_metrics_consistent():
    mc = (RELEASE_DIR / "MODEL_CARD.md").read_text(encoding="utf-8")
    for tok in ("40,763,624", "155.43 MiB", "101.52 MiB", "34.68%", "3,518", "79.7777%", "80.7405%", "73.1381%", "177 / 177", "0.74", "0.58", "0.88", "0.48"):
        assert tok in mc, f"Missing metric {tok} in MODEL_CARD.md"
    assert "NOT class-specific gradient-based Grad-CAM" in mc


def test_16_academic_disclaimer_exists():
    rn = (RELEASE_DIR / "RELEASE_NOTES.txt").read_text(encoding="utf-8")
    rm = (RELEASE_DIR / "README.txt").read_text(encoding="utf-8")
    assert "academic demonstration" in rm.lower()
    assert "production_approved=false" in rn.lower()


def test_17_production_approval_remains_false():
    meta = json.loads((RELEASE_DIR / "release_metadata.json").read_text(encoding="utf-8"))
    assert meta["production_approved"] is False


def test_18_public_distribution_approval_remains_false():
    meta = json.loads((RELEASE_DIR / "release_metadata.json").read_text(encoding="utf-8"))
    assert meta["public_distribution_approved"] is False


def test_19_license_review_status_explicit():
    meta = json.loads((RELEASE_DIR / "release_metadata.json").read_text(encoding="utf-8"))
    assert meta["license_review_completed"] is False
    assert meta["application_license"] == "PENDING"
    tp = (RELEASE_DIR / "THIRD_PARTY_NOTICES.txt").read_text(encoding="utf-8")
    assert "libx264" in tp and "libx265" in tp


def test_20_existing_installer_remains_unchanged():
    assert INSTALLER_SRC.is_file()
    assert INSTALLER_SRC.stat().st_size == vd.EXPECTED_INSTALLER_SIZE
    assert _sha256(INSTALLER_SRC) == vd.EXPECTED_INSTALLER_SHA256


def test_21_no_automatic_upload_behavior():
    for s in ("prepare_distribution.py", "verify_distribution.py", "build_release_manifest.py"):
        code = (REPO_ROOT / "scripts" / s).read_text(encoding="utf-8").lower()
        for tok in ("urllib.request", "requests.post", "requests.put", "ftplib", "paramiko", "scp", "sftp", "sourceforge.net/projects"):
            assert tok not in code, f"Unexpected network/upload token {tok} in {s}"


def test_22_release_candidate_status_preserved():
    meta = json.loads((RELEASE_DIR / "release_metadata.json").read_text(encoding="utf-8"))
    assert meta["release_status"] == "release_candidate"


def test_23_missing_acceptance_evidence_blocks_release():
    ver = json.loads((RELEASE_DIR / "distribution_verification.json").read_text(encoding="utf-8"))
    assert len(ver["public_release_blockers"]) >= 4
    assert ver["phase_11d_outstanding"]["clean_windows_install_without_python"] == "PENDING"
    assert ver["phase_11d_outstanding"]["target_i5_1135g7_benchmark"] == "PENDING"


def test_24_sha256_manifest_reproducible():
    s1 = pd.build_sha256sums(RELEASE_DIR)
    s2 = pd.build_sha256sums(RELEASE_DIR)
    assert s1 == s2
    assert s1 == (RELEASE_DIR / "SHA256SUMS.txt").read_text(encoding="utf-8")


def test_25_release_verification_works_offline(monkeypatch):
    def _block(*a, **kw):
        raise OSError("Network disabled for offline test")

    monkeypatch.setattr(socket, "create_connection", _block)
    rep = vd.verify_release_dir(RELEASE_DIR, write_report=False)
    assert rep["passed"] is True, rep["errors"]
