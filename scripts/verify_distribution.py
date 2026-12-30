"""Offline verifier for controlled release directory dist/release/v1.0.0/ (Phase 11E).

Never modifies release status flags or auto-completes Phase 11D manual checks.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_release_manifest as brm

RELEASE_DIR = REPO_ROOT / "dist" / "release" / "v1.0.0"
PAYLOAD_DIR = REPO_ROOT / "dist" / "ConvFormer-Nano"
DIST_DOCS_DIR = REPO_ROOT / "distribution"

REQUIRED_RELEASE_FILES = (
    "ConvFormer-Nano-Setup-v1.0.0-x64.exe",
    "SHA256SUMS.txt",
    "README.txt",
    "RELEASE_NOTES.txt",
    "INSTALLATION_GUIDE.txt",
    "SYSTEM_REQUIREMENTS.txt",
    "PRIVACY_NOTICE.txt",
    "MODEL_CARD.md",
    "THIRD_PARTY_NOTICES.txt",
    "release_metadata.json",
    "full_payload_inventory.json",
)
EXPECTED_INSTALLER_SIZE = 362379087
EXPECTED_INSTALLER_SHA256 = "5ad166faf622ea2cb8c6830132d7325f7ddf4ceee1ed4d2a322a6f2c5a1c21c9"
EXPECTED_MODEL_SHA256 = "49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240"

PRIVATE_PATTERNS = (
    (re.compile(r"C:\\\\?Users\\\\?haric", re.IGNORECASE), "private_username_path"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "github_token"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "github_pat"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{30,}"), "google_api_key"),
    (re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"), "private_key"),
)
TEXT_EXTS = frozenset({".md", ".txt", ".json"})

PHASE_11D_ITEMS = (
    "clean_windows_install_without_python",
    "physical_wifi_off_verification",
    "real_image_inference",
    "ai_generated_image_inference",
    "video_inference",
    "heatmap_and_ela_rendering",
    "pdf_export",
    "sqlite_history_persistence",
    "clean_application_shutdown",
    "repair_installation",
    "upgrade_testing",
    "safe_uninstallation",
    "target_i5_1135g7_benchmark",
    "full_payload_integrity_comparison",
)


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_release_dir(
    release_dir: Path = RELEASE_DIR,
    *,
    payload_dir: Path = PAYLOAD_DIR,
    docs_dir: Path = DIST_DOCS_DIR,
    write_report: bool = True,
) -> dict[str, Any]:
    errors: list[str] = []
    release_dir = release_dir.resolve()

    missing_files = [f for f in REQUIRED_RELEASE_FILES if not (release_dir / f).is_file()]
    if missing_files:
        errors.append(f"Missing required release files: {missing_files}")

    # Installer size & SHA-256
    inst = release_dir / "ConvFormer-Nano-Setup-v1.0.0-x64.exe"
    inst_size = inst.stat().st_size if inst.is_file() else 0
    inst_sha = _sha256_file(inst) if inst.is_file() else ""
    if inst_size != EXPECTED_INSTALLER_SIZE:
        errors.append(f"Installer size mismatch: {inst_size} != {EXPECTED_INSTALLER_SIZE}")
    if inst_sha != EXPECTED_INSTALLER_SHA256:
        errors.append(f"Installer SHA-256 mismatch: {inst_sha} != {EXPECTED_INSTALLER_SHA256}")

    # SHA256SUMS.txt verification
    sums_path = release_dir / "SHA256SUMS.txt"
    sums_ok = False
    if sums_path.is_file():
        sums_errors: list[str] = []
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            exp, name = line.split(None, 1)
            target = release_dir / name.strip()
            if not target.is_file():
                sums_errors.append(f"Missing file listed in SHA256SUMS.txt: {name}")
            elif _sha256_file(target) != exp.lower():
                sums_errors.append(f"Checksum mismatch in SHA256SUMS.txt: {name}")
        sums_ok = not sums_errors
        errors.extend(sums_errors)

    # release_metadata.json checks
    meta_path = release_dir / "release_metadata.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("release_status") != "release_candidate":
            errors.append(f"release_status must be 'release_candidate', got {meta.get('release_status')!r}")
        if meta.get("production_approved") is not False:
            errors.append("production_approved must remain false.")
        if meta.get("public_distribution_approved") is not False:
            errors.append("public_distribution_approved must remain false.")
        if meta.get("model_sha256") != EXPECTED_MODEL_SHA256:
            errors.append("release_metadata.json model_sha256 mismatch.")

    # Full payload inventory verification against payload_dir
    inv_path = release_dir / "full_payload_inventory.json"
    inv_check: dict[str, Any] = {"status": "PENDING"}
    installed_cmp: dict[str, Any] | None = None
    if inv_path.is_file():
        inv = json.loads(inv_path.read_text(encoding="utf-8"))
        inv_check = brm.compare_against_inventory(payload_dir, inv, allow_installer_files=False)
        if inv_check["status"] != "PASS":
            errors.append(
                f"Payload inventory mismatch: missing={len(inv_check['missing'])}, "
                f"mismatched={len(inv_check['mismatched'])}, unexpected={len(inv_check['unexpected'])}"
            )
        installed_cmp = inv.get("installed_comparison")

    # Privacy scan across staged docs & distribution/ source docs
    privacy_hits: list[str] = []
    for folder in (release_dir, docs_dir):
        if not folder.is_dir():
            continue
        for f in folder.iterdir():
            if f.is_file() and f.suffix.lower() in TEXT_EXTS:
                raw = f.read_text(encoding="utf-8", errors="ignore")
                for rx, label in PRIVATE_PATTERNS:
                    if rx.search(raw):
                        privacy_hits.append(f"{folder.name}/{f.name}:{label}")
    if privacy_hits:
        errors.append(f"Private/secret patterns found: {privacy_hits}")

    # Forbidden files inside release_dir
    forbidden_files = [
        p.name
        for p in release_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".db", ".sqlite", ".pt", ".pth", ".pem", ".key", ".env")
    ]
    if forbidden_files:
        errors.append(f"Forbidden files in release directory: {forbidden_files}")

    # Explicit Phase 11D tracking (never auto-mark passed)
    phase_11d_status: dict[str, str] = {item: "PENDING" for item in PHASE_11D_ITEMS}
    if isinstance(installed_cmp, dict) and installed_cmp.get("status") in ("PASS", "FAIL"):
        phase_11d_status["full_payload_integrity_comparison"] = installed_cmp["status"]

    public_release_blockers = [
        k for k in ("clean_installation_passed", "target_laptop_benchmark_passed", "license_review_completed", "acceptance_tests_completed")
        if meta.get(k) is not True
    ]

    total_release_bytes = sum(p.stat().st_size for p in release_dir.iterdir() if p.is_file())
    report = {
        "schema_version": 1,
        "product": "ConvFormer-Nano",
        "version": "1.0.0",
        "release_dir": str(release_dir.name),
        "installer_size_bytes": inst_size,
        "installer_sha256": inst_sha,
        "total_release_bytes": total_release_bytes,
        "total_release_mib": round(total_release_bytes / (1024**2), 2),
        "sha256sums_valid": sums_ok,
        "payload_inventory_check": {
            "status": inv_check.get("status"),
            "expected_file_count": inv_check.get("expected_file_count"),
            "actual_file_count": inv_check.get("actual_file_count"),
            "missing_count": len(inv_check.get("missing", [])),
            "mismatched_count": len(inv_check.get("mismatched", [])),
            "unexpected_count": len(inv_check.get("unexpected", [])),
        },
        "installed_comparison": (
            {
                "status": installed_cmp.get("status"),
                "expected_file_count": installed_cmp.get("expected_file_count"),
                "actual_file_count": installed_cmp.get("actual_file_count"),
                "missing_count": len(installed_cmp.get("missing", [])),
                "mismatched_count": len(installed_cmp.get("mismatched", [])),
                "unexpected_count": len(installed_cmp.get("unexpected", [])),
                "installer_generated_present": installed_cmp.get("installer_generated_present", []),
            }
            if isinstance(installed_cmp, dict)
            else None
        ),
        "privacy_hits": privacy_hits,
        "forbidden_files": forbidden_files,
        "release_status": meta.get("release_status"),
        "production_approved": meta.get("production_approved"),
        "public_distribution_approved": meta.get("public_distribution_approved"),
        "public_release_blockers": public_release_blockers,
        "phase_11d_outstanding": phase_11d_status,
        "errors": errors,
        "passed": len(errors) == 0,
    }
    if write_report:
        (release_dir / "distribution_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release-dir", type=Path, default=RELEASE_DIR)
    args = p.parse_args()
    rep = verify_release_dir(args.release_dir)
    print(json.dumps(rep, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
