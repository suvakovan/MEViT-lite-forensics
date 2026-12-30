"""Prepare private offline distribution package dist/release/v1.1.0/ (Phase 12G).

Preserves dist/release/v1.0.0/ untouched. Keeps production_approved=false and
public_distribution_approved=false and documents unresolved licensing blockers.
"""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
INSTALLER_SRC = REPO_ROOT / "dist" / "v1.1.0" / "installer" / "ConvFormer-Nano-Setup-v1.1.0-x64.exe"
INST_REPORT = REPO_ROOT / "dist" / "v1.1.0" / "installer" / "installer_build_report.json"
INVENTORY_SRC = REPO_ROOT / "dist" / "v1.1.0" / "full_payload_inventory_v1.1.0.json"
OUT_DIR = REPO_ROOT / "dist" / "release" / "v1.1.0"
ZIP_OUT = REPO_ROOT / "dist" / "release" / "ConvFormer-Nano-v1.1.0-Windows-x64.zip"


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_release_v110() -> dict:
    if not INSTALLER_SRC.is_file():
        raise FileNotFoundError(f"v1.1.0 installer missing: {INSTALLER_SRC}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    inst_rep = json.loads(INST_REPORT.read_text(encoding="utf-8"))

    # Copy standalone installer
    inst_dst = OUT_DIR / INSTALLER_SRC.name
    shutil.copy2(INSTALLER_SRC, inst_dst)

    # Copy full payload inventory
    shutil.copy2(INVENTORY_SRC, OUT_DIR / "full_payload_inventory_v1.1.0.json")

    # Copy/stage required release documentation (reusing existing Phase 11E + new v1.1.0 docs)
    doc_map = {
        "README.md": REPO_ROOT / "distribution" / "README.md",
        "RELEASE_NOTES.md": REPO_ROOT / "docs" / "V1_1_RELEASE_NOTES.md",
        "CHANGELOG.md": REPO_ROOT / "distribution" / "CHANGELOG.md",
        "INSTALLATION_GUIDE.md": REPO_ROOT / "distribution" / "INSTALLATION_GUIDE.md",
        "SYSTEM_REQUIREMENTS.md": REPO_ROOT / "distribution" / "SYSTEM_REQUIREMENTS.md",
        "MODEL_CARD.md": REPO_ROOT / "distribution" / "MODEL_CARD.md",
        "PRIVACY_NOTICE.md": REPO_ROOT / "distribution" / "PRIVACY_NOTICE.md",
        "KNOWN_LIMITATIONS.md": REPO_ROOT / "docs" / "PHASE12_LIMITATIONS.md",
        "THIRD_PARTY_NOTICES.md": REPO_ROOT / "distribution" / "THIRD_PARTY_NOTICES.md",
        "SECURITY.md": REPO_ROOT / "distribution" / "SECURITY.md",
        "RELEASE_CHECKLIST.md": REPO_ROOT / "distribution" / "RELEASE_CHECKLIST.md",
    }
    for dst_name, src_path in doc_map.items():
        if src_path.is_file():
            shutil.copy2(src_path, OUT_DIR / dst_name)

    try:
        commit_sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True, timeout=5).strip()
    except Exception:
        commit_sha = "unknown"

    meta = {
        "product_name": "ConvFormer-Nano",
        "version": "1.1.0",
        "previous_version": "1.0.0",
        "architecture": "QuantaConvViT (Compact MEViT-B4 + 3 frozen 5x5 SRM filters)",
        "platform": "Windows 10/11 x64",
        "installer_filename": inst_dst.name,
        "installer_size_bytes": inst_dst.stat().st_size,
        "installer_sha256": _sha256_file(inst_dst),
        "model_sha256": inst_rep["model_int8_sha256"],
        "source_commit": commit_sha,
        "build_date_utc": datetime.now(timezone.utc).isoformat(),
        "release_status": "release_candidate",
        "offline_supported": True,
        "digital_signature_present": False,
        "production_approved": False,
        "public_distribution_approved": False,
        "target_laptop_benchmark_passed": False,
        "open_blockers": [
            "PyAV/FFmpeg GPL codecs (libx264, libx265) and Apache-2.0 opencore-amr redistribution review",
            "Training dataset (FF++) model redistribution permission verification",
            "ConvFormer-Nano application license selection",
            "Windows Authenticode code signing (installer and executable are unsigned)",
            "Target Intel Core i5-1135G7 latency benchmark",
            "Clean-machine v1.1.0 installation test without Python",
            "Public distribution approval",
        ],
    }
    (OUT_DIR / "release_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Compute SHA256SUMS.txt over all files in OUT_DIR
    sum_lines = []
    for p in sorted(OUT_DIR.iterdir()):
        if p.is_file() and p.name not in ("SHA256SUMS.txt", "distribution_verification.json"):
            sum_lines.append(f"{_sha256_file(p)}  {p.name}")
    (OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")

    ver_report = {
        "version": "1.1.0",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(sum_lines) + 2,
        "installer_sha256_matches": meta["installer_sha256"] == inst_rep["installer_sha256"],
        "production_approved": False,
        "public_distribution_approved": False,
        "passed": meta["installer_sha256"] == inst_rep["installer_sha256"],
    }
    (OUT_DIR / "distribution_verification.json").write_text(json.dumps(ver_report, indent=2), encoding="utf-8")

    # Create internal offline ZIP archive (STORED for the already-LZMA-compressed exe!)
    with zipfile.ZipFile(ZIP_OUT, "w") as zf:
        for p in sorted(OUT_DIR.iterdir()):
            if p.is_file():
                ctype = zipfile.ZIP_STORED if p.suffix.lower() == ".exe" else zipfile.ZIP_DEFLATED
                zf.write(p, arcname=f"ConvFormer-Nano-v1.1.0/{p.name}", compress_type=ctype)

    return {
        "release_dir": str(OUT_DIR),
        "zip_path": str(ZIP_OUT),
        "zip_bytes": ZIP_OUT.stat().st_size,
        "zip_sha256": _sha256_file(ZIP_OUT),
        "installer_sha256": meta["installer_sha256"],
        "passed": ver_report["passed"],
    }


if __name__ == "__main__":
    print(json.dumps(prepare_release_v110(), indent=2))
