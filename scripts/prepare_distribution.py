"""Prepare controlled offline release directory dist/release/v1.0.0/ (Phase 11E).

100% offline. Never uploads to SourceForge, GitHub Releases, or any external host.
Does not modify the existing standalone executable, installer, model, or user data.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_release_manifest as brm
from scripts import verify_distribution as vd

DIST_DOCS_DIR = REPO_ROOT / "distribution"
INSTALLER_SRC = REPO_ROOT / "dist" / "installer" / "ConvFormer-Nano-Setup-v1.0.0-x64.exe"
PAYLOAD_DIR = REPO_ROOT / "dist" / "ConvFormer-Nano"
RELEASE_DIR = REPO_ROOT / "dist" / "release" / "v1.0.0"

EXPECTED_INSTALLER_SIZE = 362379087
EXPECTED_INSTALLER_SHA256 = "5ad166faf622ea2cb8c6830132d7325f7ddf4ceee1ed4d2a322a6f2c5a1c21c9"

DOC_STAGE_MAP = (
    ("README.md", "README.txt"),
    ("RELEASE_NOTES.md", "RELEASE_NOTES.txt"),
    ("INSTALLATION_GUIDE.md", "INSTALLATION_GUIDE.txt"),
    ("SYSTEM_REQUIREMENTS.md", "SYSTEM_REQUIREMENTS.txt"),
    ("PRIVACY_NOTICE.md", "PRIVACY_NOTICE.txt"),
    ("MODEL_CARD.md", "MODEL_CARD.md"),
    ("THIRD_PARTY_NOTICES.md", "THIRD_PARTY_NOTICES.txt"),
    ("release_metadata.json", "release_metadata.json"),
)


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_sha256sums(release_dir: Path) -> str:
    """Return reproducible sorted SHA256SUMS content for all files except SHA256SUMS.txt and verification JSON."""
    excluded = {"SHA256SUMS.txt", "distribution_verification.json"}
    lines: list[str] = []
    for f in sorted(p for p in release_dir.iterdir() if p.is_file() and p.name not in excluded):
        lines.append(f"{_sha256_file(f)}  {f.name}")
    return "\n".join(lines) + "\n"


def prepare_release(
    *,
    release_dir: Path = RELEASE_DIR,
    installer_src: Path = INSTALLER_SRC,
    payload_dir: Path = PAYLOAD_DIR,
    docs_dir: Path = DIST_DOCS_DIR,
    compare_installed_dir: Path | None = None,
) -> dict:
    if not installer_src.is_file():
        raise FileNotFoundError(f"Installer not found: {installer_src}")

    inst_size = installer_src.stat().st_size
    inst_sha = _sha256_file(installer_src)
    if inst_size != EXPECTED_INSTALLER_SIZE:
        raise RuntimeError(f"Installer size mismatch: got {inst_size}, expected {EXPECTED_INSTALLER_SIZE}")
    if inst_sha != EXPECTED_INSTALLER_SHA256:
        raise RuntimeError(f"Installer SHA-256 mismatch: got {inst_sha}, expected {EXPECTED_INSTALLER_SHA256}")

    release_dir.mkdir(parents=True, exist_ok=True)

    # Copy installer byte-for-byte without touching source
    dst_installer = release_dir / installer_src.name
    shutil.copy2(installer_src, dst_installer)

    # Copy public release documentation
    for src_name, dst_name in DOC_STAGE_MAP:
        src_path = docs_dir / src_name
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing distribution document: {src_path}")
        shutil.copy2(src_path, release_dir / dst_name)

    # Generate complete per-file SHA-256 inventory of Phase 11B standalone distribution
    inv = brm.build_inventory(payload_dir)
    if compare_installed_dir is not None:
        inv["installed_comparison"] = brm.compare_against_inventory(
            compare_installed_dir, inv, allow_installer_files=True
        )
    (release_dir / "full_payload_inventory.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")

    # Deterministic reproducible SHA256SUMS.txt
    sums_text = build_sha256sums(release_dir)
    (release_dir / "SHA256SUMS.txt").write_text(sums_text, encoding="utf-8")

    # Verify full staged release directory
    verification = vd.verify_release_dir(release_dir, payload_dir=payload_dir, docs_dir=docs_dir)
    return verification


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release-dir", type=Path, default=RELEASE_DIR)
    p.add_argument("--compare-installed", action="store_true", help="Compare against %LOCALAPPDATA%\\Programs\\ConvFormer-Nano if present.")
    args = p.parse_args()
    inst_dir = brm.DEFAULT_INSTALLED if args.compare_installed else None
    rep = prepare_release(release_dir=args.release_dir, compare_installed_dir=inst_dir)
    print(json.dumps(rep, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
