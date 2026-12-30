"""Generate an unsigned candidate update manifest from reviewed release metadata.

Refuses to mark a manifest publish-ready unless all required release approvals are true.
Never uploads anything and never generates signing keys.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.updates.config import OFFICIAL_DOCS_URL, SUPPORTED_PLATFORM, TRUSTED_DOWNLOAD_HOSTS
from src.updates.manifest import parse_manifest_json, validate_https_url


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_candidate_manifest(
    *,
    metadata_path: Path,
    installer_path: Path,
    download_url: str | None = None,
    release_notes_url: str | None = None,
    changes: list[str] | None = None,
    ttl_days: int = 30,
    for_production: bool = False,
) -> dict:
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not installer_path.is_file():
        raise FileNotFoundError(f"Installer not found: {installer_path}")

    actual_size = installer_path.stat().st_size
    actual_sha = _sha256_file(installer_path)
    if actual_size != int(meta["installer_size_bytes"]):
        raise RuntimeError(f"Installer size mismatch: {actual_size} != {meta['installer_size_bytes']}")
    if actual_sha != str(meta["installer_sha256"]).lower():
        raise RuntimeError(f"Installer SHA-256 mismatch: {actual_sha} != {meta['installer_sha256']}")

    if download_url is not None:
        validate_https_url(download_url, allowed_hosts=TRUSTED_DOWNLOAD_HOSTS)
    if release_notes_url is not None:
        validate_https_url(release_notes_url, allowed_hosts=TRUSTED_DOWNLOAD_HOSTS)

    if for_production:
        required_true = (
            "public_distribution_approved",
            "license_review_completed",
            "acceptance_tests_completed",
            "clean_installation_passed",
            "target_laptop_benchmark_passed",
        )
        missing = [k for k in required_true if meta.get(k) is not True]
        if missing:
            raise RuntimeError(f"Refusing to produce publish-ready manifest; missing approvals: {missing}")

    now = datetime.now(timezone.utc)
    manifest = {
        "schema_version": 1,
        "product": meta["product_name"],
        "version": meta["version"],
        "platform": SUPPORTED_PLATFORM,
        "channel": "stable",
        "release_status": meta["release_status"],
        "release_date": meta.get("build_date") if for_production else None,
        "installer_filename": installer_path.name,
        "installer_size_bytes": actual_size,
        "sha256": actual_sha,
        "download_url": download_url,
        "release_notes_url": release_notes_url,
        "documentation_url": OFFICIAL_DOCS_URL,
        "public_distribution_approved": bool(meta.get("public_distribution_approved", False)),
        "minimum_supported_version": None,
        "changes": list(changes or []),
        "issued_at": now.isoformat() if for_production else None,
        "expires_at": (now + timedelta(days=ttl_days)).isoformat() if for_production else None,
    }
    parse_manifest_json(json.dumps(manifest), require_production_fields=for_production)
    return manifest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", type=Path, default=REPO_ROOT / "distribution" / "release_metadata.json")
    p.add_argument("--installer", type=Path, default=REPO_ROOT / "dist" / "installer" / "ConvFormer-Nano-Setup-v1.0.0-x64.exe")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--download-url", default=None)
    p.add_argument("--release-notes-url", default=None)
    p.add_argument("--for-production", action="store_true")
    args = p.parse_args()

    manifest = generate_candidate_manifest(
        metadata_path=args.metadata,
        installer_path=args.installer,
        download_url=args.download_url,
        release_notes_url=args.release_notes_url,
        for_production=args.for_production,
    )
    text = json.dumps(manifest, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
