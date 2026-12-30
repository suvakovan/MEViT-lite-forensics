"""Generate and verify a complete per-file SHA-256 inventory for dist/ConvFormer-Nano/.

Preserves the existing 6-entry critical-file manifest (dist/ConvFormer-Nano_SHA256_MANIFEST.txt)
unchanged. Explicitly discloses that a newly generated inventory records current bytes on disk
and cannot independently prove historical build provenance.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAYLOAD = REPO_ROOT / "dist" / "ConvFormer-Nano"
DEFAULT_INSTALLED = Path.home() / "AppData" / "Local" / "Programs" / "ConvFormer-Nano"
INSTALLER_GENERATED_FILES = frozenset(
    {
        "Uninstall.exe",
        ".convformer_install_owner",
        ".convformer_installed_files.txt",
    }
)


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def build_inventory(payload_dir: Path = DEFAULT_PAYLOAD, *, source_commit: str | None = None) -> dict[str, Any]:
    payload_dir = payload_dir.resolve()
    if not payload_dir.is_dir():
        raise FileNotFoundError(f"Payload directory not found: {payload_dir}")

    files = sorted(p for p in payload_dir.rglob("*") if p.is_file())
    entries: list[dict[str, Any]] = []
    total_bytes = 0
    for f in files:
        rel = f.relative_to(payload_dir).as_posix()
        size = f.stat().st_size
        total_bytes += size
        entries.append(
            {
                "relative_path": rel,
                "size_bytes": size,
                "sha256": _sha256_file(f),
            }
        )

    return {
        "schema_version": 1,
        "inventory_type": "complete_per_file_sha256",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": source_commit or _git_head(),
        "total_file_count": len(entries),
        "total_uncompressed_bytes": total_bytes,
        "total_uncompressed_mib": round(total_bytes / (1024**2), 2),
        "provenance_disclosure": (
            "This inventory was generated from current bytes on disk. "
            "A newly generated inventory cannot independently establish historical build provenance."
        ),
        "files": entries,
    }


def compare_against_inventory(
    target_dir: Path,
    inventory: dict[str, Any],
    *,
    allow_installer_files: bool = False,
) -> dict[str, Any]:
    """Compare a directory against an inventory, reporting missing, modified, and unexpected files."""
    target_dir = target_dir.resolve()
    if not target_dir.is_dir():
        return {
            "exists": False,
            "status": "PENDING",
            "missing": [],
            "mismatched": [],
            "unexpected": [],
            "installer_generated_present": [],
        }

    expected = {e["relative_path"]: e for e in inventory["files"]}
    actual_paths = sorted(p for p in target_dir.rglob("*") if p.is_file())
    actual_map: dict[str, Path] = {p.relative_to(target_dir).as_posix(): p for p in actual_paths}

    missing: list[str] = []
    mismatched: list[dict[str, Any]] = []
    unexpected: list[str] = []
    installer_generated: list[str] = []

    for rel, exp in expected.items():
        if rel not in actual_map:
            missing.append(rel)
            continue
        p = actual_map[rel]
        sz = p.stat().st_size
        digest = _sha256_file(p)
        if sz != exp["size_bytes"] or digest != exp["sha256"]:
            mismatched.append(
                {
                    "relative_path": rel,
                    "expected_size": exp["size_bytes"],
                    "actual_size": sz,
                    "expected_sha256": exp["sha256"],
                    "actual_sha256": digest,
                }
            )

    for rel in sorted(actual_map.keys()):
        if rel in expected:
            continue
        if allow_installer_files and rel in INSTALLER_GENERATED_FILES:
            installer_generated.append(rel)
        else:
            unexpected.append(rel)

    ok = not missing and not mismatched and not unexpected
    return {
        "exists": True,
        "status": "PASS" if ok else "FAIL",
        "expected_file_count": len(expected),
        "actual_file_count": len(actual_map),
        "missing": missing,
        "mismatched": mismatched,
        "unexpected": unexpected,
        "installer_generated_present": installer_generated,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--payload-dir", type=Path, default=DEFAULT_PAYLOAD)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "dist" / "release" / "v1.0.0" / "full_payload_inventory.json")
    p.add_argument("--compare-installed", type=Path, default=None)
    args = p.parse_args()

    inv = build_inventory(args.payload_dir)
    if args.compare_installed is not None:
        inv["installed_comparison"] = compare_against_inventory(
            args.compare_installed, inv, allow_installer_files=True
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(inv, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "total_file_count": inv["total_file_count"],
                "total_uncompressed_bytes": inv["total_uncompressed_bytes"],
                "installed_comparison_status": inv.get("installed_comparison", {}).get("status"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
