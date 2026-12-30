"""Verify compiled ConvFormer-Nano NSIS installer and write build metrics report."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALLER_PATH = REPO_ROOT / "dist" / "installer" / "ConvFormer-Nano-Setup-v1.0.0-x64.exe"
PHASE11B_REPORT = REPO_ROOT / "dist" / "phase11b_build_report.json"
MAKENSIS = Path(r"C:\Program Files (x86)\NSIS\makensis.exe")


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_pe_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        dos = f.read(64)
        if len(dos) < 64 or dos[:2] != b"MZ":
            return {"valid_pe": False, "reason": "Missing MZ header"}
        pe_offset = struct.unpack_from("<I", dos, 0x3C)[0]
        f.seek(pe_offset)
        sig = f.read(4)
        if sig != b"PE\x00\x00":
            return {"valid_pe": False, "reason": "Missing PE signature"}
        machine = struct.unpack("<H", f.read(2))[0]
        return {"valid_pe": True, "machine_hex": hex(machine)}


def _read_file_version_info(path: Path) -> dict[str, str]:
    try:
        cmd = (
            f"(Get-Item -LiteralPath '{path}').VersionInfo | "
            "Select-Object ProductName,FileDescription,FileVersion,ProductVersion,CompanyName,OriginalFilename | ConvertTo-Json"
        )
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd], text=True, timeout=10)
        return json.loads(out)
    except Exception as exc:
        return {"error": str(exc)}


def _nsis_version() -> str:
    try:
        return subprocess.check_output([str(MAKENSIS), "/VERSION"], text=True, timeout=10).strip()
    except Exception:
        return "unknown"


def verify_installer(
    installer_path: Path = INSTALLER_PATH,
    *,
    dict_size_mb: int = 32,
    build_seconds: float | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    if not installer_path.is_file():
        raise FileNotFoundError(f"Installer not found: {installer_path}")
    inst_bytes = installer_path.stat().st_size
    if inst_bytes == 0:
        errors.append("Installer file is empty (0 bytes).")

    pe = _check_pe_header(installer_path)
    if not pe.get("valid_pe"):
        errors.append(f"Invalid Windows PE executable: {pe}")

    ver = _read_file_version_info(installer_path)
    if ver.get("ProductName") != "ConvFormer-Nano" or ver.get("FileVersion") != "1.0.0.0":
        errors.append(f"Unexpected installer version metadata: {ver}")

    inst_sha = _sha256_file(installer_path)
    sha_file = installer_path.parent / "ConvFormer-Nano-Setup-v1.0.0-x64_SHA256.txt"
    sha_file.write_text(f"{inst_sha}  {installer_path.name}\n", encoding="utf-8")

    p11b = json.loads(PHASE11B_REPORT.read_text(encoding="utf-8"))
    orig_bytes = int(p11b["total_dist_bytes"])
    ratio = orig_bytes / inst_bytes if inst_bytes > 0 else 0.0
    reduction_pct = (1.0 - (inst_bytes / orig_bytes)) * 100.0 if orig_bytes > 0 else 0.0

    # Verify Phase 11B exe & model still intact
    p11b_exe = REPO_ROOT / "dist" / "ConvFormer-Nano" / "ConvFormer-Nano.exe"
    p11b_intact = p11b_exe.is_file() and _sha256_file(p11b_exe) == p11b["exe_sha256"]
    if not p11b_intact:
        errors.append("Phase 11B standalone executable missing or modified.")

    report = {
        "schema_version": 1,
        "product": "ConvFormer-Nano",
        "version": "1.0.0",
        "installer_name": installer_path.name,
        "installer_path": str(installer_path.relative_to(REPO_ROOT).as_posix()),
        "nsis_version": _nsis_version(),
        "compression": f"/SOLID lzma (dict={dict_size_mb} MB)",
        "signed": False,
        "signing_note": "Unsigned installer (no digital certificate fabricated; SmartScreen may warn).",
        "original_dist_bytes": orig_bytes,
        "original_dist_mib": round(orig_bytes / (1024**2), 2),
        "installer_bytes": inst_bytes,
        "installer_mib": round(inst_bytes / (1024**2), 2),
        "compression_ratio": round(ratio, 3),
        "size_reduction_pct": round(reduction_pct, 2),
        "under_400_mib_target": bool((inst_bytes / (1024**2)) < 400.0),
        "build_duration_sec": build_seconds,
        "installer_sha256": inst_sha,
        "pe_header": pe,
        "version_info": ver,
        "phase11b_payload_file_count": int(p11b["packaged_file_count"]),
        "phase11b_intact": p11b_intact,
        "model_int8_sha256": p11b["model_checks"]["mevit_int8.onnx"]["sha256"],
        "real_install_test_status": "PENDING_PHASE_11D",
        "real_install_test_note": "Clean-machine isolated Windows install/launch/uninstall smoke test deferred to Phase 11D.",
        "errors": errors,
        "passed": len(errors) == 0,
    }
    report_path = installer_path.parent / "installer_build_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--installer", type=Path, default=INSTALLER_PATH)
    p.add_argument("--dict-size-mb", type=int, default=32)
    p.add_argument("--build-seconds", type=float, default=None)
    args = p.parse_args()
    rep = verify_installer(args.installer, dict_size_mb=args.dict_size_mb, build_seconds=args.build_seconds)
    print(json.dumps(rep, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
