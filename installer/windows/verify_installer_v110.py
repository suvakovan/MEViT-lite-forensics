"""Verify compiled ConvFormer-Nano v1.1.0 NSIS installer while asserting v1.0.0 stays intact."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INSTALLER = REPO_ROOT / "dist" / "v1.1.0" / "installer" / "ConvFormer-Nano-Setup-v1.1.0-x64.exe"
V110_BUILD_REPORT = REPO_ROOT / "dist" / "v1.1.0" / "phase12g_build_report.json"
V100_INSTALLER = REPO_ROOT / "dist" / "installer" / "ConvFormer-Nano-Setup-v1.0.0-x64.exe"
EXPECTED_V100_SHA = "5ad166faf622ea2cb8c6830132d7325f7ddf4ceee1ed4d2a322a6f2c5a1c21c9"
MAKENSIS = Path(r"C:\Program Files (x86)\NSIS\makensis.exe")


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_pe(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        dos = f.read(64)
        if len(dos) < 64 or dos[:2] != b"MZ":
            return {"valid_pe": False}
        pe_off = struct.unpack_from("<I", dos, 0x3C)[0]
        f.seek(pe_off)
        if f.read(4) != b"PE\x00\x00":
            return {"valid_pe": False}
        machine = struct.unpack("<H", f.read(2))[0]
        return {"valid_pe": True, "machine_hex": hex(machine)}


def _read_ver(path: Path) -> dict[str, Any]:
    cmd = (
        f"(Get-Item -LiteralPath '{path}').VersionInfo | "
        "Select-Object ProductName,FileDescription,FileVersion,ProductVersion,CompanyName,OriginalFilename | ConvertTo-Json"
    )
    return json.loads(subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd], text=True, timeout=10))


def verify_v110_installer(installer_path: Path, *, dict_size_mb: int = 64, build_seconds: float | None = None) -> dict[str, Any]:
    errors: list[str] = []
    if not installer_path.is_file():
        raise FileNotFoundError(f"Installer missing: {installer_path}")
    inst_bytes = installer_path.stat().st_size
    if inst_bytes == 0:
        errors.append("Installer is empty")
    pe = _check_pe(installer_path)
    if not pe.get("valid_pe"):
        errors.append(f"Invalid PE header: {pe}")
    ver = _read_ver(installer_path)
    if ver.get("ProductName") != "ConvFormer-Nano" or ver.get("FileVersion") != "1.1.0.0":
        errors.append(f"Unexpected installer version metadata: {ver}")

    inst_sha = _sha256_file(installer_path)
    (installer_path.parent / "ConvFormer-Nano-Setup-v1.1.0-x64_SHA256.txt").write_text(
        f"{inst_sha}  {installer_path.name}\n", encoding="utf-8"
    )

    b11 = json.loads(V110_BUILD_REPORT.read_text(encoding="utf-8"))
    orig_bytes = int(b11["total_dist_bytes"])
    v100_intact = V100_INSTALLER.is_file() and _sha256_file(V100_INSTALLER) == EXPECTED_V100_SHA
    if not v100_intact:
        errors.append("Previous v1.0.0 installer missing or modified!")

    nsis_ver = subprocess.check_output([str(MAKENSIS), "/VERSION"], text=True, timeout=10).strip()
    report = {
        "schema_version": 1,
        "phase": "12G",
        "product": "ConvFormer-Nano",
        "version": "1.1.0",
        "installer_name": installer_path.name,
        "installer_path": str(installer_path.relative_to(REPO_ROOT).as_posix()),
        "nsis_version": nsis_ver,
        "compression": f"/SOLID lzma (dict={dict_size_mb} MB)",
        "signed": False,
        "signing_note": "Unsigned installer (no digital certificate fabricated).",
        "original_dist_bytes": orig_bytes,
        "installer_bytes": inst_bytes,
        "installer_mib": round(inst_bytes / (1024**2), 2),
        "compression_ratio": round(orig_bytes / inst_bytes, 3) if inst_bytes else 0.0,
        "size_reduction_pct": round((1.0 - inst_bytes / orig_bytes) * 100.0, 2) if orig_bytes else 0.0,
        "under_400_mib_target": (inst_bytes / (1024**2)) < 400.0,
        "build_duration_sec": build_seconds,
        "installer_sha256": inst_sha,
        "pe_header": pe,
        "version_info": ver,
        "payload_file_count": int(b11["packaged_file_count"]),
        "model_int8_sha256": b11["model_checks"]["mevit_int8.onnx"]["sha256"],
        "previous_v100_installer_intact": v100_intact,
        "real_install_test_status": "PENDING_MANUAL",
        "errors": errors,
        "passed": len(errors) == 0,
    }
    (installer_path.parent / "installer_build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--installer", type=Path, default=DEFAULT_INSTALLER)
    p.add_argument("--dict-size-mb", type=int, default=64)
    p.add_argument("--build-seconds", type=float, default=None)
    args = p.parse_args()
    rep = verify_v110_installer(args.installer, dict_size_mb=args.dict_size_mb, build_seconds=args.build_seconds)
    print(json.dumps({k: rep[k] for k in ("version", "installer_mib", "installer_sha256", "under_400_mib_target", "previous_v100_installer_intact", "passed", "errors")}, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
