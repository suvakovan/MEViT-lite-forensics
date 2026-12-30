"""Verify version-isolated dist/v1.1.0/ConvFormer-Nano/ and emit full SHA-256 inventory."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_APP_DIR = REPO_ROOT / "dist" / "v1.1.0" / "ConvFormer-Nano"
MODEL_FILES = (
    "mevit_int8.onnx",
    "gradcam_tail.pt.gz",
    "model_bundle_meta.json",
    "calibrated_threshold.json",
    "validated.json",
)
FORBIDDEN_TOKENS = ("torch", "torchvision", "torchaudio", "timm", "albumentations", "cuda", "cudnn", "onnxruntime_gpu", "jupyter", "notebook", "ipython", "kaggle", "pytest")
FORBIDDEN_FILES = ("local_outputs.db", "kaggle.json", ".env", "secrets.toml")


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
        return {"valid_pe": True, "machine_hex": hex(machine), "is_x64": machine == 0x8664}


def _read_version_info(path: Path) -> dict[str, Any]:
    cmd = (
        f"(Get-Item -LiteralPath '{path}').VersionInfo | "
        "Select-Object ProductName,FileDescription,FileVersion,ProductVersion,CompanyName,OriginalFilename | ConvertTo-Json"
    )
    return json.loads(subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd], text=True, timeout=10))


def verify_v110_build(app_dir: Path, *, build_seconds: float | None = None) -> dict[str, Any]:
    app_dir = app_dir.resolve()
    exe_path = app_dir / "ConvFormer-Nano.exe"
    internal = app_dir / "_internal"
    out_root = app_dir.parent
    errors: list[str] = []

    if not exe_path.is_file() or not internal.is_dir():
        raise FileNotFoundError(f"Missing v1.1.0 executable or _internal: {app_dir}")

    pe = _check_pe(exe_path)
    if not pe.get("valid_pe") or not pe.get("is_x64"):
        errors.append(f"Invalid x64 PE executable: {pe}")
    ver = _read_version_info(exe_path)
    if ver.get("FileVersion") != "1.1.0.0" or ver.get("ProductName") != "ConvFormer-Nano":
        errors.append(f"Unexpected exe version metadata: {ver}")

    # Verify all 5 model bundle artifacts
    model_checks: dict[str, dict[str, Any]] = {}
    for fname in MODEL_FILES:
        src = REPO_ROOT / "checkpoints" / "onnx" / fname
        dst = internal / "checkpoints" / "onnx" / fname
        if not dst.is_file():
            errors.append(f"Missing model artifact: {fname}")
            model_checks[fname] = {"ok": False}
            continue
        ss, ds = _sha256_file(src), _sha256_file(dst)
        ok = ss == ds
        if not ok:
            errors.append(f"SHA mismatch for {fname}")
        model_checks[fname] = {"ok": ok, "sha256": ds, "bytes": dst.stat().st_size}

    required = {
        "streamlit_static": (internal / "streamlit" / "static" / "index.html").is_file(),
        "schema_sql": (internal / "src" / "db" / "schema.sql").is_file(),
        "app_ico": (internal / "desktop" / "assets" / "app.ico").is_file(),
        "logo_png": (internal / "desktop" / "assets" / "logo.png").is_file(),
        "cpu_profiles_py": (internal / "src" / "runtime" / "cpu_profiles.py").is_file(),
        "onnxruntime_dll": any(internal.glob("onnxruntime/capi/*.dll")),
        "mediapipe_models": any(internal.glob("mediapipe/**/*.tflite")) or any(internal.glob("mediapipe/**/*.binarypb")),
        "webview_dir": (internal / "webview").is_dir(),
    }
    for k, ok in required.items():
        if not ok:
            errors.append(f"Missing required asset: {k}")

    # Full file inventory + forbidden check
    all_files = sorted(p for p in app_dir.rglob("*") if p.is_file())
    inventory: list[dict[str, Any]] = []
    forbidden_hits: list[str] = []
    total_bytes = 0
    for p in all_files:
        rel_app = p.relative_to(app_dir).as_posix()
        sz = p.stat().st_size
        total_bytes += sz
        digest = _sha256_file(p)
        inventory.append({"path": rel_app, "bytes": sz, "sha256": digest})
        rel_in = p.relative_to(internal).as_posix().lower() if p.is_relative_to(internal) else p.name.lower()
        top = rel_in.split("/", 1)[0]
        if any(top == tok or top.startswith(tok + "-") or top.startswith(tok + ".") for tok in FORBIDDEN_TOKENS):
            forbidden_hits.append(rel_in)
        if p.name.lower() in FORBIDDEN_FILES or p.suffix.lower() in (".db", ".sqlite", ".key"):
            forbidden_hits.append(rel_in)
        elif p.suffix.lower() == ".pem" and rel_in != "certifi/cacert.pem":
            forbidden_hits.append(rel_in)
    if forbidden_hits:
        errors.append(f"Forbidden files present: {forbidden_hits[:10]}")

    # Isolated --dry-run-check outside repository
    dry_out: dict[str, Any] = {}
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONPATH", "PYTHONHOME")}
    with tempfile.TemporaryDirectory(prefix="cfn_v110_dry_") as td:
        env["CONVFORMER_DATA_DIR"] = str(Path(td) / "user_data")
        dj = Path(td) / "dry.json"
        pr = subprocess.run([str(exe_path), "--dry-run-check", "--out", str(dj)], cwd=td, env=env, timeout=90, check=False)
        if dj.is_file():
            dry_out = json.loads(dj.read_text(encoding="utf-8"))
        if pr.returncode != 0 or not dry_out.get("is_frozen") or not dry_out.get("bundle_ready"):
            errors.append(f"Frozen dry-run failed: rc={pr.returncode} out={dry_out}")

    exe_sha = _sha256_file(exe_path)
    manifest_lines = [f"{exe_sha}  ConvFormer-Nano.exe"]
    for fname in MODEL_FILES:
        if model_checks[fname].get("ok"):
            manifest_lines.append(f"{model_checks[fname]['sha256']}  _internal/checkpoints/onnx/{fname}")
    manifest_path = out_root / "ConvFormer-Nano_SHA256_MANIFEST.txt"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    inv_path = out_root / "full_payload_inventory_v1.1.0.json"
    inv_path.write_text(
        json.dumps(
            {
                "version": "1.1.0",
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "total_files": len(inventory),
                "total_bytes": total_bytes,
                "files": inventory,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    report = {
        "schema_version": 1,
        "phase": "12G",
        "product": "ConvFormer-Nano",
        "version": "1.1.0",
        "signed": False,
        "exe_path": str(exe_path.relative_to(REPO_ROOT).as_posix()),
        "exe_bytes": exe_path.stat().st_size,
        "exe_sha256": exe_sha,
        "total_dist_bytes": total_bytes,
        "total_dist_mib": round(total_bytes / (1024**2), 2),
        "packaged_file_count": len(all_files),
        "build_duration_sec": build_seconds,
        "pe_header": pe,
        "version_info": ver,
        "model_checks": model_checks,
        "required_checks": required,
        "dry_run": dry_out,
        "errors": errors,
        "passed": len(errors) == 0,
    }
    rep_path = out_root / "phase12g_build_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--app-dir", type=Path, default=DEFAULT_APP_DIR)
    p.add_argument("--build-seconds", type=float, default=None)
    args = p.parse_args()
    rep = verify_v110_build(args.app_dir, build_seconds=args.build_seconds)
    print(json.dumps({k: rep[k] for k in ("version", "exe_bytes", "exe_sha256", "total_dist_mib", "packaged_file_count", "passed", "errors")}, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
