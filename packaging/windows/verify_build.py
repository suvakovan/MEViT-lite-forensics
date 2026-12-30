"""Post-build verifier and metrics generator for dist/ConvFormer-Nano/ (Phase 11B).

Verifies:
1. Standalone executable and _internal/ layout.
2. Exact SHA-256 preservation of all 5 model bundle artifacts.
3. Absence of forbidden packages (torch, CUDA, jupyter, kaggle, etc.) and personal data.
4. Presence of Streamlit frontend assets, MediaPipe models, PyWebView/WebView2 libs,
   ONNX Runtime CPU DLLs, schema.sql, app.ico, logo.png.
5. Launches ConvFormer-Nano.exe strictly from an isolated %TEMP% working directory
   outside the source repository with PYTHONPATH unset (--dry-run-check and --smoke-server-only).
6. Writes dist/phase11b_build_report.json and dist/ConvFormer-Nano_SHA256_MANIFEST.txt.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIST = REPO_ROOT / "dist" / "ConvFormer-Nano"
MODEL_FILES = (
    "mevit_int8.onnx",
    "gradcam_tail.pt.gz",
    "model_bundle_meta.json",
    "calibrated_threshold.json",
    "validated.json",
)
FORBIDDEN_DIR_TOKENS = (
    "torch",
    "torchvision",
    "torchaudio",
    "timm",
    "albumentations",
    "cuda",
    "cudnn",
    "onnxruntime_gpu",
    "jupyter",
    "notebook",
    "ipython",
    "kaggle",
    "pytest",
)
FORBIDDEN_FILENAMES = (
    "local_outputs.db",
    "kaggle.json",
    ".env",
    "secrets.toml",
)


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_distribution(app_dir: Path = DEFAULT_DIST, *, build_seconds: float | None = None) -> dict[str, Any]:
    app_dir = app_dir.resolve()
    exe_path = app_dir / "ConvFormer-Nano.exe"
    internal = app_dir / "_internal"
    errors: list[str] = []

    if not exe_path.is_file():
        raise FileNotFoundError(f"Missing standalone executable: {exe_path}")
    if not internal.is_dir():
        raise FileNotFoundError(f"Missing PyInstaller _internal directory: {internal}")

    # 1. File inventory & total size
    all_files = sorted(p for p in app_dir.rglob("*") if p.is_file())
    total_bytes = sum(p.stat().st_size for p in all_files)
    exe_bytes = exe_path.stat().st_size
    exe_sha = _sha256_file(exe_path)

    # 2. Verify all 5 model bundle artifacts match source SHA-256
    model_checks: dict[str, dict[str, Any]] = {}
    for fname in MODEL_FILES:
        src = REPO_ROOT / "checkpoints" / "onnx" / fname
        dst = internal / "checkpoints" / "onnx" / fname
        if not dst.is_file():
            errors.append(f"Missing model bundle file in _internal: {fname}")
            model_checks[fname] = {"ok": False, "reason": "missing"}
            continue
        src_sha = _sha256_file(src)
        dst_sha = _sha256_file(dst)
        ok = src_sha == dst_sha
        if not ok:
            errors.append(f"SHA-256 mismatch for {fname}: src={src_sha} dst={dst_sha}")
        model_checks[fname] = {"ok": ok, "sha256": dst_sha, "bytes": dst.stat().st_size}

    # 3. Required runtime assets inside _internal
    required_checks = {
        "streamlit_static": (internal / "streamlit" / "static" / "index.html").is_file(),
        "schema_sql": (internal / "src" / "db" / "schema.sql").is_file(),
        "streamlit_config": (internal / ".streamlit" / "config.toml").is_file(),
        "app_ico": (internal / "desktop" / "assets" / "app.ico").is_file(),
        "logo_png": (internal / "desktop" / "assets" / "logo.png").is_file(),
        "mediapipe_models": any(internal.glob("mediapipe/**/*.tflite")) or any(internal.glob("mediapipe/**/*.binarypb")),
        "onnxruntime_dll": any(internal.glob("onnxruntime/capi/*.dll")),
        "webview_assets": (internal / "webview").is_dir() and any((internal / "webview").rglob("*")),
    }
    for key, ok in required_checks.items():
        if not ok:
            errors.append(f"Missing required runtime asset check: {key}")

    # 4. Forbidden package / personal data scan
    forbidden_hits: list[str] = []
    for p in all_files:
        rel = p.relative_to(internal).as_posix().lower() if p.is_relative_to(internal) else p.name.lower()
        top_part = rel.split("/", 1)[0]
        if any(top_part == tok or top_part.startswith(tok + "-") or top_part.startswith(tok + ".") for tok in FORBIDDEN_DIR_TOKENS):
            forbidden_hits.append(rel)
        if p.name.lower() in FORBIDDEN_FILENAMES or p.suffix.lower() in (".db", ".sqlite", ".key"):
            forbidden_hits.append(rel)
        elif p.suffix.lower() == ".pem" and rel != "certifi/cacert.pem":
            # Allow only certifi's standard public root CA bundle; reject any other .pem
            forbidden_hits.append(rel)
    if forbidden_hits:
        errors.append(f"Forbidden/private files found in distribution (first 10): {forbidden_hits[:10]}")

    # 5. Execute ConvFormer-Nano.exe from isolated %TEMP% directory outside repository
    dry_run: dict[str, Any] = {}
    smoke: dict[str, Any] = {}
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONPATH", "PYTHONHOME")}
    with tempfile.TemporaryDirectory(prefix="convformer_exe_verify_") as td:
        td_path = Path(td).resolve()
        isolated_data = td_path / "user_data"
        env["CONVFORMER_DATA_DIR"] = str(isolated_data)

        dry_json = td_path / "dry_run.json"
        t0 = time.perf_counter()
        p_dry = subprocess.run(
            [str(exe_path), "--dry-run-check", "--out", str(dry_json)],
            cwd=str(td_path),
            env=env,
            timeout=90,
            check=False,
        )
        dry_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if dry_json.is_file():
            dry_run = json.loads(dry_json.read_text(encoding="utf-8"))
        if p_dry.returncode != 0 or not dry_run.get("is_frozen") or not dry_run.get("bundle_ready"):
            errors.append(f"Frozen --dry-run-check failed: rc={p_dry.returncode} out={dry_run}")

        smoke_json = td_path / "smoke.json"
        p_smoke = subprocess.run(
            [str(exe_path), "--smoke-server-only", "--out", str(smoke_json)],
            cwd=str(td_path),
            env=env,
            timeout=90,
            check=False,
        )
        if smoke_json.is_file():
            smoke = json.loads(smoke_json.read_text(encoding="utf-8"))
        if p_smoke.returncode != 0 or smoke.get("server_running_after_stop") is not False:
            errors.append(f"Frozen --smoke-server-only failed: rc={p_smoke.returncode} out={smoke}")

    # 6. Write SHA-256 manifest for key distribution files (exe + model bundle + top-level bins)
    manifest_lines = [f"{exe_sha}  ConvFormer-Nano.exe"]
    for fname in MODEL_FILES:
        if model_checks[fname].get("ok"):
            manifest_lines.append(f"{model_checks[fname]['sha256']}  _internal/checkpoints/onnx/{fname}")
    manifest_path = app_dir.parent / "ConvFormer-Nano_SHA256_MANIFEST.txt"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    # 7. Gather versions
    try:
        import PyInstaller

        pi_ver = PyInstaller.__version__
    except Exception:
        pi_ver = "unknown"

    report = {
        "schema_version": 1,
        "product": "ConvFormer-Nano",
        "version": "1.0.0",
        "packaging_mode": "pyinstaller_onedir",
        "pyinstaller_version": pi_ver,
        "python_version": platform.python_version(),
        "build_duration_sec": build_seconds,
        "exe_path": "dist/ConvFormer-Nano/ConvFormer-Nano.exe",
        "exe_bytes": exe_bytes,
        "exe_mib": round(exe_bytes / (1024**2), 2),
        "exe_sha256": exe_sha,
        "total_dist_bytes": total_bytes,
        "total_dist_mib": round(total_bytes / (1024**2), 2),
        "packaged_file_count": len(all_files),
        "model_onnx_mib": round(model_checks.get("mevit_int8.onnx", {}).get("bytes", 0) / (1024**2), 2),
        "model_checks": model_checks,
        "required_assets": required_checks,
        "forbidden_hits": forbidden_hits,
        "dry_run_check": {**dry_run, "elapsed_ms": round(dry_elapsed_ms, 2)},
        "smoke_server_only": smoke,
        "manifest_path": str(manifest_path.relative_to(REPO_ROOT).as_posix()),
        "target_cpu_note": "Built and verified on development laptop (i5-13450HX). Does NOT certify Intel Core i5-1135G7.",
        "errors": errors,
        "passed": len(errors) == 0,
    }
    report_path = app_dir.parent / "phase11b_build_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--app-dir", type=Path, default=DEFAULT_DIST)
    p.add_argument("--build-seconds", type=float, default=None)
    args = p.parse_args()
    rep = verify_distribution(args.app_dir, build_seconds=args.build_seconds)
    print(json.dumps(rep, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
