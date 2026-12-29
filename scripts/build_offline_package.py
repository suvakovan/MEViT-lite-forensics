"""Build a local-only offline Windows CPU deployment archive with SHA-256 manifest.

Outputs:
    dist/MEViT_Offline_CPU_v1.0.zip
    dist/MEViT_Offline_CPU_v1.0_SHA256.txt

Verifies archive integrity, every included file hash, and extracts into a temporary
directory to confirm runtime completeness. Never uploads or commits the archive.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]

RUNTIME_FILES = (
    "app/__init__.py",
    "app/streamlit_app.py",
    "src/__init__.py",
    "src/data/__init__.py",
    "src/data/augmentations.py",
    "src/data/face_crop.py",
    "src/data/media.py",
    "src/data/validation.py",
    "src/db/__init__.py",
    "src/db/db_helper.py",
    "src/db/schema.sql",
    "src/explain/__init__.py",
    "src/explain/gradcam_ela.py",
    "src/explain/integrity.py",
    "src/explain/verdict.py",
    "src/export/__init__.py",
    "src/export/onnx_inference.py",
    "src/report/__init__.py",
    "src/report/pdf_generator.py",
    ".streamlit/config.toml",
    "requirements_local.txt",
    "start_windows.bat",
    "setup_windows.bat",
    "run_tests_windows.bat",
    "benchmark_windows.bat",
    "docs/INSTALLATION_WINDOWS.md",
    "docs/OFFLINE_OPERATION.md",
    "docs/TROUBLESHOOTING.md",
    "docs/PRIVACY.md",
    "checkpoints/onnx/mevit_int8.onnx",
    "checkpoints/onnx/gradcam_tail.pt.gz",
    "checkpoints/onnx/model_bundle_meta.json",
    "checkpoints/onnx/calibrated_threshold.json",
    "checkpoints/onnx/validated.json",
)

OFFLINE_README = """MEViT AI Face Forensics — Offline Windows CPU Package (v1.0 candidate)

Quick Start:
1. Extract this ZIP to a local non-OneDrive directory (e.g. C:\\MEViT-Offline\\).
2. Ensure 64-bit Python 3.12 is installed.
3. Run setup_windows.bat ONCE (internet required unless a local wheelhouse/ folder is present).
4. Disconnect Wi-Fi if desired.
5. Run start_windows.bat and open http://127.0.0.1:8501.

Note:
- Default runtime is 100% Torch-free, CUDA-free, and offline after dependency setup.
- Genuine gradient-based Grad-CAM is NOT included in the Torch-free runtime; the dashboard
  displays an honest Spatial Activation Heatmap instead.
- Check SHA256_MANIFEST.txt to verify file integrity.
"""


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_package(out_dir: Path | None = None) -> dict:
    dist_dir = (out_dir or (ROOT / "dist")).resolve()
    dist_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dist_dir / "MEViT_Offline_CPU_v1.0.zip"
    sha_txt_path = dist_dir / "MEViT_Offline_CPU_v1.0_SHA256.txt"

    missing = [rel for rel in RUNTIME_FILES if not (ROOT / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required runtime file(s) for packaging: {missing}")

    checksums: dict[str, str] = {}
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for rel in RUNTIME_FILES:
            src = ROOT / rel
            arcname = f"MEViT-Offline/{rel}"
            zf.write(src, arcname=arcname)
            checksums[rel] = _sha256_file(src)

        # Empty runtime dirs preserved via .gitkeep
        for keep in ("data/.gitkeep", "outputs/gradcam/.gitkeep", "outputs/ela/.gitkeep", "outputs/pdf/.gitkeep"):
            zf.writestr(f"MEViT-Offline/{keep}", b"")

        readme_bytes = OFFLINE_README.encode("utf-8")
        zf.writestr("MEViT-Offline/README_OFFLINE.txt", readme_bytes)
        checksums["README_OFFLINE.txt"] = sha256(readme_bytes).hexdigest()

        manifest_lines = [f"{digest}  {name}" for name, digest in sorted(checksums.items())]
        zf.writestr("MEViT-Offline/SHA256_MANIFEST.txt", ("\n".join(manifest_lines) + "\n").encode("utf-8"))

    # Verify archive integrity & extract to isolated temp dir
    verify_errors: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupted entry inside archive: {bad}")
        with tempfile.TemporaryDirectory() as td:
            extract_root = Path(td)
            zf.extractall(extract_root)
            for rel, expected_sha in checksums.items():
                extracted = extract_root / "MEViT-Offline" / rel
                if not extracted.is_file():
                    verify_errors.append(f"Missing after extract: {rel}")
                elif _sha256_file(extracted) != expected_sha:
                    verify_errors.append(f"SHA mismatch after extract: {rel}")

    if verify_errors:
        raise RuntimeError(f"Package verification failed: {verify_errors}")

    zip_sha = _sha256_file(zip_path)
    zip_bytes = zip_path.stat().st_size
    sha_txt_path.write_text(f"{zip_sha}  {zip_path.name}\n", encoding="utf-8")

    return {
        "zip_path": str(zip_path),
        "sha256_file": str(sha_txt_path),
        "zip_sha256": zip_sha,
        "zip_bytes": zip_bytes,
        "zip_mib": round(zip_bytes / (1024**2), 2),
        "included_files": len(checksums),
        "extraction_verified": True,
        "offline_install_note": (
            "Package supports offline runtime after one-time dependency installation. "
            "Fully network-free installation requires a separately prepared local Windows Python 3.12 wheelhouse/."
        ),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", type=Path, default=ROOT / "dist")
    args = p.parse_args()
    result = build_package(out_dir=args.out_dir)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
