"""Build two separate, verified local-only offline Windows CPU packages.

Packages:
    A. dist/MEViT_Offline_App_v1.0.zip         (End-user offline application ONLY)
    B. dist/MEViT_Offline_Acceptance_v1.0.zip  (Engineering acceptance, tests & benchmarks)

Both archives include SHA256_MANIFEST.txt, a sidecar *_SHA256.txt checksum, and are
verified by extracting into a temporary directory completely outside the repository,
checking every file SHA-256, scanning for private/forbidden artifacts, and verifying
every file path referenced by packaged .bat launchers exists inside that package.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]

APP_PACKAGE_NAME = "MEViT_Offline_App_v1.0"
APP_EXTRACT_ROOT = "MEViT-Offline-App"

ACCEPTANCE_PACKAGE_NAME = "MEViT_Offline_Acceptance_v1.0"
ACCEPTANCE_EXTRACT_ROOT = "MEViT-Offline-Acceptance"

APP_FILES = (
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
    "setup_windows.bat",
    "start_windows.bat",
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

ACCEPTANCE_EXTRA_FILES = (
    "README.md",
    "CHANGELOG.md",
    "run_tests_windows.bat",
    "benchmark_windows.bat",
    "scripts/run_final_benchmark.py",
    "scripts/verify_offline.py",
    "scripts/evaluate_local_samples.py",
    "scripts/release_check.py",
    "scripts/build_offline_package.py",
    "tests/__init__.py",
    "tests/conftest.py",
    "tests/test_phase10_acceptance.py",
    "tests/test_phase10b_release_integrity.py",
    "tests/test_phase9a_fixes.py",
    "tests/test_phase9_app_modules.py",
    "tests/test_local.py",
    "docs/RESEARCH_RESULTS.md",
    "docs/METRICS_REFERENCE.json",
    "docs/EVALUATION_PROTOCOL.md",
    "docs/LIMITATIONS.md",
    "docs/ARCHITECTURE.md",
    "docs/APPLICATION_FLOW.md",
    "docs/TESTING.md",
    "docs/REPRODUCIBILITY.md",
    "docs/RELEASE_CHECKLIST.md",
    "docs/PHASE10_COMPLETION_REPORT.md",
)

EMPTY_DIR_KEEPERS = (
    "data/.gitkeep",
    "outputs/gradcam/.gitkeep",
    "outputs/ela/.gitkeep",
    "outputs/pdf/.gitkeep",
)

APP_README = """MEViT AI Face Forensics — End-User Offline Windows CPU Package (v1.0 candidate)

Quick Start:
1. Extract this ZIP to a local non-OneDrive directory (e.g. C:\\MEViT-Offline-App\\).
2. Ensure 64-bit Python 3.12 is installed.
3. Run setup_windows.bat ONCE (internet required unless a local wheelhouse\\ folder is present).
4. Disconnect Wi-Fi if desired.
5. Run start_windows.bat and open http://127.0.0.1:8501.

Note:
- Contains ONLY the offline end-user application runtime (no test/benchmark scripts).
- Default runtime is 100% Torch-free, CUDA-free, and offline after dependency setup.
- Genuine gradient-based Grad-CAM is NOT included in the Torch-free runtime; the dashboard
  displays an honest Spatial Activation Heatmap instead.
- Check SHA256_MANIFEST.txt to verify file integrity.
"""

ACCEPTANCE_README = """MEViT AI Face Forensics — Engineering Acceptance & Benchmark Package (v1.0 candidate)

Included:
- Complete offline end-user application runtime (same as MEViT_Offline_App_v1.0.zip).
- Acceptance launchers: run_tests_windows.bat, benchmark_windows.bat.
- Scripts: verify_offline.py, run_final_benchmark.py, evaluate_local_samples.py, release_check.py.
- Deployment pytest suites: test_phase10_acceptance.py, test_phase9a_fixes.py,
  test_phase9_app_modules.py, test_local.py.
- Full technical & research documentation and docs/METRICS_REFERENCE.json.

Usage (after setup_windows.bat):
- run_tests_windows.bat          Run full deployment pytest suite.
- benchmark_windows.bat          Run synthetic CPU benchmark.
- Real-image benchmark:          python scripts/run_final_benchmark.py --mode real_images --images_dir <dir>
- Simulated offline check:       python scripts/verify_offline.py
- Record manual Wi-Fi-off check: python scripts/verify_offline.py --record-physical-offline --confirm-manual-wifi-off
- Release readiness matrix:      python scripts/release_check.py

Note:
- Requires pytest (already included in requirements_local.txt or install manually if omitted).
- Never commit generated databases, reports, or authorized local face images.
"""

FORBIDDEN_ARCHIVE_SUFFIXES = (
    ".db",
    ".sqlite",
    ".db-wal",
    ".db-shm",
    ".pem",
    ".key",
    ".env",
)
FORBIDDEN_ARCHIVE_SEGMENTS = (
    "local_acceptance/",
    "acceptance_outputs/",
    "benchmark_outputs/",
    "release_outputs/",
    "dist/",
    "wheelhouse/",
    ".venv/",
    ".localenv/",
    "__pycache__/",
)
FORBIDDEN_TEXT_PATTERNS = (
    (re.compile(r"C:\\\\?Users\\\\?haric", re.IGNORECASE), "private_user_path"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "github_token"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "github_pat"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{30,}"), "google_api_key"),
    (re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"), "private_key"),
    (re.compile(r"kaggle\.com/datasets/[^\s\"']+token=", re.IGNORECASE), "temporary_kaggle_link"),
)
TEXT_EXTENSIONS = frozenset({".py", ".bat", ".toml", ".txt", ".md", ".json", ".sql", ".cfg", ".ini"})
BAT_REF_RE = re.compile(
    r"(?:scripts[\\/][A-Za-z0-9_.\-]+\.py|tests[\\/][A-Za-z0-9_.\-]+\.py|app[\\/][A-Za-z0-9_.\-]+\.py|"
    r"requirements_local\.txt|setup_windows\.bat|start_windows\.bat|run_tests_windows\.bat|benchmark_windows\.bat)"
)


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_manifest(manifest_text: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in manifest_text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"Malformed SHA256_MANIFEST line: {line!r}")
        entries[parts[1].strip()] = parts[0].lower()
    return entries


def check_launcher_references(extracted_root: Path) -> list[str]:
    """Ensure every relative file/script/test referenced by packaged .bat launchers exists."""
    errors: list[str] = []
    for bat in sorted(extracted_root.glob("*.bat")):
        text = bat.read_text(encoding="utf-8", errors="ignore")
        # Ignore echo lines so instructional messages do not look like executable dependencies
        code_lines = [ln for ln in text.splitlines() if not ln.lstrip().lower().startswith(("echo ", "rem ", "::"))]
        code = "\n".join(code_lines)
        for match in sorted(set(BAT_REF_RE.findall(code))):
            rel = match.replace("\\", "/")
            if not (extracted_root / rel).is_file():
                errors.append(f"{bat.name} references missing file: {rel}")
    return errors


def check_archive_privacy(zip_path: Path, extract_prefix: str) -> list[str]:
    """Scan archive member names and text entries for private/forbidden content."""
    errors: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if info.is_dir():
                continue
            rel = name[len(extract_prefix) + 1 :] if name.startswith(extract_prefix + "/") else name
            lower = rel.lower()

            if lower.endswith(FORBIDDEN_ARCHIVE_SUFFIXES):
                errors.append(f"Forbidden file suffix in archive: {rel}")
            if any(seg in lower for seg in FORBIDDEN_ARCHIVE_SEGMENTS):
                errors.append(f"Forbidden directory in archive: {rel}")
            if (lower.startswith("outputs/") or lower.startswith("data/")) and not lower.endswith("/.gitkeep"):
                errors.append(f"Runtime data/output file in archive: {rel}")
            if lower.endswith((".jpg", ".jpeg", ".png", ".webp", ".mp4", ".avi", ".mov")):
                errors.append(f"Media file in archive: {rel}")

            if Path(rel).suffix.lower() in TEXT_EXTENSIONS:
                raw = zf.read(info.filename).decode("utf-8", errors="ignore")
                for pattern, label in FORBIDDEN_TEXT_PATTERNS:
                    if pattern.search(raw):
                        errors.append(f"Privacy pattern '{label}' matched in: {rel}")
    return errors


def validate_package_archive(
    zip_path: Path,
    extract_prefix: str,
    *,
    repo_root: Path = ROOT,
    sha256_file: Path | None = None,
) -> dict:
    """Verify CRC, optional sidecar SHA-256, privacy, manifest hashes, and launcher refs
    after extracting to a temporary directory strictly outside repo_root."""
    errors: list[str] = []
    if not zip_path.is_file():
        return {"valid": False, "errors": [f"Archive not found: {zip_path}"]}

    actual_zip_sha = _sha256_file(zip_path)
    if sha256_file is not None:
        if not sha256_file.is_file():
            errors.append(f"Missing sidecar SHA-256 file: {sha256_file}")
        else:
            sidecar_text = sha256_file.read_text(encoding="utf-8").strip()
            parts = sidecar_text.split(None, 1)
            if not parts or len(parts[0]) != 64 or not all(c in "0123456789abcdefABCDEF" for c in parts[0]):
                errors.append(f"Malformed sidecar SHA-256 file: {sha256_file.name}")
            elif parts[0].lower() != actual_zip_sha.lower():
                errors.append(f"Sidecar SHA-256 mismatch for {zip_path.name}: expected {parts[0].lower()}, got {actual_zip_sha}")

    errors.extend(check_archive_privacy(zip_path, extract_prefix))

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            errors.append(f"Corrupted entry inside archive: {bad}")
            return {"valid": False, "zip_sha256": actual_zip_sha, "errors": errors}

        with tempfile.TemporaryDirectory(prefix="mevit_pkg_verify_") as td:
            extract_dir = Path(td).resolve()
            if extract_dir.is_relative_to(repo_root.resolve()):
                errors.append(f"Temp extraction directory must be outside repository: {extract_dir}")
                return {"valid": False, "zip_sha256": actual_zip_sha, "errors": errors}

            zf.extractall(extract_dir)
            pkg_root = extract_dir / extract_prefix
            manifest_path = pkg_root / "SHA256_MANIFEST.txt"
            if not manifest_path.is_file():
                errors.append("Missing SHA256_MANIFEST.txt inside extracted package")
            else:
                manifest = _parse_manifest(manifest_path.read_text(encoding="utf-8"))
                for rel, expected in manifest.items():
                    target = pkg_root / rel
                    if not target.is_file():
                        errors.append(f"Missing manifest file after extract: {rel}")
                    elif _sha256_file(target) != expected:
                        errors.append(f"SHA-256 mismatch after extract: {rel}")

            errors.extend(check_launcher_references(pkg_root))

    return {
        "valid": not errors,
        "zip_sha256": actual_zip_sha,
        "zip_bytes": zip_path.stat().st_size,
        "zip_mib": round(zip_path.stat().st_size / (1024**2), 2),
        "errors": errors,
    }


def _build_single_package(
    *,
    package_name: str,
    extract_prefix: str,
    files: tuple[str, ...],
    readme_name: str,
    readme_text: str,
    dist_dir: Path,
) -> dict:
    missing = [rel for rel in files if not (ROOT / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required file(s) for {package_name}: {missing}")

    zip_path = dist_dir / f"{package_name}.zip"
    sha_txt_path = dist_dir / f"{package_name}_SHA256.txt"
    checksums: dict[str, str] = {}

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for rel in files:
            src = ROOT / rel
            zf.write(src, arcname=f"{extract_prefix}/{rel}")
            checksums[rel] = _sha256_file(src)

        for keep in EMPTY_DIR_KEEPERS:
            zf.writestr(f"{extract_prefix}/{keep}", b"")

        readme_bytes = readme_text.encode("utf-8")
        zf.writestr(f"{extract_prefix}/{readme_name}", readme_bytes)
        checksums[readme_name] = sha256(readme_bytes).hexdigest()

        manifest_lines = [f"{digest}  {name}" for name, digest in sorted(checksums.items())]
        zf.writestr(f"{extract_prefix}/SHA256_MANIFEST.txt", ("\n".join(manifest_lines) + "\n").encode("utf-8"))

    zip_sha = _sha256_file(zip_path)
    sha_txt_path.write_text(f"{zip_sha}  {zip_path.name}\n", encoding="utf-8")

    check = validate_package_archive(zip_path, extract_prefix, repo_root=ROOT, sha256_file=sha_txt_path)
    if not check["valid"]:
        raise RuntimeError(f"Package verification failed for {package_name}: {check['errors']}")

    return {
        "package_name": package_name,
        "zip_path": str(zip_path),
        "sha256_file": str(sha_txt_path),
        "zip_sha256": zip_sha,
        "zip_bytes": check["zip_bytes"],
        "zip_mib": check["zip_mib"],
        "included_files": len(checksums),
        "extract_prefix": extract_prefix,
        "extraction_verified": True,
        "privacy_verified": True,
        "launcher_refs_verified": True,
    }


def build_packages(out_dir: Path | None = None, which: str = "both") -> dict:
    dist_dir = (out_dir or (ROOT / "dist")).resolve()
    dist_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    if which in ("app", "both"):
        results["app"] = _build_single_package(
            package_name=APP_PACKAGE_NAME,
            extract_prefix=APP_EXTRACT_ROOT,
            files=APP_FILES,
            readme_name="README_OFFLINE.txt",
            readme_text=APP_README,
            dist_dir=dist_dir,
        )
    if which in ("acceptance", "both"):
        results["acceptance"] = _build_single_package(
            package_name=ACCEPTANCE_PACKAGE_NAME,
            extract_prefix=ACCEPTANCE_EXTRACT_ROOT,
            files=APP_FILES + ACCEPTANCE_EXTRA_FILES,
            readme_name="README_ACCEPTANCE.txt",
            readme_text=ACCEPTANCE_README,
            dist_dir=dist_dir,
        )

    return {
        "schema_version": 2,
        "packages": results,
        "offline_install_note": (
            "Packages support offline runtime after one-time dependency installation. "
            "Fully network-free installation requires a separately prepared local Windows Python 3.12 wheelhouse/."
        ),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", type=Path, default=ROOT / "dist")
    p.add_argument("--which", choices=["app", "acceptance", "both"], default="both")
    args = p.parse_args()
    result = build_packages(out_dir=args.out_dir, which=args.which)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
