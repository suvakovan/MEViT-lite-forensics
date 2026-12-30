# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller ONE-DIRECTORY spec for ConvFormer-Nano v1.0.0 (Windows x64).

Builds dist/ConvFormer-Nano/ConvFormer-Nano.exe + _internal/ without touching
unrelated archives in dist/. Strictly excludes PyTorch, CUDA, training scripts,
datasets, notebooks, credentials, and personal user data.
"""

from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

SPEC_DIR = Path(SPECPATH).resolve()
REPO_ROOT = SPEC_DIR.parents[1]

# Explicitly required model bundle files (read-only inside _internal/checkpoints/onnx)
MODEL_BUNDLE_FILES = (
    "mevit_int8.onnx",
    "gradcam_tail.pt.gz",
    "model_bundle_meta.json",
    "calibrated_threshold.json",
    "validated.json",
)

# Runtime-only application source files (excludes src/models, src/training, gradcam_research)
APP_DATA_FILES = [
    (str(REPO_ROOT / "app" / "__init__.py"), "app"),
    (str(REPO_ROOT / "app" / "streamlit_app.py"), "app"),
    (str(REPO_ROOT / "src" / "__init__.py"), "src"),
    (str(REPO_ROOT / "src" / "data" / "__init__.py"), "src/data"),
    (str(REPO_ROOT / "src" / "data" / "augmentations.py"), "src/data"),
    (str(REPO_ROOT / "src" / "data" / "face_crop.py"), "src/data"),
    (str(REPO_ROOT / "src" / "data" / "media.py"), "src/data"),
    (str(REPO_ROOT / "src" / "data" / "validation.py"), "src/data"),
    (str(REPO_ROOT / "src" / "db" / "__init__.py"), "src/db"),
    (str(REPO_ROOT / "src" / "db" / "db_helper.py"), "src/db"),
    (str(REPO_ROOT / "src" / "db" / "schema.sql"), "src/db"),
    (str(REPO_ROOT / "src" / "explain" / "__init__.py"), "src/explain"),
    (str(REPO_ROOT / "src" / "explain" / "gradcam_ela.py"), "src/explain"),
    (str(REPO_ROOT / "src" / "explain" / "integrity.py"), "src/explain"),
    (str(REPO_ROOT / "src" / "explain" / "verdict.py"), "src/explain"),
    (str(REPO_ROOT / "src" / "export" / "__init__.py"), "src/export"),
    (str(REPO_ROOT / "src" / "export" / "onnx_inference.py"), "src/export"),
    (str(REPO_ROOT / "src" / "report" / "__init__.py"), "src/report"),
    (str(REPO_ROOT / "src" / "report" / "pdf_generator.py"), "src/report"),
    (str(REPO_ROOT / "src" / "runtime" / "__init__.py"), "src/runtime"),
    (str(REPO_ROOT / "src" / "runtime" / "cpu_profiles.py"), "src/runtime"),
    (str(REPO_ROOT / "src" / "updates" / "__init__.py"), "src/updates"),
    (str(REPO_ROOT / "src" / "updates" / "config.py"), "src/updates"),
    (str(REPO_ROOT / "src" / "updates" / "version_manager.py"), "src/updates"),
    (str(REPO_ROOT / "src" / "updates" / "manifest.py"), "src/updates"),
    (str(REPO_ROOT / "src" / "updates" / "signature_verifier.py"), "src/updates"),
    (str(REPO_ROOT / "src" / "updates" / "preferences.py"), "src/updates"),
    (str(REPO_ROOT / "src" / "updates" / "update_checker.py"), "src/updates"),
    (str(REPO_ROOT / ".streamlit" / "config.toml"), ".streamlit"),
    (str(REPO_ROOT / "desktop" / "assets" / "app.ico"), "desktop/assets"),
    (str(REPO_ROOT / "desktop" / "assets" / "logo.png"), "desktop/assets"),
    (str(REPO_ROOT / "desktop" / "assets" / "logo.svg"), "desktop/assets"),
]

for fname in MODEL_BUNDLE_FILES:
    src_file = REPO_ROOT / "checkpoints" / "onnx" / fname
    if not src_file.is_file():
        raise FileNotFoundError(f"Missing required model bundle artifact: {src_file}")
    APP_DATA_FILES.append((str(src_file), "checkpoints/onnx"))

datas = list(APP_DATA_FILES)
for pkg_data in (
    "streamlit",
    "mediapipe",
    "onnxruntime",
    "cv2",
    "reportlab",
    "altair",
    "jsonschema",
    "jsonschema_specifications",
    "webview",
    "pythonnet",
    "clr_loader",
    "pydeck",
):
    datas += collect_data_files(pkg_data)

for pkg_meta in (
    "streamlit",
    "altair",
    "packaging",
    "reportlab",
    "onnxruntime",
    "mediapipe",
    "pillow",
    "av",
    "pyarrow",
    "numpy",
    "exifread",
    "click",
    "uvicorn",
    "starlette",
    "protobuf",
    "pywebview",
    "pythonnet",
    "clr_loader",
    "pandas",
    "jsonschema",
    "cryptography",
):
    try:
        datas += copy_metadata(pkg_meta)
    except Exception:
        pass

binaries = []
for pkg_bin in ("onnxruntime", "av", "cv2", "webview", "pythonnet", "clr_loader", "mediapipe"):
    try:
        binaries += collect_dynamic_libs(pkg_bin)
    except Exception:
        pass

hiddenimports = [
    "app.streamlit_app",
    "src.data.augmentations",
    "src.data.face_crop",
    "src.data.media",
    "src.data.validation",
    "src.db.db_helper",
    "src.explain.gradcam_ela",
    "src.explain.integrity",
    "src.explain.verdict",
    "src.export.onnx_inference",
    "src.report.pdf_generator",
    "src.runtime",
    "src.runtime.cpu_profiles",
    "src.updates",
    "src.updates.config",
    "src.updates.version_manager",
    "src.updates.manifest",
    "src.updates.signature_verifier",
    "src.updates.preferences",
    "src.updates.update_checker",
    "cryptography",
    "desktop.launcher",
    "desktop.runtime_paths",
    "desktop.server_manager",
    "desktop.splash",
    "desktop.window",
    "streamlit.web.cli",
    "streamlit.runtime.scriptrunner.magic_funcs",
    "webview.platforms.edgechromium",
    "webview.platforms.winforms",
    "clr",
    "pythonnet",
    "onnxruntime.capi.onnxruntime_pybind11_state",
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "anyio._backends._asyncio",
    "exifread",
    "PIL._tkinter_finder",
]
hiddenimports += collect_submodules("streamlit.web")
hiddenimports += collect_submodules("reportlab.graphics")

excludes = [
    # Strictly forbidden ML / training / GPU frameworks
    "torch",
    "torchvision",
    "torchaudio",
    "timm",
    "albumentations",
    "tensorflow",
    "keras",
    "onnxruntime_gpu",
    "cuda",
    "cudnn",
    # Forbidden notebooks / dev / build tools inside frozen runtime
    "jupyter",
    "jupyter_core",
    "notebook",
    "IPython",
    "ipykernel",
    "ipywidgets",
    "kaggle",
    "pytest",
    "PyInstaller",
    "setuptools.tests",
    # Research-only project modules
    "src.models",
    "src.training",
    "src.explain.gradcam_research",
    "src.export.quantize_onnx",
]

block_cipher = None

a = Analysis(
    [str(REPO_ROOT / "desktop" / "launcher.py")],
    pathex=[str(REPO_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(SPEC_DIR / "runtime_hook.py")],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

import os
VERSION_FILE = os.environ.get("CFN_VERSION_INFO") or str(SPEC_DIR / "version_info.txt")

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ConvFormer-Nano",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch="x86_64",
    codesign_identity=None,
    entitlements_file=None,
    icon=str(REPO_ROOT / "desktop" / "assets" / "app.ico"),
    version=VERSION_FILE,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ConvFormer-Nano",
)
