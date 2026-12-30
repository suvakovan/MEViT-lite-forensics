"""Centralized runtime path resolution for ConvFormer-Nano desktop mode.

Separates read-only application/model resources from writable per-user data storage
(%LOCALAPPDATA%\\ConvFormer-Nano\\ on Windows) with full support for:
- Spaces and Unicode characters in paths.
- Future PyInstaller frozen execution (sys.frozen / sys._MEIPASS).
- MEVIT_MODEL_DIR and CONVFORMER_DATA_DIR environment overrides.
- Zero writes into protected installation directories.
- Preservation of existing development scan history.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
from typing import Any

from desktop import PRODUCT_NAME, PRODUCT_VERSION

DATA_DIR_ENV = "CONVFORMER_DATA_DIR"
DESKTOP_MODE_ENV = "CONVFORMER_DESKTOP_MODE"
MODEL_DIR_ENV = "MEVIT_MODEL_DIR"

DEFAULT_PREFERENCES: dict[str, Any] = {
    "schema_version": 1,
    "product_name": PRODUCT_NAME,
    "version": PRODUCT_VERSION,
    "default_tta": True,
    "detector_backend": "auto",
    "review_band": 0.05,
    "window_width": 1280,
    "window_height": 800,
}


@dataclass(frozen=True)
class DesktopPaths:
    resource_root: Path
    model_bundle_dir: Path
    user_data_root: Path
    data_dir: Path
    db_path: Path
    outputs_dir: Path
    gradcam_dir: Path
    ela_dir: Path
    pdf_dir: Path
    logs_dir: Path
    log_file: Path
    settings_dir: Path
    preferences_file: Path
    assets_dir: Path
    logo_svg: Path
    app_ico: Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def is_desktop_mode() -> bool:
    return os.environ.get(DESKTOP_MODE_ENV) == "1"


def resolve_resource_root() -> Path:
    """Resolve read-only program resource root independent of current working directory."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def resolve_model_bundle_dir(resource_root: Path | None = None) -> Path:
    """Resolve model bundle directory, honoring MEVIT_MODEL_DIR first."""
    override = os.environ.get(MODEL_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    root = resource_root or resolve_resource_root()
    # Frozen layout may place checkpoints beside the executable
    if is_frozen():
        exe_candidate = Path(sys.executable).resolve().parent / "checkpoints" / "onnx"
        if exe_candidate.is_dir():
            return exe_candidate
    return (root / "checkpoints" / "onnx").resolve()


def resolve_user_data_root() -> Path:
    """Resolve writable per-user application data directory (%LOCALAPPDATA%\\ConvFormer-Nano)."""
    override = os.environ.get(DATA_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            return (Path(local_app_data) / PRODUCT_NAME).resolve()
        return (Path.home() / "AppData" / "Local" / PRODUCT_NAME).resolve()
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg:
        return (Path(xdg) / PRODUCT_NAME).resolve()
    return (Path.home() / ".local" / "share" / PRODUCT_NAME).resolve()


def resolve_desktop_paths(
    *,
    resource_root: Path | None = None,
    user_data_root: Path | None = None,
    model_bundle_dir: Path | None = None,
) -> DesktopPaths:
    res = (resource_root or resolve_resource_root()).resolve()
    usr = (user_data_root or resolve_user_data_root()).resolve()
    mdl = (model_bundle_dir or resolve_model_bundle_dir(res)).resolve()
    data_dir = usr / "data"
    outputs_dir = usr / "outputs"
    logs_dir = usr / "logs"
    settings_dir = usr / "settings"
    assets_dir = res / "desktop" / "assets"
    return DesktopPaths(
        resource_root=res,
        model_bundle_dir=mdl,
        user_data_root=usr,
        data_dir=data_dir,
        db_path=data_dir / "local_outputs.db",
        outputs_dir=outputs_dir,
        gradcam_dir=outputs_dir / "gradcam",
        ela_dir=outputs_dir / "ela",
        pdf_dir=outputs_dir / "pdf",
        logs_dir=logs_dir,
        log_file=logs_dir / "application.log",
        settings_dir=settings_dir,
        preferences_file=settings_dir / "preferences.json",
        assets_dir=assets_dir,
        logo_svg=assets_dir / "logo.svg",
        app_ico=assets_dir / "app.ico",
    )


def ensure_user_directories(paths: DesktopPaths) -> dict[str, Any]:
    """Create writable user data folders and initialize default preferences safely."""
    for directory in (
        paths.user_data_root,
        paths.data_dir,
        paths.outputs_dir,
        paths.gradcam_dir,
        paths.ela_dir,
        paths.pdf_dir,
        paths.logs_dir,
        paths.settings_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    if not paths.preferences_file.is_file():
        paths.preferences_file.write_text(
            json.dumps(DEFAULT_PREFERENCES, indent=2),
            encoding="utf-8",
        )
        return dict(DEFAULT_PREFERENCES)

    try:
        loaded = json.loads(paths.preferences_file.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            return {**DEFAULT_PREFERENCES, **loaded}
    except Exception:
        pass
    return dict(DEFAULT_PREFERENCES)


def configure_logging(paths: DesktopPaths) -> logging.Logger:
    """Configure local rotating application log (never logs raw media content)."""
    paths.logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("convformer_desktop")
    logger.setLevel(logging.INFO)
    if not any(isinstance(h, RotatingFileHandler) and Path(h.baseFilename) == paths.log_file for h in logger.handlers):
        handler = RotatingFileHandler(
            paths.log_file,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
    return logger
