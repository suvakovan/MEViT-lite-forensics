"""Atomic local update preference storage under %LOCALAPPDATA%\\ConvFormer-Nano\\settings\\.

Stores only minimal non-identifying update state (channel, last check timestamp,
last verified version, dismissed version, last status). Zero device identifiers.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from desktop.runtime_paths import resolve_user_data_root
from src.updates.config import DEFAULT_CHANNEL

DEFAULT_PREFS_FILENAME = "update_preferences.json"
DEFAULT_UPDATE_PREFS: dict[str, Any] = {
    "schema_version": 1,
    "channel": DEFAULT_CHANNEL,
    "last_successful_check_utc": None,
    "last_verified_version": None,
    "dismissed_version": None,
    "last_status": "never_checked",
}


def resolve_update_prefs_path(user_data_root: Path | None = None) -> Path:
    root = (user_data_root or resolve_user_data_root()).resolve()
    return root / "settings" / DEFAULT_PREFS_FILENAME


def load_update_preferences(prefs_path: Path | None = None) -> dict[str, Any]:
    path = prefs_path or resolve_update_prefs_path()
    if not path.is_file():
        return dict(DEFAULT_UPDATE_PREFS)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return dict(DEFAULT_UPDATE_PREFS)
        out = dict(DEFAULT_UPDATE_PREFS)
        for k in DEFAULT_UPDATE_PREFS:
            if k in data:
                out[k] = data[k]
        return out
    except Exception:
        # Recover gracefully from corrupted preferences without crashing app
        return dict(DEFAULT_UPDATE_PREFS)


def save_update_preferences(prefs: dict[str, Any], prefs_path: Path | None = None) -> Path:
    path = prefs_path or resolve_update_prefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: prefs.get(k, v) for k, v in DEFAULT_UPDATE_PREFS.items()}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def record_dismissed_version(version: str | None, prefs_path: Path | None = None) -> dict[str, Any]:
    prefs = load_update_preferences(prefs_path)
    prefs["dismissed_version"] = version
    save_update_preferences(prefs, prefs_path)
    return prefs
