"""ConvFormer-Nano Phase 12D runtime CPU profiles, preferences & safe resource managers."""

from src.runtime.cpu_profiles import (
    DEFAULT_PROFILE,
    DEFAULT_RUNTIME_PREFS,
    PROFILE_LABELS,
    RUNTIME_PREFS_FILENAME,
    VALID_PROFILES,
    EngineResourceManager,
    FaceCropperManager,
    get_cpu_hardware_info,
    load_runtime_preferences,
    resolve_effective_threads,
    resolve_runtime_prefs_path,
    save_runtime_preferences,
    validate_runtime_preferences,
)

__all__ = [
    "DEFAULT_PROFILE",
    "DEFAULT_RUNTIME_PREFS",
    "PROFILE_LABELS",
    "RUNTIME_PREFS_FILENAME",
    "VALID_PROFILES",
    "EngineResourceManager",
    "FaceCropperManager",
    "get_cpu_hardware_info",
    "load_runtime_preferences",
    "resolve_effective_threads",
    "resolve_runtime_prefs_path",
    "save_runtime_preferences",
    "validate_runtime_preferences",
]
