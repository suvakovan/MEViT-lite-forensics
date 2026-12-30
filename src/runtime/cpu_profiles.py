"""Hardware-aware CPU runtime profiles, atomic preferences & safe resource reuse.

Zero PyTorch, zero Albumentations, zero network calls, zero OS/power-plan mutations.
Reuses Phase 12B's ``resolve_cpu_threads()`` for Automatic mode and preserves
sequential video inference strictly.
"""

from __future__ import annotations

from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
from typing import Any, Iterator

from desktop.runtime_paths import resolve_user_data_root
from src.export.onnx_inference import (
    CPU_THREADS_ENV_VAR,
    MAX_CPU_THREADS,
    ONNXDeepfakeEngine,
    resolve_cpu_threads,
)

RUNTIME_PREFS_FILENAME = "runtime_preferences.json"
DEFAULT_PROFILE = "automatic"
VALID_PROFILES = ("automatic", "power_saver", "balanced", "performance", "custom")

PROFILE_LABELS: dict[str, str] = {
    "automatic": "Automatic (Hardware-Aware)",
    "power_saver": "Power Saver (Up to 2 threads)",
    "balanced": "Balanced (Up to 4 threads)",
    "performance": "Performance (Up to 8 threads)",
    "custom": "Custom Thread Count",
}

PROFILE_CAPS: dict[str, int] = {
    "power_saver": 2,
    "balanced": 4,
    "performance": 8,
}

DEFAULT_RUNTIME_PREFS: dict[str, Any] = {
    "schema_version": 1,
    "profile": DEFAULT_PROFILE,
    "custom_threads": None,
}


def resolve_runtime_prefs_path(user_data_root: Path | None = None) -> Path:
    """Resolve writable ``runtime_preferences.json`` outside the installed app bundle."""
    root = Path(user_data_root).resolve() if user_data_root is not None else resolve_user_data_root()
    return root / "settings" / RUNTIME_PREFS_FILENAME


def _safe_cpu_model_name() -> str:
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                ],
                text=True,
                timeout=5,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or "CPU Processor"


def get_cpu_hardware_info() -> dict[str, Any]:
    """Return read-only CPU topology details without exposing private filesystem paths."""
    logical = os.cpu_count()
    effective_logical = logical if (isinstance(logical, int) and logical >= 1) else 4
    physical: int | None = None
    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
        ps_logical = psutil.cpu_count(logical=True)
        if isinstance(ps_logical, int) and ps_logical >= 1:
            effective_logical = ps_logical
    except Exception:
        physical = None

    return {
        "cpu_name": _safe_cpu_model_name(),
        "logical_cpus": int(effective_logical),
        "physical_cores": int(physical) if isinstance(physical, int) and physical >= 1 else None,
        "max_safe_threads": int(min(MAX_CPU_THREADS, effective_logical)),
    }


def _validate_custom_threads(value: Any, *, max_allowed: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"custom_threads must be a positive integer, not bool ({value!r})")
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or not stripped.isdigit():
            raise ValueError(f"custom_threads must be a positive integer string, got {value!r}")
        parsed = int(stripped)
    elif isinstance(value, int):
        parsed = value
    else:
        raise ValueError(f"custom_threads must be an integer, got {type(value).__name__}")
    if parsed < 1:
        raise ValueError(f"custom_threads must be >= 1, got {parsed}")
    if parsed > max_allowed:
        raise ValueError(f"custom_threads must be <= {max_allowed}, got {parsed}")
    return parsed


def validate_runtime_preferences(
    prefs: dict[str, Any],
    *,
    logical_cpus: int | None = None,
) -> dict[str, Any]:
    """Validate and normalize runtime preferences strictly (only schema_version, profile, custom_threads)."""
    if not isinstance(prefs, dict):
        raise ValueError("Runtime preferences must be a JSON object")

    raw_profile = str(prefs.get("profile", DEFAULT_PROFILE)).strip().lower()
    if raw_profile not in VALID_PROFILES:
        raise ValueError(f"Unsupported runtime profile {raw_profile!r}; expected one of {VALID_PROFILES}")

    hw_logical = logical_cpus if (isinstance(logical_cpus, int) and logical_cpus >= 1) else (os.cpu_count() or 4)
    max_allowed = min(MAX_CPU_THREADS, max(1, int(hw_logical)))

    custom_val: int | None = None
    raw_custom = prefs.get("custom_threads")
    if raw_profile == "custom":
        if raw_custom is None:
            raise ValueError("custom_threads is required when profile is 'custom'")
        custom_val = _validate_custom_threads(raw_custom, max_allowed=max_allowed)
    elif raw_custom is not None:
        # Validate even if unused so corrupt numbers never silently persist
        custom_val = _validate_custom_threads(raw_custom, max_allowed=MAX_CPU_THREADS)

    return {
        "schema_version": 1,
        "profile": raw_profile,
        "custom_threads": custom_val,
    }


def load_runtime_preferences(
    prefs_path: Path | None = None,
    *,
    logical_cpus: int | None = None,
) -> dict[str, Any]:
    """Load runtime preferences, recovering safely to Automatic on missing/corrupt/hardware-changed files."""
    path = Path(prefs_path) if prefs_path is not None else resolve_runtime_prefs_path()
    if not path.is_file():
        return dict(DEFAULT_RUNTIME_PREFS)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return dict(DEFAULT_RUNTIME_PREFS)
        profile = str(raw.get("profile", DEFAULT_PROFILE)).strip().lower()
        if profile not in VALID_PROFILES:
            return dict(DEFAULT_RUNTIME_PREFS)
        hw_logical = logical_cpus if (isinstance(logical_cpus, int) and logical_cpus >= 1) else (os.cpu_count() or 4)
        max_allowed = min(MAX_CPU_THREADS, max(1, int(hw_logical)))
        custom_raw = raw.get("custom_threads")
        if profile == "custom":
            if isinstance(custom_raw, bool) or not isinstance(custom_raw, int) or custom_raw < 1:
                return dict(DEFAULT_RUNTIME_PREFS)
            # Safely adapt if preferences were moved to a machine with fewer logical CPUs
            return {
                "schema_version": 1,
                "profile": "custom",
                "custom_threads": min(custom_raw, max_allowed),
            }
        clean_custom = (
            custom_raw
            if (not isinstance(custom_raw, bool) and isinstance(custom_raw, int) and 1 <= custom_raw <= MAX_CPU_THREADS)
            else None
        )
        return {
            "schema_version": 1,
            "profile": profile,
            "custom_threads": clean_custom,
        }
    except Exception:
        return dict(DEFAULT_RUNTIME_PREFS)


def save_runtime_preferences(
    prefs: dict[str, Any],
    prefs_path: Path | None = None,
    *,
    logical_cpus: int | None = None,
) -> tuple[bool, str | None]:
    """Atomically validate and write runtime preferences. Returns ``(ok, error_message)``."""
    try:
        clean = validate_runtime_preferences(prefs, logical_cpus=logical_cpus)
    except ValueError as exc:
        return False, str(exc)

    path = Path(prefs_path) if prefs_path is not None else resolve_runtime_prefs_path()
    tmp_path = path.with_suffix(".json.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
        return True, None
    except OSError as exc:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        return False, f"Unable to save runtime preferences (read-only or inaccessible directory): {exc}"


def resolve_effective_threads(
    prefs: dict[str, Any] | None = None,
    *,
    explicit_override: int | None = None,
    logical_cpus: int | None = None,
    env_var: str = CPU_THREADS_ENV_VAR,
) -> dict[str, Any]:
    """Resolve effective intra-op CPU thread count honoring exact precedence.

    Priority:
    1. ``explicit_override`` argument (validated)
    2. Explicit non-automatic user profile (``power_saver``, ``balanced``, ``performance``, ``custom``)
    3. ``CFN_CPU_THREADS`` environment variable (when profile is ``automatic``)
    4. Conservative automatic fallback: ``min(4, max(1, (logical_cpus or 4) // 2))``
    """
    hw_logical = logical_cpus if (isinstance(logical_cpus, int) and logical_cpus >= 1) else (os.cpu_count() or 4)
    hw_logical = max(1, int(hw_logical))
    max_allowed = min(MAX_CPU_THREADS, hw_logical)

    if explicit_override is not None:
        thr = _validate_custom_threads(explicit_override, max_allowed=max_allowed)
        return {
            "profile": "explicit",
            "effective_threads": thr,
            "source": "explicit_override",
            "logical_cpus": hw_logical,
        }

    cfg = prefs or DEFAULT_RUNTIME_PREFS
    profile = str(cfg.get("profile", DEFAULT_PROFILE)).strip().lower()
    if profile not in VALID_PROFILES:
        profile = DEFAULT_PROFILE

    if profile == "custom":
        raw = cfg.get("custom_threads")
        thr = _validate_custom_threads(raw, max_allowed=max_allowed)
        return {
            "profile": "custom",
            "effective_threads": thr,
            "source": "user_profile_custom",
            "logical_cpus": hw_logical,
        }

    if profile in PROFILE_CAPS:
        thr = max(1, min(PROFILE_CAPS[profile], hw_logical))
        return {
            "profile": profile,
            "effective_threads": thr,
            "source": f"user_profile_{profile}",
            "logical_cpus": hw_logical,
        }

    # Automatic profile: reuse Phase 12B resolve_cpu_threads() (checks CFN_CPU_THREADS first)
    env_raw = os.environ.get(env_var, "").strip()
    if env_raw:
        thr = resolve_cpu_threads(explicit=None, env_var=env_var, logical_cpu_count=hw_logical, max_threads=max_allowed)
        source = f"env:{env_var}"
    else:
        thr = resolve_cpu_threads(explicit=None, env_var=env_var, logical_cpu_count=hw_logical, max_threads=max_allowed)
        source = "automatic_hardware_aware"
    return {
        "profile": "automatic",
        "effective_threads": thr,
        "source": source,
        "logical_cpus": hw_logical,
    }


class EngineResourceManager:
    """Thread-safe single-slot ONNXDeepfakeEngine lifecycle manager.

    - Reuses one live engine across reruns, page switches, history, and PDF generation.
    - Builds replacement engine BEFORE swapping so a failed reload preserves the old engine.
    - Never closes an engine while active inference holds a checkout reference.
    - Bounds memory to at most one active cached engine.
    """

    def __init__(self, engine_factory=None) -> None:
        self._lock = threading.Lock()
        self._engine_factory = engine_factory or self._default_factory
        self._active_key: tuple[Any, ...] | None = None
        self._active_engine: ONNXDeepfakeEngine | None = None
        self._active_refs: int = 0
        self._retired_engines: list[ONNXDeepfakeEngine] = []
        self.last_init_ms: float = 0.0
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    @staticmethod
    def _default_factory(model_path: str, meta_path: str, intra_threads: int) -> ONNXDeepfakeEngine:
        return ONNXDeepfakeEngine(model_path, meta_path=meta_path, intra_threads=intra_threads)

    def _reap_retired_locked(self) -> None:
        if self._active_refs == 0 and self._retired_engines:
            to_close = self._retired_engines
            self._retired_engines = []
            for eng in to_close:
                try:
                    eng.close()
                except Exception:
                    pass
            gc.collect()

    @contextmanager
    def acquire(
        self,
        *,
        model_path: str,
        meta_path: str,
        model_sha: str,
        intra_threads: int,
    ) -> Iterator[tuple[ONNXDeepfakeEngine, float, bool]]:
        """Yield ``(engine, init_ms, was_cache_hit)`` safely; holds ref during inference."""
        key = (str(model_path), str(meta_path), str(model_sha), int(intra_threads))
        init_ms = 0.0
        was_hit = False
        engine: ONNXDeepfakeEngine | None = None

        with self._lock:
            if self._active_key == key and self._active_engine is not None:
                self._active_refs += 1
                self.cache_hits += 1
                engine = self._active_engine
                was_hit = True
            else:
                # Build replacement OUTSIDE active swap so failures preserve existing engine
                t0 = time.perf_counter_ns()
                replacement = self._engine_factory(model_path, meta_path, int(intra_threads))
                init_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                if self._active_engine is not None:
                    self._retired_engines.append(self._active_engine)
                self._active_engine = replacement
                self._active_key = key
                self._active_refs += 1
                self.cache_misses += 1
                self.last_init_ms = init_ms
                engine = replacement
                was_hit = False

        try:
            yield engine, init_ms, was_hit
        finally:
            with self._lock:
                self._active_refs = max(0, self._active_refs - 1)
                self._reap_retired_locked()

    def try_reconfigure(
        self,
        *,
        model_path: str,
        meta_path: str,
        model_sha: str,
        intra_threads: int,
    ) -> tuple[bool, float, str | None]:
        """Safely pre-build a replacement engine, preserving the previous one on failure."""
        try:
            with self.acquire(
                model_path=model_path,
                meta_path=meta_path,
                model_sha=model_sha,
                intra_threads=intra_threads,
            ) as (_, init_ms, _):
                return True, init_ms, None
        except Exception as exc:
            return False, 0.0, str(exc)

    def active_key(self) -> tuple[Any, ...] | None:
        with self._lock:
            return self._active_key

    def close_all(self) -> None:
        with self._lock:
            if self._active_engine is not None and self._active_refs == 0:
                try:
                    self._active_engine.close()
                except Exception:
                    pass
                self._active_engine = None
                self._active_key = None
            self._reap_retired_locked()


class FaceCropperManager:
    """Thread-safe reusable FaceCropper cache (one detector instance per active backend)."""

    def __init__(self, factory=None) -> None:
        self._lock = threading.Lock()
        self._crop_lock = threading.Lock()
        self._factory = factory
        self._croppers: dict[str, Any] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def get(self, backend: str) -> Any:
        key = str(backend)
        with self._lock:
            if key in self._croppers:
                self.cache_hits += 1
                return self._croppers[key]
            if self._factory is not None:
                cropper = self._factory(key)
            else:
                from src.data.face_crop import FaceCropper

                cropper = FaceCropper(backend=key)
            self._croppers[key] = cropper
            self.cache_misses += 1
            return cropper

    def crop_face(self, backend: str, frame_rgb, *, scale: float = 1.3, out_size: int = 224) -> tuple[dict[str, Any], str, str | None]:
        """Synchronized face detection & crop using the cached detector for ``backend``."""
        cropper = self.get(backend)
        with self._crop_lock:
            det = cropper.crop_face(frame_rgb, scale=scale, out_size=out_size)
        return det, str(cropper.backend or backend), getattr(cropper, "fallback_reason", None)
