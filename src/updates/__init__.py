"""Optional, manual-only, signed update notification system for ConvFormer-Nano (Phase 11G).

Offline-first: never performs background, startup, inference, or rerun network requests.
Zero PyTorch, zero Albumentations, zero CUDA, zero auto-installation.
"""

from src.updates.config import UpdateConfig, get_default_config
from src.updates.manifest import (
    ManifestError,
    parse_manifest_json,
    parse_signed_envelope,
    validate_https_url,
)
from src.updates.preferences import (
    load_update_preferences,
    record_dismissed_version,
    save_update_preferences,
)
from src.updates.signature_verifier import (
    SignatureVerificationError,
    verify_manifest_envelope,
)
from src.updates.update_checker import UpdateCheckResult, check_for_updates
from src.updates.version_manager import compare_versions, is_version_supported, parse_semver

__all__ = [
    "ManifestError",
    "SignatureVerificationError",
    "UpdateCheckResult",
    "UpdateConfig",
    "check_for_updates",
    "compare_versions",
    "get_default_config",
    "is_version_supported",
    "load_update_preferences",
    "parse_manifest_json",
    "parse_semver",
    "parse_signed_envelope",
    "record_dismissed_version",
    "save_update_preferences",
    "validate_https_url",
    "verify_manifest_envelope",
]
