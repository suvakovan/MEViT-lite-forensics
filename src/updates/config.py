"""Trusted configuration for ConvFormer-Nano manual update notifications.

Production feed remains DISABLED until a real trusted Ed25519 public key, signed manifest,
and separately approved website endpoint exist.
"""

from __future__ import annotations

from dataclasses import dataclass

from desktop import PRODUCT_NAME, PRODUCT_VERSION

SUPPORTED_PLATFORM = "windows-x64"
DEFAULT_CHANNEL = "stable"
OFFICIAL_DOCS_URL = "https://cnf-docs.convformer.workers.dev/"
PROPOSED_UPDATE_ENDPOINT = "https://cnf-docs.convformer.workers.dev/updates/latest.json"

TRUSTED_UPDATE_HOSTS = frozenset({"cnf-docs.convformer.workers.dev"})
TRUSTED_DOWNLOAD_HOSTS = frozenset(
    {
        "cnf-docs.convformer.workers.dev",
        "sourceforge.net",
        "downloads.sourceforge.net",
        "github.com",
    }
)

CONNECT_TIMEOUT_SEC = 3.0
TOTAL_TIMEOUT_SEC = 8.0
MAX_MANIFEST_BYTES = 65536  # 64 KiB strict ceiling
MAX_CLOCK_SKEW_SEC = 300

# Deliberately None — never ship a generated test key or unverified production key.
TRUSTED_ED25519_PUBLIC_KEY_B64: str | None = None


@dataclass(frozen=True)
class UpdateConfig:
    product: str = PRODUCT_NAME
    installed_version: str = PRODUCT_VERSION
    platform: str = SUPPORTED_PLATFORM
    channel: str = DEFAULT_CHANNEL
    enabled: bool = False
    feed_url: str = PROPOSED_UPDATE_ENDPOINT
    trusted_public_key_b64: str | None = TRUSTED_ED25519_PUBLIC_KEY_B64
    trusted_update_hosts: frozenset[str] = TRUSTED_UPDATE_HOSTS
    trusted_download_hosts: frozenset[str] = TRUSTED_DOWNLOAD_HOSTS
    connect_timeout_sec: float = CONNECT_TIMEOUT_SEC
    total_timeout_sec: float = TOTAL_TIMEOUT_SEC
    max_manifest_bytes: int = MAX_MANIFEST_BYTES

    def is_configured(self) -> bool:
        return bool(self.enabled and self.feed_url and self.trusted_public_key_b64)


def get_default_config() -> UpdateConfig:
    """Return default offline-first disabled production configuration."""
    return UpdateConfig(enabled=False, trusted_public_key_b64=None)
