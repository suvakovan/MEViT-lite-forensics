"""Strict JSON manifest, signed envelope, and allowlisted HTTPS URL validation."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import ipaddress
import json
import re
from typing import Any
from urllib.parse import urlparse

from desktop import PRODUCT_NAME
from src.updates.config import SUPPORTED_PLATFORM, TRUSTED_DOWNLOAD_HOSTS
from src.updates.version_manager import parse_semver

SCHEMA_VERSION = 1
ENVELOPE_VERSION = 1
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ALLOWED_CHANNELS = frozenset({"stable", "beta", "rc"})
ALLOWED_RELEASE_STATUSES = frozenset({"release_candidate", "stable", "deprecated"})


class ManifestError(ValueError):
    """Raised when an update manifest, envelope, or URL fails strict validation."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ManifestError(f"Duplicate JSON key rejected: {key!r}")
        obj[key] = val
    return obj


def _reject_non_standard_constants(token: str) -> Any:
    raise ManifestError(f"Non-standard JSON constant rejected: {token!r}")


def strict_json_loads(raw: bytes | str) -> Any:
    try:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    except UnicodeDecodeError as exc:
        raise ManifestError("Manifest is not valid UTF-8.") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_standard_constants,
        )
    except ManifestError:
        raise
    except json.JSONDecodeError as exc:
        raise ManifestError(f"Invalid JSON: {exc.msg}") from exc


def parse_iso_utc(value: Any, field_name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"Missing or invalid timestamp for {field_name}.")
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ManifestError(f"Malformed ISO timestamp for {field_name}: {value!r}") from exc
    if dt.tzinfo is None:
        raise ManifestError(f"Timestamp for {field_name} must include timezone (UTC).")
    return dt.astimezone(timezone.utc)


def validate_https_url(
    url: str,
    *,
    allowed_hosts: frozenset[str],
) -> str:
    """Validate strictly allowlisted HTTPS URLs with no credentials, odd ports, or private IPs."""
    if not isinstance(url, str) or not url.strip():
        raise ManifestError("URL must be a non-empty string.")
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() != "https":
        raise ManifestError(f"Only HTTPS URLs are allowed (got scheme {parsed.scheme!r}).")
    if parsed.username or parsed.password:
        raise ManifestError("URLs containing embedded credentials are rejected.")
    if parsed.port not in (None, 443):
        raise ManifestError(f"Unexpected URL port rejected: {parsed.port}")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ManifestError("URL missing hostname.")
    if host in ("localhost", "127.0.0.1", "::1"):
        raise ManifestError("Localhost endpoints are rejected in production update checks.")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ManifestError(f"Private/reserved IP destination rejected: {host}")
    except ValueError:
        pass
    if host not in {h.lower() for h in allowed_hosts}:
        raise ManifestError(f"Unapproved host rejected: {host!r}")
    return url.strip()


def parse_manifest_json(
    raw: bytes | str,
    *,
    require_production_fields: bool = True,
    allowed_download_hosts: frozenset[str] = TRUSTED_DOWNLOAD_HOSTS,
) -> dict[str, Any]:
    """Strictly parse and validate an update manifest payload."""
    data = strict_json_loads(raw)
    if not isinstance(data, dict):
        raise ManifestError("Manifest root must be a JSON object.")

    if data.get("schema_version") != SCHEMA_VERSION:
        raise ManifestError(f"Unsupported schema_version: {data.get('schema_version')!r}")
    if data.get("product") != PRODUCT_NAME:
        raise ManifestError(f"Unexpected product identity: {data.get('product')!r}")
    if data.get("platform") != SUPPORTED_PLATFORM:
        raise ManifestError(f"Unsupported platform: {data.get('platform')!r}")

    version = data.get("version")
    try:
        parse_semver(str(version))
    except ValueError as exc:
        raise ManifestError(f"Invalid manifest version: {version!r}") from exc

    channel = data.get("channel")
    if channel not in ALLOWED_CHANNELS:
        raise ManifestError(f"Invalid channel: {channel!r}")

    rel_status = data.get("release_status")
    if rel_status not in ALLOWED_RELEASE_STATUSES:
        raise ManifestError(f"Invalid release_status: {rel_status!r}")

    sha = data.get("sha256")
    if not isinstance(sha, str) or not SHA256_RE.fullmatch(sha.lower()):
        raise ManifestError("Invalid installer sha256 digest.")

    size = data.get("installer_size_bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ManifestError("installer_size_bytes must be a positive integer.")

    fname = data.get("installer_filename")
    if not isinstance(fname, str) or not fname.strip() or "/" in fname or "\\" in fname:
        raise ManifestError("Invalid installer_filename.")

    if not isinstance(data.get("public_distribution_approved"), bool):
        raise ManifestError("public_distribution_approved must be a boolean.")

    if not isinstance(data.get("changes", []), list) or not all(isinstance(x, str) for x in data.get("changes", [])):
        raise ManifestError("changes must be a list of strings.")

    min_ver = data.get("minimum_supported_version")
    if min_ver is not None:
        try:
            parse_semver(str(min_ver))
        except ValueError as exc:
            raise ManifestError(f"Invalid minimum_supported_version: {min_ver!r}") from exc

    for url_field in ("download_url", "release_notes_url", "documentation_url"):
        u = data.get(url_field)
        if u is not None:
            validate_https_url(u, allowed_hosts=allowed_download_hosts)

    if require_production_fields:
        issued = parse_iso_utc(data.get("issued_at"), "issued_at")
        expires = parse_iso_utc(data.get("expires_at"), "expires_at")
        if expires <= issued:
            raise ManifestError("expires_at must be later than issued_at.")

    return data


def parse_signed_envelope(raw: bytes | str) -> tuple[bytes, bytes, dict[str, Any]]:
    """Parse an authenticated Ed25519 envelope, returning exact signed payload bytes."""
    env = strict_json_loads(raw)
    if not isinstance(env, dict):
        raise ManifestError("Signed envelope root must be a JSON object.")
    if env.get("envelope_version") != ENVELOPE_VERSION:
        raise ManifestError(f"Unsupported envelope_version: {env.get('envelope_version')!r}")
    if env.get("algorithm") != "Ed25519":
        raise ManifestError(f"Unsupported signature algorithm: {env.get('algorithm')!r}")

    payload_b64 = env.get("payload_b64")
    sig_b64 = env.get("signature_b64")
    if not isinstance(payload_b64, str) or not isinstance(sig_b64, str):
        raise ManifestError("Envelope missing payload_b64 or signature_b64.")

    try:
        payload_bytes = base64.b64decode(payload_b64, validate=True)
        signature_bytes = base64.b64decode(sig_b64, validate=True)
    except Exception as exc:
        raise ManifestError("Invalid base64 encoding in signed envelope.") from exc

    if len(signature_bytes) != 64:
        raise ManifestError(f"Invalid Ed25519 signature length: {len(signature_bytes)} (expected 64).")

    return payload_bytes, signature_bytes, env
