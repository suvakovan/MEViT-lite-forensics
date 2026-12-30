"""Ed25519 signature verification using the established cryptography library.

No custom cryptography. Keeps update manifest signing strictly separate from
Windows Authenticode installer code signing.
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from src.updates.config import MAX_CLOCK_SKEW_SEC, TRUSTED_DOWNLOAD_HOSTS
from src.updates.manifest import ManifestError, parse_iso_utc, parse_manifest_json, parse_signed_envelope


class SignatureVerificationError(ValueError):
    """Raised when Ed25519 verification or freshness checking fails."""


def decode_public_key(public_key_b64: str) -> Ed25519PublicKey:
    if not isinstance(public_key_b64, str) or not public_key_b64.strip():
        raise SignatureVerificationError("Trusted Ed25519 public key is missing.")
    try:
        raw = base64.b64decode(public_key_b64.strip(), validate=True)
    except Exception as exc:
        raise SignatureVerificationError("Trusted Ed25519 public key is not valid base64.") from exc
    if len(raw) != 32:
        raise SignatureVerificationError(f"Invalid Ed25519 public key length: {len(raw)} (expected 32).")
    return Ed25519PublicKey.from_public_bytes(raw)


def sign_payload_bytes(payload_bytes: bytes, private_key: Ed25519PrivateKey) -> dict[str, Any]:
    """Create a deterministic signed Ed25519 envelope around exact payload bytes."""
    sig = private_key.sign(payload_bytes)
    pub_raw = private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return {
        "envelope_version": 1,
        "algorithm": "Ed25519",
        "key_id": base64.b64encode(pub_raw[:8]).decode("ascii"),
        "payload_b64": base64.b64encode(payload_bytes).decode("ascii"),
        "signature_b64": base64.b64encode(sig).decode("ascii"),
    }


def verify_manifest_envelope(
    envelope_raw: bytes | str,
    trusted_public_key_b64: str | None,
    *,
    now_utc: datetime | None = None,
    allowed_download_hosts: frozenset[str] = TRUSTED_DOWNLOAD_HOSTS,
) -> dict[str, Any]:
    """Verify Ed25519 signature, schema, product/platform, and freshness window."""
    pub = decode_public_key(trusted_public_key_b64 or "")
    try:
        payload_bytes, sig_bytes, _env = parse_signed_envelope(envelope_raw)
    except ManifestError as exc:
        raise SignatureVerificationError(str(exc)) from exc

    try:
        pub.verify(sig_bytes, payload_bytes)
    except InvalidSignature as exc:
        raise SignatureVerificationError("Ed25519 signature verification failed.") from exc

    manifest = parse_manifest_json(
        payload_bytes,
        require_production_fields=True,
        allowed_download_hosts=allowed_download_hosts,
    )

    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    issued = parse_iso_utc(manifest["issued_at"], "issued_at")
    expires = parse_iso_utc(manifest["expires_at"], "expires_at")
    skew = timedelta(seconds=MAX_CLOCK_SKEW_SEC)
    if issued > now + skew:
        raise SignatureVerificationError("Manifest issued_at timestamp is in the future.")
    if expires <= now:
        raise SignatureVerificationError("Manifest has expired.")

    return manifest
