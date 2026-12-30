"""Manual-only, privacy-preserving HTTPS update checker for ConvFormer-Nano.

Guarantees:
- Never executes automatically at startup, inference, PDF export, or Streamlit reruns.
- Fetches at most ONE static manifest request per manual user action (no retries, no redirects).
- Sends zero query parameters, zero telemetry, zero device/user/media identifiers.
- Strict TLS verification, 3s connect / 8s total timeout, 64 KiB max response size.
- Full Ed25519 signature verification before trusting any manifest metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

from src.updates.config import UpdateConfig
from src.updates.manifest import ManifestError, validate_https_url
from src.updates.preferences import load_update_preferences, save_update_preferences
from src.updates.signature_verifier import SignatureVerificationError, verify_manifest_envelope
from src.updates.version_manager import compare_versions


@dataclass(frozen=True)
class UpdateCheckResult:
    status: str
    message: str
    installed_version: str
    available_version: str | None = None
    manifest: dict[str, Any] | None = None
    checked_at_utc: str | None = None
    download_allowed: bool = False
    details: dict[str, Any] = field(default_factory=dict)


def _fetch_static_manifest(config: UpdateConfig) -> tuple[bytes | None, str | None, str | None]:
    """Perform a single strict HTTPS GET request with zero user data or redirects."""
    try:
        safe_url = validate_https_url(config.feed_url, allowed_hosts=config.trusted_update_hosts)
    except ManifestError as exc:
        return None, "invalid_response", str(exc)

    headers = {
        "User-Agent": "ConvFormer-Nano-UpdateCheck",
        "Accept": "application/json",
        "Cache-Control": "no-cache",
    }
    try:
        with requests.get(
            safe_url,
            headers=headers,
            timeout=(config.connect_timeout_sec, config.total_timeout_sec),
            allow_redirects=False,
            verify=True,
            stream=True,
        ) as resp:
            if 300 <= resp.status_code < 400:
                return None, "invalid_response", "Unexpected redirect rejected by update policy."
            if resp.status_code >= 500 or resp.status_code == 404:
                return None, "service_unavailable", f"Update service returned HTTP {resp.status_code}."
            if resp.status_code != 200:
                return None, "service_unavailable", f"Update service returned HTTP {resp.status_code}."

            buf = bytearray()
            for chunk in resp.iter_content(chunk_size=4096):
                if not chunk:
                    continue
                buf.extend(chunk)
                if len(buf) > config.max_manifest_bytes:
                    return None, "invalid_response", "Update manifest exceeded maximum allowed size (64 KiB)."
            return bytes(buf), None, None
    except requests.exceptions.Timeout:
        return None, "timeout", "Update check timed out. Your offline forensic tools remain available."
    except requests.exceptions.SSLError:
        return None, "signature_failed", "TLS certificate validation failed for update service."
    except requests.exceptions.ConnectionError:
        return None, "offline", "Unable to check for updates. Your offline forensic tools remain available."
    except requests.exceptions.RequestException:
        return None, "service_unavailable", "Unable to reach the update service. Your offline forensic tools remain available."


def check_for_updates(
    config: UpdateConfig,
    *,
    prefs_path: Path | None = None,
    fetcher: Callable[[UpdateConfig], tuple[bytes | None, str | None, str | None]] | None = None,
    now_utc: datetime | None = None,
) -> UpdateCheckResult:
    """Execute one explicit manual update check and persist minimal non-identifying state."""
    prefs = load_update_preferences(prefs_path)

    if not config.is_configured():
        prefs["last_status"] = "not_configured"
        save_update_preferences(prefs, prefs_path)
        return UpdateCheckResult(
            status="not_configured",
            message="Update service is not configured yet. Your application remains available offline.",
            installed_version=config.installed_version,
        )

    fn = fetcher or _fetch_static_manifest
    raw_bytes, err_status, err_msg = fn(config)
    if err_status is not None or raw_bytes is None:
        final_status = err_status or "service_unavailable"
        prefs["last_status"] = final_status
        save_update_preferences(prefs, prefs_path)
        return UpdateCheckResult(
            status=final_status,
            message=err_msg or "Unable to check for updates. Your offline forensic tools remain available.",
            installed_version=config.installed_version,
        )

    if len(raw_bytes) > config.max_manifest_bytes:
        prefs["last_status"] = "invalid_response"
        save_update_preferences(prefs, prefs_path)
        return UpdateCheckResult(
            status="invalid_response",
            message="Update manifest exceeded maximum allowed size (64 KiB).",
            installed_version=config.installed_version,
        )

    try:
        manifest = verify_manifest_envelope(
            raw_bytes,
            config.trusted_public_key_b64,
            now_utc=now_utc,
            allowed_download_hosts=config.trusted_download_hosts,
        )
    except SignatureVerificationError as exc:
        prefs["last_status"] = "signature_failed"
        save_update_preferences(prefs, prefs_path)
        return UpdateCheckResult(
            status="signature_failed",
            message=f"Update metadata verification failed: {exc}",
            installed_version=config.installed_version,
        )
    except ManifestError as exc:
        err_text = str(exc)
        st_code = "unsupported_platform" if "Unsupported platform" in err_text else "invalid_response"
        prefs["last_status"] = st_code
        save_update_preferences(prefs, prefs_path)
        return UpdateCheckResult(
            status=st_code,
            message=err_text,
            installed_version=config.installed_version,
        )

    now_iso = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
    cmp_status = compare_versions(config.installed_version, manifest["version"], channel=config.channel)

    if cmp_status == "invalid":
        prefs["last_status"] = "invalid_response"
        save_update_preferences(prefs, prefs_path)
        return UpdateCheckResult(
            status="invalid_response",
            message="Remote version string is invalid.",
            installed_version=config.installed_version,
        )

    if cmp_status in ("equal", "older", "prerelease_excluded"):
        prefs["last_successful_check_utc"] = now_iso
        prefs["last_verified_version"] = manifest["version"]
        prefs["last_status"] = "up_to_date"
        save_update_preferences(prefs, prefs_path)
        return UpdateCheckResult(
            status="up_to_date",
            message=f"You are running the latest available version ({config.installed_version}).",
            installed_version=config.installed_version,
            available_version=manifest["version"],
            manifest=manifest,
            checked_at_utc=now_iso,
        )

    # Newer version found — require explicit public_distribution_approved=True
    if manifest.get("public_distribution_approved") is not True:
        prefs["last_successful_check_utc"] = now_iso
        prefs["last_verified_version"] = manifest["version"]
        prefs["last_status"] = "not_publicly_approved"
        save_update_preferences(prefs, prefs_path)
        return UpdateCheckResult(
            status="not_publicly_approved",
            message="A newer release metadata entry exists, but it is not yet approved for public distribution.",
            installed_version=config.installed_version,
            available_version=manifest["version"],
            manifest=manifest,
            checked_at_utc=now_iso,
            download_allowed=False,
        )

    prefs["last_successful_check_utc"] = now_iso
    prefs["last_verified_version"] = manifest["version"]
    prefs["last_status"] = "update_available"
    save_update_preferences(prefs, prefs_path)
    return UpdateCheckResult(
        status="update_available",
        message="A new version of ConvFormer-Nano is available.",
        installed_version=config.installed_version,
        available_version=manifest["version"],
        manifest=manifest,
        checked_at_utc=now_iso,
        download_allowed=bool(manifest.get("download_url")),
    )
