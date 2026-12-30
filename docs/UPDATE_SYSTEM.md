# ConvFormer-Nano Update System (Phase 11G)

ConvFormer-Nano uses an **optional, manual-only, privacy-preserving** update notification
system. It preserves the offline-first architecture completely:

- **Default mode:** `MANUAL ONLY` (`enabled=False` until trusted key + signed manifest + approved feed exist).
- **Zero background network traffic:** No requests during startup, splash, model loading, inference, PDF generation, shutdown, opening the About page, or Streamlit reruns.
- **No auto-installation:** When a valid signed update is available, **Download Update** only opens an allowlisted HTTPS URL in the user's external default browser.

## Modules (`src/updates/`)

- `config.py` — Trusted hosts, timeouts (`3s` connect / `8s` total / `64 KiB` max), authoritative `PRODUCT_VERSION`, disabled default feed.
- `version_manager.py` — Strict SemVer parser using `packaging.version.Version` (`1.10.0 > 1.9.0`, prerelease exclusion on `stable`).
- `manifest.py` — Strict JSON parser (rejects duplicate keys, `NaN`/`Infinity`, non-HTTPS, credentials, unexpected ports, private IPs, unapproved hosts).
- `signature_verifier.py` — Ed25519 signature verification via `cryptography` (checks exact payload bytes, key length, signature length, `issued_at`/`expires_at` freshness).
- `preferences.py` — Atomic local preferences under `%LOCALAPPDATA%\ConvFormer-Nano\settings\update_preferences.json` (zero device IDs).
- `update_checker.py` — Single-request manual checker (`allow_redirects=False`, `verify=True`, zero query parameters, zero retries).

## Privacy Disclosure

When a user explicitly clicks **Check for Updates**, a single static HTTPS GET is issued with no query parameters, user IDs, media, hashes, or installed version sent. Standard network metadata (such as your IP address) may be visible to the hosting provider; network anonymity is not promised.

## Note on Existing v1.0.0 Builds

The already built/installed v1.0.0 executable and installer from Phases 11B/11C remain unchanged and do **not** contain Phase 11G update notifications until a future rebuild is explicitly authorized.
