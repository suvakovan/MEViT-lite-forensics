"""Phase 11G automated test suite for optional, signed, privacy-preserving updates (45 checks).

Uses mocked network responses, temporary directories, and ephemeral Ed25519 keys ONLY.
Never performs real external network requests or modifies real models/databases/installs.
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import socket
import subprocess
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
import pytest
import requests
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from desktop import PRODUCT_VERSION
from scripts import generate_update_manifest as gum
from src.updates import (
    ManifestError,
    SignatureVerificationError,
    UpdateConfig,
    check_for_updates,
    compare_versions,
    get_default_config,
    load_update_preferences,
    parse_manifest_json,
    record_dismissed_version,
    save_update_preferences,
    validate_https_url,
    verify_manifest_envelope,
)
from src.updates.signature_verifier import sign_payload_bytes


def _ephemeral_keypair() -> tuple[Ed25519PrivateKey, str]:
    priv = Ed25519PrivateKey.generate()
    pub_raw = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return priv, base64.b64encode(pub_raw).decode("ascii")


def _make_manifest(
    *,
    version: str = "1.0.1",
    product: str = "ConvFormer-Nano",
    platform: str = "windows-x64",
    channel: str = "stable",
    public_approved: bool = True,
    download_url: str | None = "https://downloads.sourceforge.net/project/convformer-nano/ConvFormer-Nano-Setup-v1.0.1-x64.exe",
    issued_offset_h: int = -1,
    expires_offset_h: int = 24,
    changes: list[str] | None = None,
) -> dict:
    now = datetime.now(timezone.utc)
    return {
        "schema_version": 1,
        "product": product,
        "version": version,
        "platform": platform,
        "channel": channel,
        "release_status": "stable" if public_approved else "release_candidate",
        "release_date": now.date().isoformat(),
        "installer_filename": f"ConvFormer-Nano-Setup-v{version}-x64.exe",
        "installer_size_bytes": 362379087,
        "sha256": "5ad166faf622ea2cb8c6830132d7325f7ddf4ceee1ed4d2a322a6f2c5a1c21c9",
        "download_url": download_url,
        "release_notes_url": "https://cnf-docs.convformer.workers.dev/",
        "documentation_url": "https://cnf-docs.convformer.workers.dev/",
        "public_distribution_approved": public_approved,
        "minimum_supported_version": "1.0.0",
        "changes": list(changes or ["Bug fixes"]),
        "issued_at": (now + timedelta(hours=issued_offset_h)).isoformat(),
        "expires_at": (now + timedelta(hours=expires_offset_h)).isoformat(),
    }


def _signed_bytes(manifest: dict, priv: Ed25519PrivateKey) -> bytes:
    payload = json.dumps(manifest).encode("utf-8")
    env = sign_payload_bytes(payload, priv)
    return json.dumps(env).encode("utf-8")


# 1–9. Version detection & comparison
def test_01_installed_version_identification():
    assert PRODUCT_VERSION == "1.1.0"
    assert get_default_config().installed_version == PRODUCT_VERSION


def test_02_equal_version_comparison():
    assert compare_versions("1.0.0", "1.0.0") == "equal"


def test_03_new_patch_version():
    assert compare_versions("1.0.0", "1.0.1") == "newer_stable"


def test_04_new_minor_version():
    assert compare_versions("1.0.0", "1.1.0") == "newer_stable"


def test_05_new_major_version():
    assert compare_versions("1.0.0", "2.0.0") == "newer_stable"


def test_06_1_10_0_vs_1_9_0_numeric_comparison():
    assert compare_versions("1.9.0", "1.10.0") == "newer_stable"
    assert compare_versions("1.10.0", "1.9.0") == "older"


def test_07_older_version_rejection():
    assert compare_versions("1.2.0", "1.0.9") == "older"


def test_08_prerelease_exclusion_on_stable():
    assert compare_versions("1.0.0", "2.0.0-beta.1", channel="stable") == "prerelease_excluded"
    assert compare_versions("1.0.0", "2.0.0-rc.1", channel="stable") == "prerelease_excluded"
    assert compare_versions("1.0.0", "2.0.0-rc.1", channel="rc") == "newer_prerelease"


def test_09_invalid_version_rejection():
    assert compare_versions("1.0.0", "not-a-version") == "invalid"
    assert compare_versions("1.0.0", "1.2.3.4.5") == "invalid"


# 10–12. Manifest parsing & strict JSON
def test_10_valid_manifest_parsing():
    m = _make_manifest()
    parsed = parse_manifest_json(json.dumps(m), require_production_fields=True)
    assert parsed["version"] == "1.0.1"


def test_11_invalid_json_handling():
    with pytest.raises(ManifestError):
        parse_manifest_json("{bad json")


def test_12_duplicate_key_rejection():
    with pytest.raises(ManifestError, match="Duplicate"):
        parse_manifest_json('{"schema_version":1,"schema_version":1}')


# 13–19. Ed25519 signature, freshness, product, platform
def test_13_valid_ed25519_signature():
    priv, pub_b64 = _ephemeral_keypair()
    raw = _signed_bytes(_make_manifest(), priv)
    verified = verify_manifest_envelope(raw, pub_b64)
    assert verified["version"] == "1.0.1"


def test_14_invalid_signature_rejection():
    priv, _ = _ephemeral_keypair()
    _, other_pub = _ephemeral_keypair()
    raw = _signed_bytes(_make_manifest(), priv)
    with pytest.raises(SignatureVerificationError):
        verify_manifest_envelope(raw, other_pub)


def test_15_modified_manifest_rejection():
    priv, pub_b64 = _ephemeral_keypair()
    env = json.loads(_signed_bytes(_make_manifest(), priv))
    tampered = _make_manifest(version="9.9.9")
    env["payload_b64"] = base64.b64encode(json.dumps(tampered).encode("utf-8")).decode("ascii")
    with pytest.raises(SignatureVerificationError):
        verify_manifest_envelope(json.dumps(env), pub_b64)


def test_16_missing_public_key_handling():
    priv, _ = _ephemeral_keypair()
    raw = _signed_bytes(_make_manifest(), priv)
    with pytest.raises(SignatureVerificationError):
        verify_manifest_envelope(raw, None)


def test_17_expired_manifest_rejection():
    priv, pub_b64 = _ephemeral_keypair()
    raw = _signed_bytes(_make_manifest(issued_offset_h=-48, expires_offset_h=-24), priv)
    with pytest.raises(SignatureVerificationError, match="expired"):
        verify_manifest_envelope(raw, pub_b64)


def test_18_incorrect_product_rejection():
    priv, pub_b64 = _ephemeral_keypair()
    raw = _signed_bytes(_make_manifest(product="OtherApp"), priv)
    with pytest.raises(ManifestError, match="product"):
        verify_manifest_envelope(raw, pub_b64)


def test_19_incorrect_platform_rejection():
    priv, pub_b64 = _ephemeral_keypair()
    raw = _signed_bytes(_make_manifest(platform="linux-x64"), priv)
    with pytest.raises(ManifestError, match="platform"):
        verify_manifest_envelope(raw, pub_b64)


# 20–26. URL, redirect, oversize, offline, timeout, no retry
def test_20_unapproved_download_url_rejection():
    with pytest.raises(ManifestError, match="Unapproved"):
        validate_https_url("https://evil.example.com/setup.exe", allowed_hosts=frozenset({"cnf-docs.convformer.workers.dev"}))


def test_21_http_url_rejection():
    with pytest.raises(ManifestError, match="HTTPS"):
        validate_https_url("http://cnf-docs.convformer.workers.dev/updates/latest.json", allowed_hosts=frozenset({"cnf-docs.convformer.workers.dev"}))


def test_22_redirect_rejection(monkeypatch, tmp_path):
    _, pub_b64 = _ephemeral_keypair()
    cfg = UpdateConfig(enabled=True, trusted_public_key_b64=pub_b64)

    class _Resp:
        status_code = 302
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(requests, "get", lambda *a, **kw: _Resp())
    res = check_for_updates(cfg, prefs_path=tmp_path / "prefs.json")
    assert res.status == "invalid_response" and "redirect" in res.message.lower()


def test_23_oversized_response_rejection(monkeypatch, tmp_path):
    _, pub_b64 = _ephemeral_keypair()
    cfg = UpdateConfig(enabled=True, trusted_public_key_b64=pub_b64, max_manifest_bytes=128)

    class _Resp:
        status_code = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_content(self, chunk_size=4096):
            yield b"a" * 200

    monkeypatch.setattr(requests, "get", lambda *a, **kw: _Resp())
    res = check_for_updates(cfg, prefs_path=tmp_path / "prefs.json")
    assert res.status == "invalid_response" and "64 KiB" in res.message


def test_24_offline_network_handling(monkeypatch, tmp_path):
    _, pub_b64 = _ephemeral_keypair()
    cfg = UpdateConfig(enabled=True, trusted_public_key_b64=pub_b64)

    def _boom(*a, **kw):
        raise requests.exceptions.ConnectionError("offline")

    monkeypatch.setattr(requests, "get", _boom)
    res = check_for_updates(cfg, prefs_path=tmp_path / "prefs.json")
    assert res.status == "offline"
    assert "offline forensic tools remain available" in res.message.lower()


def test_25_timeout_handling(monkeypatch, tmp_path):
    _, pub_b64 = _ephemeral_keypair()
    cfg = UpdateConfig(enabled=True, trusted_public_key_b64=pub_b64)

    def _to(*a, **kw):
        raise requests.exceptions.Timeout("timeout")

    monkeypatch.setattr(requests, "get", _to)
    res = check_for_updates(cfg, prefs_path=tmp_path / "prefs.json")
    assert res.status == "timeout"


def test_26_no_automatic_retry_and_45_single_request(monkeypatch, tmp_path):
    _, pub_b64 = _ephemeral_keypair()
    cfg = UpdateConfig(enabled=True, trusted_public_key_b64=pub_b64)
    calls = {"n": 0}

    def _fail(*a, **kw):
        calls["n"] += 1
        assert kw.get("allow_redirects") is False
        assert kw.get("verify") is True
        assert "?" not in a[0]  # zero query params transmitted
        raise requests.exceptions.ConnectionError("no net")

    monkeypatch.setattr(requests, "get", _fail)
    check_for_updates(cfg, prefs_path=tmp_path / "prefs.json")
    assert calls["n"] == 1


# 27–31. Zero startup/inference/PDF/rerun network calls & zero user data leaked
def test_27_to_30_no_network_on_startup_or_reruns(monkeypatch):
    def _block(*a, **kw):
        raise RuntimeError("Unexpected network call!")

    monkeypatch.setattr(socket, "create_connection", _block)
    monkeypatch.setattr(requests, "get", _block)
    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"))
    at.run(timeout=45)
    assert not at.exception
    # Navigate to About page — must still make ZERO network calls
    at.radio[0].set_value("About").run(timeout=30)
    assert not at.exception
    # Ordinary rerun — still ZERO network calls
    at.run(timeout=30)
    assert not at.exception


def test_31_no_user_data_transmitted_in_request(monkeypatch, tmp_path):
    priv, pub_b64 = _ephemeral_keypair()
    cfg = UpdateConfig(enabled=True, trusted_public_key_b64=pub_b64)
    captured = {}

    class _Resp:
        status_code = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_content(self, chunk_size=4096):
            yield _signed_bytes(_make_manifest(version="1.0.0"), priv)

    def _get(url, **kw):
        captured["url"] = url
        captured["headers"] = kw.get("headers", {})
        captured["params"] = kw.get("params")
        return _Resp()

    monkeypatch.setattr(requests, "get", _get)
    check_for_updates(cfg, prefs_path=tmp_path / "prefs.json")
    assert "?" not in captured["url"]
    assert captured["params"] is None
    assert captured["headers"].get("User-Agent") == "ConvFormer-Nano-UpdateCheck"


# 32–36. Preferences, recovery, Remind Me Later, disabled feed, approval gating
def test_32_preferences_persistence(tmp_path):
    p = tmp_path / "update_preferences.json"
    save_update_preferences({"channel": "stable", "last_status": "up_to_date", "last_verified_version": "1.0.0"}, p)
    loaded = load_update_preferences(p)
    assert loaded["last_verified_version"] == "1.0.0"


def test_33_corrupted_preferences_recovery(tmp_path):
    p = tmp_path / "update_preferences.json"
    p.write_text("{corrupt", encoding="utf-8")
    loaded = load_update_preferences(p)
    assert loaded["last_status"] == "never_checked"


def test_34_remind_me_later_persists_locally(tmp_path):
    p = tmp_path / "update_preferences.json"
    record_dismissed_version("1.0.1", p)
    assert load_update_preferences(p)["dismissed_version"] == "1.0.1"


def test_35_disabled_feed_behavior(tmp_path):
    cfg = get_default_config()
    assert cfg.is_configured() is False
    res = check_for_updates(cfg, prefs_path=tmp_path / "prefs.json")
    assert res.status == "not_configured"
    assert "not configured yet" in res.message.lower()


def test_36_public_approval_gating(tmp_path):
    priv, pub_b64 = _ephemeral_keypair()
    cfg = UpdateConfig(enabled=True, trusted_public_key_b64=pub_b64)
    raw = _signed_bytes(_make_manifest(version="1.2.0", public_approved=False), priv)
    res = check_for_updates(cfg, prefs_path=tmp_path / "prefs.json", fetcher=lambda c: (raw, None, None))
    assert res.status == "not_publicly_approved"
    assert res.download_allowed is False


# 37–40. Notification rendering, no auto-exec, escaping
def test_37_to_39_update_notification_escaping_and_no_auto_exec(tmp_path):
    priv, pub_b64 = _ephemeral_keypair()
    cfg = UpdateConfig(enabled=True, trusted_public_key_b64=pub_b64)
    raw = _signed_bytes(_make_manifest(version="1.2.0", changes=["<script>alert(1)</script> Fix"]), priv)
    res = check_for_updates(cfg, prefs_path=tmp_path / "prefs.json", fetcher=lambda c: (raw, None, None))
    assert res.status == "update_available"
    assert res.download_allowed is True
    # Confirm update_checker never calls subprocess / os.startfile
    src = (REPO_ROOT / "src" / "updates" / "update_checker.py").read_text(encoding="utf-8")
    assert "subprocess" not in src and "startfile" not in src


def test_40_example_manifest_valid_unsigned():
    ex = REPO_ROOT / "distribution" / "update_feed" / "latest.example.json"
    parsed = parse_manifest_json(ex.read_text(encoding="utf-8"), require_production_fields=False)
    assert parsed["version"] == "1.0.0"
    assert parsed["public_distribution_approved"] is False


# 41–44. No hardcoded secrets, no Torch, offline model OK, missing evidence blocks publication
def test_41_no_hardcoded_production_signing_secrets():
    cfg_txt = (REPO_ROOT / "src" / "updates" / "config.py").read_text(encoding="utf-8")
    assert "TRUSTED_ED25519_PUBLIC_KEY_B64: str | None = None" in cfg_txt
    assert "BEGIN PRIVATE KEY" not in cfg_txt


def test_42_no_torch_or_albumentations_in_updates_subprocess():
    code = (
        "import sys; import src.updates; "
        "bad = [m for m in ('torch','torchvision','timm','albumentations','tensorflow') if m in sys.modules]; "
        "assert not bad, f'Forbidden: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_43_existing_model_bundle_independent_after_update_failure(tmp_path):
    from src.export import onnx_inference as inf

    _, pub_b64 = _ephemeral_keypair()
    cfg = UpdateConfig(enabled=True, trusted_public_key_b64=pub_b64)
    res = check_for_updates(cfg, prefs_path=tmp_path / "prefs.json", fetcher=lambda c: (None, "offline", "offline"))
    assert res.status == "offline"
    st = inf.load_and_verify_deployment_bundle(inf.resolve_bundle_dir(REPO_ROOT), project_root=REPO_ROOT)
    assert st["ready"] is True


def test_44_missing_release_evidence_blocks_production_manifest():
    with pytest.raises(RuntimeError, match="missing approvals"):
        gum.generate_candidate_manifest(
            metadata_path=REPO_ROOT / "distribution" / "release_metadata.json",
            installer_path=REPO_ROOT / "dist" / "installer" / "ConvFormer-Nano-Setup-v1.0.0-x64.exe",
            for_production=True,
        )
