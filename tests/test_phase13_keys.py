"""Phase 13 key manager tests — hashing, creation, expiry, revocation, rotation & isolation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.api.key_manager as km


def test_create_verify_and_raw_key_absent_from_db(tmp_path):
    db = tmp_path / "api_keys.db"
    created = km.create_api_key(db, label="Unit Test Key", daily_limit=50)
    raw = created["raw_key"]
    assert raw.startswith("cfn_live_")
    assert created["key_prefix"] == raw[:14]

    # Raw key must NEVER appear anywhere in SQLite table
    conn = sqlite3.connect(str(db))
    rows = conn.execute("SELECT label, key_prefix, key_hash FROM api_keys").fetchall()
    conn.close()
    assert len(rows) == 1
    assert raw not in str(rows)
    assert rows[0][2] == km.hash_api_key(raw)

    verified = km.verify_api_key(db, raw)
    assert verified is not None and verified["label"] == "Unit Test Key"
    assert km.verify_api_key(db, raw + "bad") is None


def test_revoke_expire_and_rotate_key(tmp_path):
    db = tmp_path / "api_keys.db"
    k1 = km.create_api_key(db, label="RotateMe", daily_limit=20)
    assert km.verify_api_key(db, k1["raw_key"]) is not None

    k2 = km.rotate_api_key(db, k1["id"])
    assert k2 is not None and k2["raw_key"] != k1["raw_key"]
    assert km.verify_api_key(db, k1["raw_key"]) is None
    assert km.verify_api_key(db, k2["raw_key"]) is not None

    assert km.revoke_api_key(db, k2["id"]) is True
    assert km.verify_api_key(db, k2["raw_key"]) is None

    past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    k_exp = km.create_api_key(db, label="Expired", expires_at=past)
    assert km.verify_api_key(db, k_exp["raw_key"]) is None


def test_atomic_daily_quota_and_multiple_independent_keys(tmp_path):
    db = tmp_path / "api_keys.db"
    ka = km.create_api_key(db, label="KeyA", daily_limit=2)
    kb = km.create_api_key(db, label="KeyB", daily_limit=5)

    assert km.check_and_consume_daily_quota(db, ka["id"], 2) == (True, 1)
    assert km.check_and_consume_daily_quota(db, ka["id"], 2) == (True, 0)
    assert km.check_and_consume_daily_quota(db, ka["id"], 2) == (False, 0)
    # KeyB unaffected
    assert km.check_and_consume_daily_quota(db, kb["id"], 5) == (True, 4)

    km.record_request_outcome(db, ka["id"], media_kind="image", latency_ms=25.0, failed=False)
    ua = km.get_api_key_usage(db, key_id=ka["id"], label="KeyA", key_prefix=ka["key_prefix"], auth_source="sqlite_key", daily_limit=2)
    ub = km.get_api_key_usage(db, key_id=kb["id"], label="KeyB", key_prefix=kb["key_prefix"], auth_source="sqlite_key", daily_limit=5)
    assert ua["today_requests"] == 2 and ua["remaining_daily_quota"] == 0 and ua["image_requests"] == 1
    assert ub["today_requests"] == 1 and ub["remaining_daily_quota"] == 4
