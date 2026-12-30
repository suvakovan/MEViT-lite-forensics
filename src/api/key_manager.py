"""Secure SQLite API key & aggregate usage store (completely separate from local_outputs.db).

Stores ONLY SHA-256 key hashes, 14-char display prefixes, labels, metadata, and
aggregate numeric counters. NEVER stores raw API keys, images, frames, file SHA-256
fingerprints, EXIF metadata, filenames, or inference verdicts.
"""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import hmac
import os
from pathlib import Path
import secrets
import sqlite3
import stat
from typing import Any

KEY_PREFIX_TAG = "cfn_live_"
DISPLAY_PREFIX_LEN = 14
ENV_KEY_ID = 0  # Sentinel integer key_id for CFN_API_KEY in api_usage (avoids NULL UNIQUE duplicates)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def hash_api_key(raw_key: str) -> str:
    return sha256(raw_key.encode("utf-8")).hexdigest()


def generate_raw_api_key() -> str:
    return f"{KEY_PREFIX_TAG}{secrets.token_urlsafe(32)}"


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_api_db(db_path: Path) -> None:
    """Initialize independent api_keys.db schema with safe idempotent migrations."""
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS api_keys (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                label TEXT NOT NULL,
                key_prefix TEXT NOT NULL,
                key_hash TEXT UNIQUE NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                requests_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                last_used_at TEXT,
                expires_at TEXT,
                revoked_at TEXT,
                daily_limit INTEGER DEFAULT 100
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS api_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key_id INTEGER NOT NULL,
                usage_date TEXT NOT NULL,
                requests_count INTEGER DEFAULT 0,
                image_requests INTEGER DEFAULT 0,
                video_requests INTEGER DEFAULT 0,
                failed_requests INTEGER DEFAULT 0,
                total_latency_ms REAL DEFAULT 0,
                UNIQUE(key_id, usage_date)
            )
            """
        )
        # Safe column check for any older compatible api_keys schema
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(api_keys)").fetchall()}
        for col_name, col_def in (
            ("expires_at", "TEXT"),
            ("revoked_at", "TEXT"),
            ("daily_limit", "INTEGER DEFAULT 100"),
            ("last_used_at", "TEXT"),
        ):
            if col_name not in cols:
                conn.execute(f"ALTER TABLE api_keys ADD COLUMN {col_name} {col_def}")
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()

    # Best-effort restrictive local file permissions (owner read/write)
    try:
        if os.name == "posix":
            os.chmod(db_path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


def _is_expired(expires_at: str | None) -> bool:
    if not expires_at:
        return False
    try:
        exp = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) >= exp
    except ValueError:
        return True


def create_api_key(
    db_path: Path,
    *,
    label: str,
    expires_at: str | None = None,
    daily_limit: int = 100,
) -> dict[str, Any]:
    """Create a new API key and return the raw key ONCE alongside non-secret metadata."""
    clean_label = " ".join(str(label).strip().split())[:80]
    if not clean_label:
        raise ValueError("API key label must be non-empty")
    if isinstance(daily_limit, bool) or not isinstance(daily_limit, int) or daily_limit < 1 or daily_limit > 100_000:
        raise ValueError("daily_limit must be an integer between 1 and 100000")
    if expires_at is not None:
        exp_s = str(expires_at).strip()
        if not exp_s:
            expires_at = None
        else:
            parsed = datetime.fromisoformat(exp_s.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            expires_at = parsed.isoformat()

    init_api_db(db_path)
    raw_key = generate_raw_api_key()
    prefix = raw_key[:DISPLAY_PREFIX_LEN]
    key_hash = hash_api_key(raw_key)
    now = _utc_now_iso()

    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        cur = conn.execute(
            """
            INSERT INTO api_keys (label, key_prefix, key_hash, is_active, requests_count, created_at, expires_at, daily_limit)
            VALUES (?, ?, ?, 1, 0, ?, ?, ?)
            """,
            (clean_label, prefix, key_hash, now, expires_at, int(daily_limit)),
        )
        key_id = int(cur.lastrowid)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()

    return {
        "id": key_id,
        "label": clean_label,
        "key_prefix": prefix,
        "raw_key": raw_key,  # Returned ONLY at creation time!
        "is_active": True,
        "requests_count": 0,
        "created_at": now,
        "last_used_at": None,
        "expires_at": expires_at,
        "revoked_at": None,
        "daily_limit": int(daily_limit),
    }


def verify_api_key(db_path: Path, raw_key: str) -> dict[str, Any] | None:
    """Verify raw key against active, non-expired, non-revoked SHA-256 hashes (constant-time)."""
    if not raw_key or not isinstance(raw_key, str) or not raw_key.strip():
        return None
    if not db_path.is_file():
        return None
    init_api_db(db_path)
    candidate_hash = hash_api_key(raw_key.strip())
    conn = _connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT id, label, key_prefix, key_hash, is_active, requests_count,
                   created_at, last_used_at, expires_at, revoked_at, daily_limit
            FROM api_keys WHERE key_hash = ?
            """,
            (candidate_hash,),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        # Constant-time dummy comparison
        hmac.compare_digest(candidate_hash, "0" * 64)
        return None
    if not hmac.compare_digest(str(row["key_hash"]), candidate_hash):
        return None
    if int(row["is_active"]) != 1 or row["revoked_at"] is not None:
        return None
    if _is_expired(row["expires_at"]):
        return None
    return {
        "id": int(row["id"]),
        "label": str(row["label"]),
        "key_prefix": str(row["key_prefix"]),
        "auth_source": "sqlite_key",
        "requests_count": int(row["requests_count"]),
        "created_at": row["created_at"],
        "last_used_at": row["last_used_at"],
        "expires_at": row["expires_at"],
        "daily_limit": int(row["daily_limit"] or 100),
    }


def list_api_keys(db_path: Path) -> list[dict[str, Any]]:
    """Return non-secret key metadata only (never hashes or raw keys)."""
    init_api_db(db_path)
    today = _utc_today()
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT k.id, k.label, k.key_prefix, k.is_active, k.requests_count,
                   k.created_at, k.last_used_at, k.expires_at, k.revoked_at, k.daily_limit,
                   COALESCE(u.requests_count, 0) AS today_requests
            FROM api_keys k
            LEFT JOIN api_usage u ON u.key_id = k.id AND u.usage_date = ?
            ORDER BY k.id DESC
            """,
            (today,),
        ).fetchall()
    finally:
        conn.close()

    out: list[dict[str, Any]] = []
    for r in rows:
        expired = _is_expired(r["expires_at"])
        out.append(
            {
                "id": int(r["id"]),
                "label": str(r["label"]),
                "key_prefix": str(r["key_prefix"]),
                "is_active": bool(int(r["is_active"]) == 1 and r["revoked_at"] is None and not expired),
                "revoked": r["revoked_at"] is not None,
                "expired": expired,
                "requests_count": int(r["requests_count"]),
                "today_requests": int(r["today_requests"]),
                "created_at": r["created_at"],
                "last_used_at": r["last_used_at"],
                "expires_at": r["expires_at"],
                "revoked_at": r["revoked_at"],
                "daily_limit": int(r["daily_limit"] or 100),
            }
        )
    return out


def revoke_api_key(db_path: Path, key_id: int) -> bool:
    init_api_db(db_path)
    now = _utc_now_iso()
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        cur = conn.execute(
            "UPDATE api_keys SET is_active = 0, revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
            (now, int(key_id)),
        )
        conn.execute("COMMIT")
        return cur.rowcount > 0
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def rotate_api_key(db_path: Path, key_id: int) -> dict[str, Any] | None:
    """Atomically revoke old key and issue a replacement with same label & daily limit."""
    init_api_db(db_path)
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT label, expires_at, daily_limit FROM api_keys WHERE id = ?",
            (int(key_id),),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    revoke_api_key(db_path, key_id)
    return create_api_key(
        db_path,
        label=str(row["label"]),
        expires_at=row["expires_at"],
        daily_limit=int(row["daily_limit"] or 100),
    )


def check_and_consume_daily_quota(db_path: Path, key_id: int, daily_limit: int) -> tuple[bool, int]:
    """Atomically check & reserve 1 request against daily quota in UTC."""
    init_api_db(db_path)
    today = _utc_today()
    now = _utc_now_iso()
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            INSERT INTO api_usage (key_id, usage_date, requests_count, image_requests, video_requests, failed_requests, total_latency_ms)
            VALUES (?, ?, 0, 0, 0, 0, 0)
            ON CONFLICT(key_id, usage_date) DO NOTHING
            """,
            (int(key_id), today),
        )
        row = conn.execute(
            "SELECT requests_count FROM api_usage WHERE key_id = ? AND usage_date = ?",
            (int(key_id), today),
        ).fetchone()
        current = int(row["requests_count"]) if row else 0
        if current >= int(daily_limit):
            conn.execute("ROLLBACK")
            return False, 0
        conn.execute(
            "UPDATE api_usage SET requests_count = requests_count + 1 WHERE key_id = ? AND usage_date = ?",
            (int(key_id), today),
        )
        if int(key_id) != ENV_KEY_ID:
            conn.execute(
                "UPDATE api_keys SET requests_count = requests_count + 1, last_used_at = ? WHERE id = ?",
                (now, int(key_id)),
            )
        conn.execute("COMMIT")
        return True, max(0, int(daily_limit) - (current + 1))
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def record_request_outcome(
    db_path: Path,
    key_id: int,
    *,
    media_kind: str | None,
    latency_ms: float,
    failed: bool = False,
) -> None:
    """Update aggregate image/video/failure/latency counters (quota already counted once)."""
    init_api_db(db_path)
    today = _utc_today()
    img_inc = 1 if media_kind == "image" else 0
    vid_inc = 1 if media_kind == "video" else 0
    fail_inc = 1 if failed else 0
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            INSERT INTO api_usage (key_id, usage_date, requests_count, image_requests, video_requests, failed_requests, total_latency_ms)
            VALUES (?, ?, 0, ?, ?, ?, ?)
            ON CONFLICT(key_id, usage_date) DO UPDATE SET
                image_requests = image_requests + ?,
                video_requests = video_requests + ?,
                failed_requests = failed_requests + ?,
                total_latency_ms = total_latency_ms + ?
            """,
            (
                int(key_id), today, img_inc, vid_inc, fail_inc, float(max(0.0, latency_ms)),
                img_inc, vid_inc, fail_inc, float(max(0.0, latency_ms)),
            ),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def get_api_key_usage(
    db_path: Path,
    *,
    key_id: int,
    label: str,
    key_prefix: str,
    auth_source: str,
    daily_limit: int,
    last_used_at: str | None = None,
    expires_at: str | None = None,
) -> dict[str, Any]:
    init_api_db(db_path)
    today = _utc_today()
    conn = _connect(db_path)
    try:
        tot_row = conn.execute(
            """
            SELECT COALESCE(SUM(requests_count), 0) AS total_req,
                   COALESCE(SUM(image_requests), 0) AS img_req,
                   COALESCE(SUM(video_requests), 0) AS vid_req,
                   COALESCE(SUM(failed_requests), 0) AS fail_req,
                   COALESCE(SUM(total_latency_ms), 0.0) AS tot_lat
            FROM api_usage WHERE key_id = ?
            """,
            (int(key_id),),
        ).fetchone()
        td_row = conn.execute(
            "SELECT COALESCE(requests_count, 0) AS today_req FROM api_usage WHERE key_id = ? AND usage_date = ?",
            (int(key_id), today),
        ).fetchone()
    finally:
        conn.close()

    total_req = int(tot_row["total_req"])
    today_req = int(td_row["today_req"]) if td_row else 0
    avg_lat = (float(tot_row["tot_lat"]) / total_req) if total_req > 0 else 0.0
    return {
        "label": label,
        "key_prefix": key_prefix,
        "auth_source": auth_source,
        "total_requests": total_req,
        "today_requests": today_req,
        "daily_limit": int(daily_limit),
        "remaining_daily_quota": max(0, int(daily_limit) - today_req),
        "image_requests": int(tot_row["img_req"]),
        "video_requests": int(tot_row["vid_req"]),
        "failed_requests": int(tot_row["fail_req"]),
        "average_latency_ms": round(avg_lat, 2),
        "last_used_at": last_used_at,
        "expires_at": expires_at,
        "expired": _is_expired(expires_at),
    }


def get_aggregate_usage_summary(db_path: Path) -> dict[str, Any]:
    """Return non-sensitive aggregate totals for the local Developer Console Overview/Usage."""
    init_api_db(db_path)
    today = _utc_today()
    keys = list_api_keys(db_path)
    active_keys = [k for k in keys if k["is_active"]]
    conn = _connect(db_path)
    try:
        td = conn.execute(
            """
            SELECT COALESCE(SUM(requests_count), 0) AS reqs,
                   COALESCE(SUM(image_requests), 0) AS imgs,
                   COALESCE(SUM(video_requests), 0) AS vids,
                   COALESCE(SUM(failed_requests), 0) AS fails,
                   COALESCE(SUM(total_latency_ms), 0.0) AS lat
            FROM api_usage WHERE usage_date = ?
            """,
            (today,),
        ).fetchone()
    finally:
        conn.close()
    today_reqs = int(td["reqs"])
    total_daily_cap = sum(k["daily_limit"] for k in active_keys)
    return {
        "active_keys_count": len(active_keys),
        "total_keys_count": len(keys),
        "today_requests": today_reqs,
        "today_image_requests": int(td["imgs"]),
        "today_video_requests": int(td["vids"]),
        "today_failed_requests": int(td["fails"]),
        "remaining_local_quota": max(0, total_daily_cap - sum(k["today_requests"] for k in active_keys)),
        "average_latency_ms": round((float(td["lat"]) / today_reqs) if today_reqs > 0 else 0.0, 2),
    }
