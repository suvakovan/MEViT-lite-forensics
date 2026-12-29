from contextlib import closing
from pathlib import Path
from numbers import Integral, Real
import math
import re
import sqlite3

ROOT = Path(__file__).resolve().parents[2]


DEFAULT_DB = "data/local_outputs.db"
VERDICTS = {"REAL", "FAKE", "NO_FACE"}


def _db_path(db_path):
    path = Path(db_path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise ValueError("sha256 must contain exactly 64 hexadecimal characters")
    return value.lower()


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _artifact_path(value):
    if value is None:
        return None
    path = Path(value)
    if path.is_absolute():
        try:
            path = path.resolve().relative_to(ROOT.resolve())
        except ValueError:
            pass
    return str(path)


def init_db(db_path=DEFAULT_DB):
    """Initialize the one-table schema without replacing existing records."""
    path = _db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(schema)
    return path


def initialize(root=ROOT):
    root = Path(root).resolve()
    path = init_db(root / DEFAULT_DB)
    for name in ("gradcam", "ela", "pdf"):
        (root / "outputs" / name).mkdir(parents=True, exist_ok=True)
    return path


def insert_scan_output(filename, sha256, verdict, fake_probability,
                       gradcam_path, ela_path, db_path=DEFAULT_DB) -> int:
    """Insert one scan, with PDF export deferred to an explicit later update."""
    if not isinstance(verdict, str) or verdict not in VERDICTS:
        raise ValueError("verdict must be REAL, FAKE or NO_FACE")
    digest = _digest(sha256)
    if fake_probability is not None:
        if (isinstance(fake_probability, bool) or not isinstance(fake_probability, Real)
                or not math.isfinite(fake_probability) or not 0 <= fake_probability <= 1):
            raise ValueError("fake_probability must be finite and within [0, 1]")
        fake_probability = float(fake_probability)
    path = init_db(db_path)
    with closing(sqlite3.connect(path)) as db, db:
        cursor = db.execute(
            """INSERT INTO saved_outputs
            (filename,sha256,verdict,fake_probability,gradcam_path,ela_path,pdf_path)
            VALUES (?,?,?,?,?,?,NULL)""",
            (filename, digest, verdict, fake_probability,
             _artifact_path(gradcam_path), _artifact_path(ela_path)),
        )
        return cursor.lastrowid


def _update_pdf(db, record_id, pdf_path):
    cursor = db.execute("UPDATE saved_outputs SET pdf_path = ? WHERE id = ?",
                        (_artifact_path(pdf_path), record_id))
    if cursor.rowcount != 1:
        raise LookupError(f"No saved output with ID {record_id}")


def update_pdf_path(record_id, pdf_path, db_path=DEFAULT_DB) -> None:
    record_id = _positive_integer(record_id, "record_id")
    path = init_db(db_path)
    with closing(sqlite3.connect(path)) as db, db:
        _update_pdf(db, record_id, pdf_path)


def find_by_sha256(sha256, db_path=DEFAULT_DB) -> list[dict]:
    digest = _digest(sha256)
    path = init_db(db_path)
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""SELECT * FROM saved_outputs WHERE sha256 = ?
                             ORDER BY created_at DESC, id DESC""", (digest,)).fetchall()
        return [dict(row) for row in rows]


def list_recent_outputs(limit=20, db_path=DEFAULT_DB) -> list[dict]:
    limit = _positive_integer(limit, "limit")
    path = init_db(db_path)
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""SELECT * FROM saved_outputs
                             ORDER BY created_at DESC, id DESC LIMIT ?""", (limit,)).fetchall()
        return [dict(row) for row in rows]


def save_maps(name, digest, verdict, probability, gradcam, ela, root=ROOT, *, filename_suffix=""):
    from uuid import uuid4

    if verdict not in VERDICTS:
        raise sqlite3.IntegrityError("verdict must be REAL, FAKE or NO_FACE")
    root = Path(root).resolve()
    db_path = initialize(root)
    if gradcam is None and ela is None:
        return insert_scan_output(name, digest, verdict, probability, None, None, db_path=db_path)
    stem = uuid4().hex
    if filename_suffix:
        g_name = f"{stem}{filename_suffix}.png"
        e_name = f"{stem}_ela.png"
    else:
        g_name = f"{stem}.png"
        e_name = f"{stem}.png"
    paths = [Path("outputs", "gradcam", g_name), Path("outputs", "ela", e_name)]
    try:
        for path, content in zip(paths, (gradcam, ela), strict=True):
            if content is not None:
                (root / path).write_bytes(content)
        return insert_scan_output(
            name,
            digest,
            verdict,
            probability,
            paths[0] if gradcam is not None else None,
            paths[1] if ela is not None else None,
            db_path=db_path,
        )
    except Exception:
        for path in paths:
            (root / path).unlink(missing_ok=True)
        raise


def save_pdf(row_id, pdf, root=ROOT, *, preferred_filename=None):
    """Serialize repeated clicks and preserve the first successful export."""
    from uuid import uuid4

    row_id = _positive_integer(row_id, "row_id")
    root = Path(root).resolve()
    db_path = initialize(root)
    path = None
    try:
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT gradcam_path,pdf_path FROM saved_outputs WHERE id=?", (row_id,)
            ).fetchone()
            if not row:
                raise LookupError("Missing inference record")
            if row[1]:
                previous = (root / row[1]).resolve()
                if previous.is_relative_to((root / "outputs/pdf").resolve()) and previous.is_file():
                    return previous.relative_to(root)
            if preferred_filename:
                safe_name = Path(str(preferred_filename)).name
                if not safe_name.lower().endswith(".pdf"):
                    safe_name += ".pdf"
                safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", safe_name)
                relative = Path("outputs", "pdf", safe_name)
            else:
                stem = Path(row[0]).stem if row[0] else uuid4().hex
                relative = Path("outputs", "pdf", stem + ".pdf")
            if (root / relative).exists():
                relative = Path("outputs", "pdf", f"{Path(relative).stem}_{uuid4().hex[:8]}.pdf")
            candidate = root / relative
            with candidate.open("xb") as output:
                path = candidate
                output.write(pdf)
            _update_pdf(db, row_id, relative)
            return relative
    except Exception:
        if path is not None:
            path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    print(initialize())
