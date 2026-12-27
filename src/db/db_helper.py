from contextlib import closing
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[2]


def initialize(root=ROOT):
    path = root / "data/local_outputs.db"
    path.parent.mkdir(exist_ok=True)
    for name in ("gradcam", "ela", "pdf"):
        (root / "outputs" / name).mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.executescript(Path(__file__).with_name("schema.sql").read_text())
    return path


def save_maps(name, digest, verdict, probability, gradcam, ela, root=ROOT):
    from uuid import uuid4

    db_path = initialize(root)
    key = uuid4().hex + ".png"
    paths = [Path("outputs", folder, key) for folder in ("gradcam", "ela")]
    try:
        for path, content in zip(paths, (gradcam, ela), strict=True):
            (root / path).write_bytes(content)
        with closing(sqlite3.connect(db_path)) as db, db:
            cursor = db.execute(
                """INSERT INTO saved_outputs
                (filename,sha256,verdict,fake_probability,gradcam_path,ela_path,pdf_path)
                VALUES (?,?,?,?,?,?,NULL)""",
                (name, digest, verdict, probability, *map(str, paths)),
            )
            return cursor.lastrowid
    except Exception:
        for path in paths:
            (root / path).unlink(missing_ok=True)
        raise


def save_pdf(row_id, pdf, root=ROOT):
    """Serialize repeated clicks and preserve the first successful export."""
    db_path = initialize(root)
    path = None
    try:
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT gradcam_path,pdf_path FROM saved_outputs WHERE id=?", (row_id,)
            ).fetchone()
            if not row or not row[0]:
                raise LookupError("Missing inference record")
            relative = Path("outputs", "pdf", Path(row[0]).stem + ".pdf")
            if row[1] and Path(row[1]) == relative and (root / relative).is_file():
                return relative
            path = root / relative
            path.write_bytes(pdf)
            db.execute(
                "UPDATE saved_outputs SET pdf_path = ? WHERE id = ?",
                (str(relative), row_id),
            )
            return relative
    except Exception:
        if path is not None:
            path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    print(initialize())
