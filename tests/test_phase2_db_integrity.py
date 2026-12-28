"""Phase 2 contracts exercised with temporary databases and synthetic media only."""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import builtins
import importlib.util
import math
from pathlib import Path
import socket
import sqlite3
import urllib.request

import pytest
from PIL import Image

from src.db import db_helper as db
from src.explain import integrity as integrity

DIGEST = sha256(b"synthetic").hexdigest()


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "nested" / "outputs.db"


def insert(path, **kwargs):
    values = dict(filename="face.png", sha256=DIGEST, verdict="REAL",
                  fake_probability=0.1, gradcam_path="outputs/gradcam/a.png",
                  ela_path="outputs/ela/a.png", db_path=path)
    values.update(kwargs)
    return db.insert_scan_output(**values)


def rows(path):
    return db.list_recent_outputs(100, path)


def image_bytes(fmt="PNG", exif=None):
    output = BytesIO()
    Image.new("RGB", (24, 24), (60, 90, 120)).save(
        output, fmt, **({"exif": exif} if exif is not None else {}))
    return output.getvalue()


def test_initialization_schema_and_index(db_path):
    assert db.init_db(db_path) == db_path
    with closing(sqlite3.connect(db_path)) as conn:
        tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
        assert tables == [("saved_outputs",)]
        assert [r[1] for r in conn.execute("PRAGMA table_info(saved_outputs)")] == [
            "id", "filename", "sha256", "verdict", "fake_probability",
            "gradcam_path", "ela_path", "pdf_path", "created_at"]
        assert "idx_saved_outputs_sha256" in [r[1] for r in conn.execute("PRAGMA index_list(saved_outputs)")]
        plan = conn.execute("EXPLAIN QUERY PLAN SELECT * FROM saved_outputs WHERE sha256=?", (DIGEST,)).fetchall()
        assert any("idx_saved_outputs_sha256" in r[3] for r in plan)


def test_repeat_initialization_preserves_records(db_path):
    key = insert(db_path)
    before = rows(db_path)
    db.init_db(db_path)
    assert rows(db_path) == before and before[0]["id"] == key


def test_relative_db_path_is_project_root_relative(tmp_path, monkeypatch):
    root = tmp_path / "project"
    monkeypatch.setattr(db, "ROOT", root)
    monkeypatch.chdir(tmp_path)
    assert db.init_db() == root / "data/local_outputs.db"
    assert db.init_db("another/file.db") == root / "another/file.db"


@pytest.mark.parametrize("verdict,probability", [("REAL", 0.0), ("FAKE", 1.0), ("NO_FACE", None)])
def test_insert_record(db_path, verdict, probability):
    key = insert(db_path, verdict=verdict, fake_probability=probability,
                 gradcam_path=None, ela_path=None)
    [record] = rows(db_path)
    assert isinstance(key, int) and key == record["id"]
    assert record["verdict"] == verdict and record["fake_probability"] == probability
    assert record["gradcam_path"] is None and record["ela_path"] is None
    assert record["pdf_path"] is None


def test_artifact_paths_and_uppercase_digest(db_path, monkeypatch, tmp_path):
    monkeypatch.setattr(db, "ROOT", tmp_path)
    insert(db_path, sha256=DIGEST.upper(), gradcam_path=tmp_path / "outputs/gradcam/a.png")
    assert rows(db_path)[0]["gradcam_path"] == str(Path("outputs/gradcam/a.png"))
    assert db.find_by_sha256(DIGEST.upper(), db_path)[0]["sha256"] == DIGEST


def test_pdf_update_only_changes_selected_row(db_path):
    first, second = insert(db_path), insert(db_path)
    before = {r["id"]: r for r in rows(db_path)}
    db.update_pdf_path(first, Path("outputs/pdf/report.pdf"), db_path)
    db.update_pdf_path(first, Path("outputs/pdf/report.pdf"), db_path)
    after = {r["id"]: r for r in rows(db_path)}
    assert len(after) == 2 and after[second] == before[second]
    assert after[first] == {**before[first], "pdf_path": str(Path("outputs/pdf/report.pdf"))}


def test_update_missing_id(db_path):
    with pytest.raises(LookupError, match="No saved output"):
        db.update_pdf_path(900, "outputs/pdf/missing.pdf", db_path)
    assert rows(db_path) == []


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "1", None])
def test_invalid_record_ids(db_path, bad):
    with pytest.raises(ValueError, match="positive integer"):
        db.update_pdf_path(bad, "a.pdf", db_path)


def test_duplicates_and_order(db_path):
    first, second, third = insert(db_path), insert(db_path), insert(db_path)
    # Timestamp order takes precedence over ID; equal timestamps break ties by ID.
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("UPDATE saved_outputs SET created_at=?", ("2000-01-01 00:00:00",))
        conn.execute("UPDATE saved_outputs SET created_at=? WHERE id=?", ("2030-01-01 00:00:00", first))
    assert [r["id"] for r in db.find_by_sha256(DIGEST, db_path)] == [first, third, second]
    assert db.find_by_sha256("0" * 64, db_path) == []
    assert [r["id"] for r in db.list_recent_outputs(2, db_path)] == [first, third]


def test_recent_default_limit(db_path):
    for _ in range(23):
        insert(db_path)
    assert len(db.list_recent_outputs(db_path=db_path)) == 20


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "20", None, math.inf])
def test_invalid_limits(db_path, bad):
    with pytest.raises(ValueError, match="positive integer"):
        db.list_recent_outputs(bad, db_path)


@pytest.mark.parametrize("bad", ["real", "UNKNOWN", "", None, 1])
def test_invalid_verdicts(db_path, bad):
    with pytest.raises(ValueError, match="verdict"):
        insert(db_path, verdict=bad)


@pytest.mark.parametrize("bad", ["", "a" * 63, "a" * 65, "g" * 64, None, b"a" * 64, "' OR 1=1 --"])
def test_invalid_digests(db_path, bad):
    for call in (lambda: insert(db_path, sha256=bad), lambda: db.find_by_sha256(bad, db_path)):
        with pytest.raises(ValueError, match="sha256"):
            call()


@pytest.mark.parametrize("bad", [-0.01, 1.01, math.nan, math.inf, -math.inf, "0.5", True])
def test_invalid_probabilities(db_path, bad):
    with pytest.raises(ValueError, match="fake_probability"):
        insert(db_path, fake_probability=bad)


def test_parameterized_special_characters(db_path):
    filename = "O'Brien'); DROP TABLE saved_outputs;--.png"
    key = insert(db_path, filename=filename)
    path = "outputs/pdf/O'Brien;--.pdf"
    db.update_pdf_path(key, path, db_path)
    assert rows(db_path)[0]["filename"] == filename
    assert Path(rows(db_path)[0]["pdf_path"]) == Path(path)


def test_failed_insert_rolls_back(db_path):
    insert(db_path)
    before = rows(db_path)
    with pytest.raises(sqlite3.IntegrityError):
        insert(db_path, filename=None)
    assert rows(db_path) == before


def test_save_maps_failure_cleans_files(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("synthetic insert failure")
    monkeypatch.setattr(db, "insert_scan_output", fail)
    with pytest.raises(sqlite3.OperationalError):
        db.save_maps("../../untrusted.png", DIGEST, "FAKE", 0.8, b"cam", b"ela", tmp_path)
    assert list((tmp_path / "outputs/gradcam").iterdir()) == []
    assert list((tmp_path / "outputs/ela").iterdir()) == []
    assert rows(tmp_path / "data/local_outputs.db") == []


def test_partial_map_write_cleans_files(tmp_path, monkeypatch):
    original = Path.write_bytes
    def fail_ela(path, content):
        if path.parent.name == "ela":
            original(path, b"partial")
            raise OSError("synthetic disk failure")
        return original(path, content)
    monkeypatch.setattr(Path, "write_bytes", fail_ela)
    with pytest.raises(OSError):
        db.save_maps("face.png", DIGEST, "REAL", 0.2, b"cam", b"ela", tmp_path)
    assert not list((tmp_path / "outputs/gradcam").iterdir())
    assert not list((tmp_path / "outputs/ela").iterdir())


def test_save_pdf_failure_rolls_back_and_cleans(tmp_path, monkeypatch):
    key = db.save_maps("face.png", DIGEST, "REAL", 0.2, b"cam", b"ela", tmp_path)
    original = db._update_pdf
    def fail(conn, *args):
        original(conn, *args)
        raise sqlite3.OperationalError("synthetic update failure")
    monkeypatch.setattr(db, "_update_pdf", fail)
    with pytest.raises(sqlite3.OperationalError):
        db.save_pdf(key, b"%PDF-fixture", tmp_path)
    assert not list((tmp_path / "outputs/pdf").iterdir())
    assert rows(tmp_path / "data/local_outputs.db")[0]["pdf_path"] is None


def test_save_pdf_repeated_and_safe_filename(tmp_path):
    key = db.save_maps("../../untrusted.png", DIGEST, "REAL", 0.2, b"cam", b"ela", tmp_path)
    path = db.save_pdf(key, b"%PDF-first", tmp_path)
    assert db.save_pdf(key, b"%PDF-second", tmp_path) == path
    assert (tmp_path / path).read_bytes() == b"%PDF-first"
    [record] = rows(tmp_path / "data/local_outputs.db")
    assert Path(record["gradcam_path"]).parts[:2] == ("outputs", "gradcam")
    assert Path(record["ela_path"]).parts[:2] == ("outputs", "ela")
    assert "untrusted" not in str(path) and len(rows(tmp_path / "data/local_outputs.db")) == 1


def test_pdf_collision_preserves_existing_file(tmp_path):
    key = db.save_maps("face.png", DIGEST, "REAL", 0.2, b"cam", b"ela", tmp_path)
    [record] = rows(tmp_path / "data/local_outputs.db")
    occupied = tmp_path / "outputs/pdf" / (Path(record["gradcam_path"]).stem + ".pdf")
    occupied.write_bytes(b"existing")
    result = db.save_pdf(key, b"%PDF-new", tmp_path)
    assert tmp_path / result != occupied and occupied.read_bytes() == b"existing"
    assert db.save_pdf(key, b"%PDF-repeat", tmp_path) == result


def test_concurrent_pdf_exports_reuse_one_file(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    key = db.save_maps("face.png", DIGEST, "REAL", 0.2, b"cam", b"ela", tmp_path)
    with ThreadPoolExecutor(max_workers=3) as pool:
        paths = list(pool.map(lambda _: db.save_pdf(key, b"%PDF-fixture", tmp_path), range(3)))
    assert len(set(paths)) == 1
    assert len(list((tmp_path / "outputs/pdf").iterdir())) == 1
    assert len(rows(tmp_path / "data/local_outputs.db")) == 1


def test_byte_hashes():
    raw = b"unchanged\x00bytes"
    before = bytes(raw)
    assert integrity.compute_sha256_bytes(raw) == integrity.compute_sha256_bytes(before)
    assert integrity.compute_sha256_bytes(raw) != integrity.compute_sha256_bytes(raw + b"x")
    digest = integrity.compute_sha256_bytes(raw)
    assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
    assert raw == before
    assert integrity.compute_sha256_bytes(b"") == sha256(b"").hexdigest()


def test_file_hash_matches_chunks(tmp_path, monkeypatch):
    raw = b"chunk" * 40_000
    path = tmp_path / "sample.bin"
    path.write_bytes(raw)
    original = Path.open
    sizes = []
    class Reader:
        def __init__(self, stream): self.stream = stream
        def __enter__(self): return self
        def __exit__(self, *args): self.stream.close()
        def read(self, size):
            sizes.append(size)
            return self.stream.read(size)
    monkeypatch.setattr(Path, "open", lambda p, *a, **kw: Reader(original(p, *a, **kw)))
    assert integrity.compute_sha256_file(path) == integrity.compute_sha256_bytes(raw)
    assert integrity.compute_sha256_file(str(path)) == sha256(raw).hexdigest()
    assert len(sizes) > 3 and set(sizes) == {64 * 1024}


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        integrity.compute_sha256_file(tmp_path / "missing")


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_image_without_exif(fmt):
    meta = integrity.inspect_metadata(image_bytes(fmt), "synthetic." + fmt.lower())
    assert meta["status"] == "metadata_stripped" and not meta["exif"]
    assert integrity.metadata_description(meta) == "No recognized camera metadata found."


def test_camera_and_nested_exif():
    exif = Image.Exif()
    exif[271], exif[272], exif[305] = "Synthetic Camera", "Model A", "Editor"
    exif[34665] = {36867: "2026:12:28 10:00:00"}
    meta = integrity.inspect_metadata(image_bytes("JPEG", exif))
    assert meta["status"] == "camera_exif_present"
    assert meta["exif"] == dict(Make="Synthetic Camera", Model="Model A", Software="Editor", DateTimeOriginal="2026:12:28 10:00:00")


def test_software_is_not_camera_information():
    exif = Image.Exif(); exif[305] = "Editor"
    meta = integrity.inspect_metadata(image_bytes("JPEG", exif))
    assert meta["exif"]["Software"] == "Editor" and meta["status"] == "metadata_stripped"


@pytest.mark.parametrize("raw", [b"", b"not an image", b"\xff\xd8broken", b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00"])
def test_unavailable_inputs(raw):
    meta = integrity.inspect_metadata(raw, "input.mp4")
    assert meta["status"] == "metadata_unavailable" and meta["provenance_verified"] is False


def test_generic_markers_are_unverified():
    raw = image_bytes() + b" C2PA c2pa JUMBF ADOBE GENERATED c2pa"
    meta = integrity.inspect_metadata(raw)
    assert meta["xmp_hits"] == ["c2pa", "adobe", "generated", "jumbf"]
    assert meta["keywords"] == meta["xmp_hits"]
    assert meta["c2pa_marker_present"] and not meta["ai_marker_present"]
    assert meta["status"] == "metadata_stripped" and not meta["provenance_verified"]
    assert meta["c2pa"] == "unverified"


@pytest.mark.parametrize("marker", sorted(integrity.AI_WORDS))
def test_specific_ai_markers(marker):
    raw = image_bytes() + b" <xmp>" + marker.swapcase().encode("utf-8") + b"</xmp>"
    meta = integrity.inspect_metadata(raw)
    assert marker in meta["xmp_hits"] and meta["ai_marker_present"]
    assert meta["status"] == "c2pa_ai_detected" and not meta["provenance_verified"]
    assert "verdict" not in meta and "fake_probability" not in meta


def test_ai_precedence_over_camera_and_corruption():
    exif = Image.Exif(); exif[271] = "Camera"
    for raw in (image_bytes("JPEG", exif), b"broken"):
        assert integrity.inspect_metadata(raw + b" ai-generated")["status"] == "c2pa_ai_detected"


@pytest.mark.parametrize("error", [ImportError, OSError, RuntimeError])
def test_optional_c2pa_import_failure(monkeypatch, error):
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name == "c2pa": raise error("synthetic unavailable dependency")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    spec = importlib.util.spec_from_file_location("phase2_optional_integrity", integrity.__file__)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    meta = module.inspect_metadata(image_bytes())
    assert not meta["c2pa_available"] and not meta["provenance_verified"]


def test_inspect_bytes_hashes_before_decode(monkeypatch):
    calls = []
    original = integrity.compute_sha256_bytes
    monkeypatch.setattr(integrity, "compute_sha256_bytes", lambda raw: (calls.append("hash"), original(raw))[1])
    def inspect(raw, filename=""):
        assert calls == ["hash"]
        return {"status": "metadata_unavailable", "exif": {}, "keywords": [], "c2pa": "unverified"}
    monkeypatch.setattr(integrity, "inspect_metadata", inspect)
    digest, metadata = integrity.inspect_bytes(b"raw")
    assert digest == sha256(b"raw").hexdigest() and metadata["keywords"] == []


def test_no_network_or_model_verdict(monkeypatch):
    attempts = []
    def blocked(*args, **kwargs):
        attempts.append(True)
        raise AssertionError("unexpected network access")
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(urllib.request, "urlopen", blocked)
    for raw in (image_bytes(), image_bytes() + b" OpenAI c2pa", b"broken"):
        digest, meta = integrity.inspect_bytes(raw)
        assert digest == sha256(raw).hexdigest()
        assert {"status", "exif", "xmp_hits", "keywords", "c2pa_available", "c2pa_marker_present", "ai_marker_present", "c2pa", "provenance_verified"} == set(meta)
        assert "REAL" not in meta.values() and "FAKE" not in meta.values()
        assert meta["provenance_verified"] is False

    assert attempts == []
