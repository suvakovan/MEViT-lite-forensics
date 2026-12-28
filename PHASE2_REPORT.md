# Phase 2: database, integrity and metadata completion report

## 1. Existing implementation inspected

Confirmed checkout origin https://github.com/suvakovan/MEViT-lite-forensics, main at baseline 23170ac. Inspected schema.sql, db_helper.py, integrity.py, pdf_generator.py, streamlit_app.py, test_local.py, requirements_local.txt, .gitignore and README.md before editing. The existing one-table schema and two-step output workflow were reused. Earlier uncommitted Phase 1 changes were preserved.

## 2. Files created

- tests/test_phase2_db_integrity.py
- PHASE2_REPORT.md

## 3. Files modified in Phase 2

- src/db/db_helper.py: reusable validated insertion, query and update APIs; shared transaction logic; PDF collision handling and repeated export reuse.
- src/explain/integrity.py: byte/file hashing, safe EXIF extraction, extended marker scanning and explicit unverified metadata contract.
- src/report/pdf_generator.py: cautious status descriptions and wrapped metadata text.
- app/streamlit_app.py: cautious user-facing metadata description; inference/cache/storage logic preserved.
- tests/test_local.py: metadata status assertion updated for the explicitly required AI-marker precedence; EXIF assertions retained and unverified-provenance assertions added.
- README.md: current metadata semantics, Phase 2 API contracts and verification commands.

The schema, requirements and ignore rules needed no Phase 2 edits. Other outstanding modifications in git status belong to Phase 1.

## 4. Existing functionality preserved

The public initialize/save_maps/save_pdf signatures and inspect_bytes tuple return remain usable by current application/report callers. Existing Streamlit cache behavior avoids duplicate active scan records. Successful inference still writes two UUID-named maps and one row with NULL pdf_path. PDF export updates the same row, serializes concurrent exports and reuses a saved report. Failed writes clean new files and roll back rows. Unknown verdicts through legacy save_maps retain sqlite3.IntegrityError behavior; the new public insert API raises ValueError for invalid input. Native Windows path formatting is retained for compatibility.

Model architecture, training loss, dataset label mapping, preprocessing and Grad-CAM implementation were not modified. No automatic NO_FACE insertion or prediction reuse was added.

## 5. Final database schema

The original schema is unchanged; saved_outputs remains the only application table. sqlite_sequence is an SQLite internal table.

```sql
CREATE TABLE IF NOT EXISTS saved_outputs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    filename         TEXT    NOT NULL,
    sha256           TEXT    NOT NULL,
    verdict          TEXT    NOT NULL CHECK (verdict IN ('REAL', 'FAKE', 'NO_FACE')),
    fake_probability REAL,
    gradcam_path     TEXT,
    ela_path         TEXT,
    pdf_path         TEXT,
    created_at       TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_saved_outputs_sha256 ON saved_outputs(sha256);
```

## 6. Public function signatures

```python
initialize(root=WindowsPath('C:/Users/Solitude/Documents/MEViT-V.2'))
save_maps(name, digest, verdict, probability, gradcam, ela, root=WindowsPath('C:/Users/Solitude/Documents/MEViT-V.2'))
save_pdf(row_id, pdf, root=WindowsPath('C:/Users/Solitude/Documents/MEViT-V.2'))
init_db(db_path='data/local_outputs.db')
insert_scan_output(filename, sha256, verdict, fake_probability, gradcam_path, ela_path, db_path='data/local_outputs.db') -> int
update_pdf_path(record_id, pdf_path, db_path='data/local_outputs.db') -> None
find_by_sha256(sha256, db_path='data/local_outputs.db') -> list[dict]
list_recent_outputs(limit=20, db_path='data/local_outputs.db') -> list[dict]
compute_sha256_bytes(raw_bytes: bytes) -> str
compute_sha256_file(file_path: str) -> str
inspect_metadata(raw_bytes: bytes, filename: str = '') -> dict
inspect_bytes(raw_bytes: bytes)
```

ROOT is the project root and DEFAULT_DB is data/local_outputs.db. New APIs accept absolute database paths for isolated testing; relative paths resolve against ROOT. Duplicate/recent queries return dictionaries ordered by created_at DESC, id DESC. SHA-256 is not unique and a prior prediction is never automatically reused.

## 7. Sample metadata output

Actual output for a synthetic readable PNG without recognized camera metadata:

```json
{
  "status": "metadata_stripped",
  "exif": {},
  "xmp_hits": [],
  "keywords": [],
  "c2pa_available": false,
  "c2pa_marker_present": false,
  "ai_marker_present": false,
  "c2pa": "unverified",
  "provenance_verified": false
}
```

The user-facing message is "No recognized camera metadata found." Generic C2PA/JUMBF/Adobe/generated markers are not AI-origin proof. Specific AI markers produce c2pa_ai_detected, an unverified compatibility status that never assigns REAL or FAKE. All marker results are best-effort byte matches, not authenticated provenance. MP4-like or corrupt bytes are handled without failure; MP4 EXIF remains unavailable. Optional C2PA import/native-dependency errors are guarded and C2PA was not installed.

## 8. Phase 2 tests passed

Executed in the existing Windows Python 3.12.10 .venv:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_phase2_db_integrity.py -v
```

**80 passed, 0 failed** in the final dedicated run. Parameterized cases cover the requested 40 categories plus invalid IDs/limits, partial file failure, PDF collision preservation, concurrent exports and guarded C2PA native-import failure. All media are synthetic and all test databases are temporary.

## 9. Tests failed

**0 failures remain.** The initial local regression run found one Windows separator mismatch between stored PDF paths and the returned Path. Production storage was corrected to preserve native Windows formatting; the existing regression assertion was preserved and both suites rerun successfully.

## 10. Existing regression results and additional verification

```powershell
.venv\Scripts\python.exe -m pytest tests/test_local.py -v
```

**9 passed, 0 failed, 2 third-party protobuf deprecation warnings** in the final dedicated run. This covers MediaPipe blank-face handling, MP4 sampling, metadata, ReportLab PDF generation, Grad-CAM, Streamlit AppTest and rerun/export storage behavior.

An additional combined run wrapped sqlite3.connect to reject access to the actual application database. It passed **89 tests, 0 failed**, with no attempted application-database connections. Before/after size, modification-time and content-digest snapshots of data/ and outputs/ matched. A local application database appeared alongside a new Python process during this work; it was preserved, and the guarded run confirmed tests did not alter it or output artifacts. No real user reports/media were read into test fixtures.

All six modified/new Python files passed syntax checks. git diff confirms src/models, src/training, src/data and src/db/schema.sql remain unchanged. Secret-pattern scanning found no candidates and printed no credential values. The metadata network test blocked socket connection/DNS and urllib access, checked for attempted calls and passed. No external network calls were added to inference/metadata/database operations.

The declared local requirements were installed into the existing .venv for testing after a sandbox network denial was resolved through approved escalation. Package installation used network access; metadata inspection/tests do not require it. pip check reports no broken requirements. CPU torch 2.7.1+cpu was preserved; no NVIDIA/CUDA or TensorFlow distributions are installed. Exactly one OpenCV distribution, opencv-contrib-python, is installed. No training dependencies were deliberately added; MediaPipe's declared transitive dependencies were resolved by pip.

## 11. Remaining issues or blockers

No Phase 2 blocker remains. Two upstream protobuf warnings concern future Python 3.14 compatibility; the target remains Python 3.12. MP4 EXIF extraction and cryptographic C2PA verification are not implemented or claimed. No trained model artifacts are provided; end-to-end trained inference and target-laptop performance remain later-phase work. No full server was launched by the agent; Streamlit compatibility was checked through AppTest and mocked inference.

## 12. Completion status

**Phase 2 complete. GPU hours consumed: zero.** No datasets downloaded, preprocessing implemented, training started, Phase 3 work performed, commits created or changes pushed. Existing database records were preserved. Stop after Phase 2.
