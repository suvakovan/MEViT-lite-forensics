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
