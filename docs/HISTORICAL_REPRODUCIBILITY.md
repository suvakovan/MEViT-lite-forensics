# Historical Reproducibility Review (Cell 60 / 60A)

**Status:** **`REVIEW_REQUIRED`** — root cause **`UNCONFIRMED`**.

## Locally Verified Phase 8 Research Archive
- Archive: `MEViT_Phase8_Research_Reports.zip` (`SHA-256: 1c6e582c9ce871687a9b007fbe0c5f15b71fa2c905ad732a37cf022969b90c05` — **exact match**).
- `quantization_report.json` confirms `selected_mode = dynamic_linear` with candidate SHA-256 digests:
  - `dynamic_linear`: `49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240` (deployed)
  - `dynamic_conv`: `79e2ebb9dc325157e19ac7fb53188b585d1f9f3e6ab87cc1c0aa011520127d83`
  - `static_qdq`: `83e30fe3a98ba1528551178e1b4a968f0f3a9ed826ede7890d35143bcbb848bb`
- `software_versions` metadata was not recorded inside `quantization_report.json` (`None`).

## Reported Historical vs Current Aggregate Drift (`REPORTED_EXTERNAL`)
- Max image metric drift: **`0.2840909091` pp**
- Max overall ROC-AUC drift: **`0.0012367142` pp**
- Max compression ROC-AUC drift: **`0.0054516379` pp**
- Max AI mean-score diff: **`0.000002229902955397378`** (historical AI recall preserved: `true`)
- Single-pass CM — Historical: `TN=509, FP=195, FN=810, TP=2004` vs Current: `TN=511, FP=193, FN=808, TP=2006`
- Flip-TTA CM — Historical: `TN=511, FP=193, FN=752, TP=2062` vs Current: `TN=511, FP=193, FN=752, TP=2062`

## Attribution Limits
- Historical per-sample and per-video INT8 parity are **`NOT_ESTABLISHED`** because historical per-sample predictions are unavailable locally.
- Current original (`8b2e7fe`) and optimized (`d525001`) engines show exact `0.0` numerical agreement under identical runtime conditions.
- No historical results were overwritten, and no calibration or approval flags were modified.
