# Numerical Parity Report — Phase 12

## 1. Local CPU Profile Parity (Phase 12E.1, `LOCALLY_REPRODUCED`)
Compared against the 4-thread sequential reference on deterministic single-image and sequential 8-frame video inputs (both single-pass and Flip-TTA):
- `power_saver` (2t), `automatic` (4t), `balanced` (4t), `performance` (8t), `custom` (6t): **ALL `PASS`** with **`0.0`** max logit error, **`0.0`** max probability error, **`0.0`** max feature error, **`1.0000000000`** cosine similarity, `0` verdict/threshold/representative-frame/nonfinite errors.

## 2. Full Validation Engine Parity — Kaggle Cells 51–60 (`REPORTED_EXTERNAL`)
- Original commit `8b2e7fe0b839112d1e8e7f70201f301dbf9e4980` vs optimized commit `d52500122a2b84099b2e938cf84f8449e9ecd220`, identical `mevit_int8.onnx` on Kaggle (`Python 3.13.18`, `ORT 1.32.0`, `NumPy 2.1.3`, `2c/4t`).
- FF++ comparisons: `7,036` | AI comparisons: `354` | Total: **`7,390`**.
- Exact numerical agreement: **`100%`** (`0.0` max logit/prob/feature error, `0` verdict disagreements, `0` threshold changes, `0` failures).
- **Important distinction:** 100% numerical agreement measures **engine equivalence**, NOT 100% classification accuracy.

## 3. Rejected Optimizations
- Lowering ORT graph optimization below `ORT_ENABLE_ALL` (Phase 12B): **FAIL** (`0.0155–0.0217` logit error).
- Cross-frame Dynamic Linear INT8 batching (Phase 12C): **FAIL** (`0.0848–0.1498` logit error, `0.0102–0.0193` prob error, up to 2 representative-frame changes).
