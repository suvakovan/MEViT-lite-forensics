# Evaluation Protocol

1. **Binary Label Contract:** `REAL = 0`, `FAKE = 1` (includes FaceForensics++ manipulations and AI-generated human faces). `NO_FACE` is a workflow abstention, never a third class.
2. **Source-Disjoint Splits:** FaceForensics++ videos are grouped by connected components of original numeric source IDs so paired `original`/`manipulated` and `c23`/`c40` frames never cross train/val/test boundaries. `FLUX1_pro` (259 images) is reserved strictly for independent testing.
3. **Validation-Only Calibration:** Threshold selection uses FF++ validation frames (`3,518`) exclusively via Youden's J maximization over `[0.05, 0.95]`. Held-out test data is never used for threshold selection.
4. **Separate Reporting:** Image-level, video-level, compression-wise (`c23`/`c40`), manipulation-wise, and fake-only AI recall (`FLUX1_pro`) are reported separately. Fake-only recall is never presented as mixed-class accuracy.
5. **ONNX Numerical Validation (`phase8b_v1`):**
   - Historical policies `original_strict` and `phase8a_v1` remain preserved and reported as `FAILED`.
   - `phase8b_v1` tolerances (`logit <= 5e-4`, `feat_map <= 2e-2`, `cos >= 0.99999`, `rel_l2 <= 1e-4`, `prob <= 1e-4`, `0` verdict disagreements, FP32 ROC-AUC delta `< 0.01` pp) were chosen using FF++ validation diagnostic evidence.
   - INT8 vs FP32 ROC-AUC delta must remain strictly `< 1.0` pp independently for single-pass and Flip-TTA.
6. **Hardware Benchmark Separation:** Kaggle CPU, development laptop (`i5-13450HX`), and target laptop (`i5-1135G7`) measurements are reported separately; development laptop speed never certifies target laptop latency.
