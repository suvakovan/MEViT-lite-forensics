# Research Results Reference

This document consolidates **training**, **validation**, **independent held-out test**, **compression robustness**, and **ONNX quantization** results for **Compact MEViT-B4** (`40,763,624` parameters).

> **Provenance Transparency:**
> - **Phase 8B ONNX validation, parity, fidelity, quantization, and Phase 7 calibration values** were directly verified from `MEViT_Phase8_Research_Reports.zip` (SHA-256 `1c6e582c9ce871687a9b007fbe0c5f15b71fa2c905ad732a37cf022969b90c05`) and `checkpoints/onnx/`.
> - **Dataset counts, training accuracy, Phase 7 held-out test metrics, manipulation-wise AUCs, JPEG stress metrics, FLUX.1 Pro recall, and Kaggle CPU latency** are recorded as **user-supplied Kaggle results** (those raw Phase 7 evaluation files are not contained inside the Phase 8 ZIP archive).
> - Never conflate training accuracy, validation ROC-AUC, held-out test ROC-AUC, fake-only recall, Kaggle latency, development laptop latency, and final target laptop latency.

---

## 1. Dataset Composition (User-Supplied Kaggle Results)

- **Total images:** 33,730 (`REAL`: 6,462 | `FAKE`: 27,268)
- **FaceForensics++ crops:** 32,292 (c23/c40)
- **AI-generated crops:** 1,438 (`FLUX1_dev`: 698 | `SDXL`: 481 | `FLUX1_pro`: 259 reserved strictly for independent testing)
- **Splits:** Train `26,118` (`1,002` AI) | Validation `3,695` (`3,518` FF++ + `177` AI) | Test `3,917` (`3,658` FF++ + `259` AI)

## 2. Training Summary (User-Supplied Kaggle Results)

- Backbone: `efficientnet_b4` (40,763,624 parameters)
- Loss: `L_total = L_BCE + 0.5 * L_PDL + 0.5 * L_DAL`
- Epochs completed: 15 (best epoch: 15)
- Training accuracy: **90.6830%** (approx. 1.95 hours/epoch on Kaggle)

## 3. Threshold Calibration (Verified from `calibrated_threshold.json`)

Calibrated strictly on **FF++ validation** only:

| Mode | Image Threshold | Video Threshold | Low-FPR (<= 0.15) Threshold |
| --- | ---: | ---: | --- |
| Single-pass | `0.88` | `0.48` | Video: `0.80` |
| Flip-TTA (default) | `0.74` | `0.58` | Video: `0.79` · Image: *unavailable in `[0.05, 0.95]`* (min FPR achieved `0.1648`) |

> Note: The **±0.05 near-threshold review band** in the local dashboard is a presentation-only UX heuristic, separate from statistical calibration.

## 4. Independent Held-Out FF++ Test Results (User-Supplied Kaggle Phase 7)

### Flip-TTA Image-Level & Video-Level

| Level | Overall ROC-AUC | c23 ROC-AUC | c40 ROC-AUC | Overall Bal. Acc. | c23 Bal. Acc. | c40 Bal. Acc. | FPR (Before Cal.) | FPR (After Cal.) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Image | 78.92% | 84.51% | 72.89% | 70.35% | 74.28% | 66.42% | 43.72% | 34.02% |
| Video | 82.84% | 87.09% | 78.63% | 74.05% | 75.82% | 72.28% | 46.74% | 35.87% |

### Manipulation-Wise ROC-AUC (Flip-TTA)

| Manipulation | Image ROC-AUC | Video ROC-AUC |
| --- | ---: | ---: |
| Deepfakes | 84.41% | 88.42% |
| Face2Face | 78.94% | 82.76% |
| FaceSwap | 80.91% | 84.97% |
| NeuralTextures | 71.45% | 75.20% |

### JPEG Stress Test (Flip-TTA Overall Image)

| Quality | ROC-AUC | Balanced Accuracy |
| --- | ---: | ---: |
| Stored baseline (existing JPEG crops) | 78.922% | 70.347% |
| QF100 (additional recompression) | 78.716% | 70.654% |
| QF80 | 76.661% | 69.000% |
| QF60 | 73.274% | 65.738% |
| QF40 | 69.162% | 60.480% |

### Independent FLUX.1 Pro Test (Fake-Only Recall)

- **Samples:** 259 (all FAKE — **not** mixed-class accuracy)
- **Recall @ 0.50:** 100%
- **Recall @ 0.74:** 99.61% (258 detected, 1 missed)

## 5. Phase 8B ONNX Export & Quantization (Verified from Research ZIP)

- **FP32 model:** `155.43 MiB` · **INT8 (`dynamic_linear`) model:** `101.52 MiB` (**34.68% reduction**) · **Complete bundle:** `120.19 MiB`
- **Rejected candidates:** `dynamic_conv` (`39.82 MiB`, Flip-TTA AUC `49.05%`) and `static_qdq` (`40.02 MiB`, Flip-TTA AUC `47.74%`)
- **Historical parity policy outcomes:**
  - `original_strict` (`1e-4` logit, `1e-4` feat_map): **FAILED** (`7,036 / 7,036` full-fidelity comparisons failed)
  - `phase8a_v1` (`1e-4` logit, `0.01` feat_map): **FAILED** (`46 / 7,036` full-fidelity comparisons failed)
  - `phase8b_v1` (`5e-4` logit, `2e-2` feat_map, `>=0.99999` cos, `<=1e-4` rel L2, `<=1e-4` prob, `0` disagreements, `<0.01` pp AUC delta): **PASSED** (`0 / 7,036` failed, `0` verdict disagreements)
- **Full 3,518-frame FP32 fidelity max errors:** logit `0.0003915`, prob `0.0000449`, feat_map `0.011627`, min cosine `0.9999999977`, max relative L2 `0.0000673`.
- **INT8 vs FP32 validation AUC (3,518 FF++ val frames):**
  - Single-pass: FP32 `79.779875%` vs INT8 `79.777679%` (delta `0.002196` pp, agreement `99.8294%`)
  - Flip-TTA: FP32 `80.739464%` vs INT8 `80.740474%` (delta `0.001010` pp, agreement `100.0000%`)
- **Grad-CAM parity (200 evaluations across 199 cases):** min cosine `0.9999997865`, mean `0.9999999981`, `0` flat heatmaps.
- **Kaggle CPU latency (user-supplied):** Single-pass mean `54.62 ms` (P95 `56.76 ms`); Flip-TTA mean `89.72 ms` (P95 `95.12 ms`).
