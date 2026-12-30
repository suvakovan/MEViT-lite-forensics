# ConvFormer-Nano v1.1.0 — Phase 12 Final Research Report

**Powered by QuantaConvViT** (*Compact MEViT-B4 + 3 frozen 5×5 SRM filters*, `40,763,624` parameters)  
**Release Status:** `release_candidate` | **`production_approved`:** `false` | **`public_distribution_approved`:** `false` | **`target_laptop_benchmark_passed`:** `false`

## 1. Abstract
Phase 12 engineered, benchmarked, and verified a hardware-aware CPU-only runtime for **ConvFormer-Nano v1.1.0** without retraining, recalibrating, or requantizing `mevit_int8.onnx` (`101.52 MiB`, Dynamic Linear INT8). Cross-frame batching was experimentally evaluated and rejected due to shared per-batch dynamic quantization drift and higher latency/memory. Sequential video inference with configurable CPU thread profiles, safe single-slot engine reuse, synchronized `FaceCropper` reuse, and non-overlapping monotonic telemetry was integrated and validated.

## 2. Objective & Architecture
- Binary classification: `0 = REAL`, `1 = FAKE`.
- Backbone: `EfficientNet-B4` + `3` frozen `5×5` SRM high-pass filters + `6`-layer Transformer (`dim=512`, `heads=8`), `224×224` RGB input (`[0, 1]` scaling, no ImageNet normalization).
- ONNX interface: `input_rgb [batch,3,224,224]` → `logit [batch,1]`, `feat_map [batch,448,7,7]`.
- Explainability: **Spatial Activation Heatmap** (ReLU-mean at `model.rgb.blocks[-1]`, NOT class-specific Grad-CAM) + OpenCV JPEG Q90 ELA.

## 3. Dataset & Evidence Provenance
- **Owner-supplied Kaggle Cells 51–60 (`REPORTED_EXTERNAL`):** `33,730` manifest rows (`SHA-256: 6cc1b6903fa5a66b173be6e0c3458a3d84ab852b8a3188eda8806d7bad44c2ad`), `3,518` FF++ validation frames (`1,759` c23 / `1,759` c40; `352` real / `1,407` fake each), `177` AI-generated images (`FLUX1_dev: 105`, `SDXL: 72`), `0` missing/corrupt/duplicate/overlap.
- **Phase 8 Archive (`LOCALLY_VERIFIED`):** `MEViT_Phase8_Research_Reports.zip` (`SHA-256: 1c6e582c9ce871687a9b007fbe0c5f15b71fa2c905ad732a37cf022969b90c05`), confirming `selected_mode = dynamic_linear` (`SHA-256: 49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240`).
- **Phase 12A–12F CPU Benchmarks (`LOCALLY_REPRODUCED`):** Intel Core `i5-13450HX` (10c/16t), Windows 11 x64, Python `3.12.10`, ORT `1.21.1`.

## 4. Experimental Configuration & Methodology
- Quantization: Dynamic Linear INT8 (`QUInt8` MatMul/Gemm), preserving all five protected artifacts unchanged.
- CPU Optimization (Phase 12B): `ORT_ENABLE_ALL`, `ORT_SEQUENTIAL`, `enable_mem_pattern=True`, `enable_cpu_mem_arena=True`, `inter_op_num_threads=1`, conservative universal resolver `min(4, max(1, (cpu_count or 4) // 2))` with `CFN_CPU_THREADS` override.
- Batching Evaluation (Phase 12C): Rejected (`microbatch2/4`, `full_batch8`). Sequential `predict_video_crops()` retained.
- Detailed sub-reports: [CPU_OPTIMIZATION_REPORT.md](CPU_OPTIMIZATION_REPORT.md), [NUMERICAL_PARITY_REPORT.md](NUMERICAL_PARITY_REPORT.md), [CLASSIFICATION_PERFORMANCE.md](CLASSIFICATION_PERFORMANCE.md), [VIDEO_PERFORMANCE.md](VIDEO_PERFORMANCE.md), [HISTORICAL_REPRODUCIBILITY.md](HISTORICAL_REPRODUCIBILITY.md), [PHASE12_LIMITATIONS.md](PHASE12_LIMITATIONS.md).

## 5. Summary of Results
- **Current engine parity (`REPORTED_EXTERNAL`):** `7,390 / 7,390` exact numerical agreement (`0.0` max logit/prob/feature error) between original (`8b2e7fe`) and optimized (`d525001`) engines running the same INT8 model on Kaggle. *This is numerical parity, NOT 100% classification accuracy.*
- **FF++ Image Flip-TTA (`thr=0.74`):** Accuracy `73.1381%`, Balanced Acc. `72.9309%`, Precision `91.4412%`, Recall `73.2765%`, F1 `81.3573%`, ROC-AUC `80.7395%`.
- **FF++ Video Flip-TTA (`thr=0.58`, 440 groups):** Accuracy `79.7727%`, Balanced Acc. `76.7045%`, Precision `92.0128%`, Recall `81.8182%`, F1 `86.6165%`, ROC-AUC `85.4371%`.
- **AI-Generated Recall (positive-only):** `177 / 177` (`100%`, `0` FN).
- **Historical drift (Cell 60):** `REVIEW_REQUIRED` (`0.2841 pp` max image metric drift; root cause `UNCONFIRMED`).

## 6. Reproducibility, Future Work & Conclusion
All source, tests, benchmark runners, and machine-readable metrics (`docs/PHASE12_METRICS.json`) are versioned in Git; protected weights and generated artifacts stay Git-ignored. Remaining pre-production steps include real-media acceptance, physical Wi-Fi-off testing, `Intel Core i5-1135G7` hardware certification, codec/dataset licensing review, and Authenticode signing.
