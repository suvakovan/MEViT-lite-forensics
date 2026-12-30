# ConvFormer-Nano v1.1.0 — Release Notes (`release_candidate`)

**Powered by QuantaConvViT** | Platform: Windows 10/11 x64 | Offline CPU-Only  
**Status:** Internal release candidate (`production_approved = false`, `public_distribution_approved = false`)

## What's New in v1.1.0
- **Hardware-Aware CPU Profiles (Phases 12B & 12D):** Selectable `Automatic` (conservative default), `Power Saver` (≤2t), `Balanced` (≤4t), `Performance` (≤8t), and `Custom` profiles persisted atomically under `%LOCALAPPDATA%\ConvFormer-Nano\settings\runtime_preferences.json`.
- **Three Video Detection Modes:**
  - **Fast Detection** — Single-pass video (`thr = 0.48`)
  - **Balanced Detection (Default)** — Flip-TTA video (`thr = 0.58`)
  - **Conservative Detection (Low-FPR)** — Flip-TTA video (`thr = 0.79`; reduces false positives, increases missed manipulations — `c40` recall `44.32%`)
- **Safe Single-Slot Engine & Synchronized Detector Reuse:** Eliminates redundant reloads across reruns, page switches, scan history, and PDF generation; failed profile reloads safely retain the previous engine.
- **Offline Performance Telemetry:** Collapsible monotonic timing breakdown (`model_init_ms`, `onnx_exec_ms`, `total_analysis_ms`, `pdf_gen_ms`). Zero SQLite telemetry storage, zero network transmission.
- **Sequential Video Preserved:** Phase 12C cross-frame batching was evaluated and rejected due to Dynamic Linear INT8 quantization drift and higher latency/memory.
- **Manual-Only Update Check Retained (Phase 11G):** Disabled by default with zero background network traffic.

## Unchanged Protected Model Contract
- `mevit_int8.onnx` (`101.52 MiB`, SHA-256 `49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240`).
- All five deployment artifacts and frozen thresholds preserved identically from v1.0.0.
