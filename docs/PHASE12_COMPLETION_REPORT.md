# ConvFormer-Nano v1.1.0 — Master Phase 12 Completion Report

**Product:** ConvFormer-Nano v1.1.0 (*Powered by QuantaConvViT*)  
**Release Status:** `release_candidate` | **`production_approved`:** `false` | **`public_distribution_approved`:** `false` | **`target_laptop_benchmark_passed`:** `false`

## Phase-by-Phase Status
| Phase | Status | Notes |
| --- | :---: | --- |
| Phase 12A (CPU Baseline) | `PASS` | `b1e8a0a` — `i5-13450HX` baseline established (`eval_outputs/cpu_baseline.*`). |
| Phase 12B (ORT CPU Optimization) | `PASS` | `0bc4c96` — `t8_baseline_default` won all 3 Stage C rounds (`1.2028x` / `16.86%` reduction); conservative auto default preserved. |
| Phase 12C (Batch Video Evaluation) | `PASS` (strategies rejected) | `682ca56` — All batch/micro-batch candidates failed strict INT8 numerical fidelity (`0.1498` max logit err); sequential retained. |
| Phase 12D (Desktop Integration) | `PASS` | `3c4b316` — CPU profiles, single-slot `EngineResourceManager`, synchronized `FaceCropperManager`, monotonic telemetry. |
| Phase 12E.1 (Acceptance & Stability) | `PASS` (real media/Wi-Fi `PENDING_MANUAL`) | `d525001` — 5-profile parity exact `0.0`, resource stability PASS, offline socket guard PASS. |
| Phase 12E.2 (Kaggle Full Validation) | `REPORTED_EXTERNAL` | Cells 51–60: `7,390/7,390` exact parity (`0.0` err); historical drift `REVIEW_REQUIRED` (`UNCONFIRMED`). |
| Phase 12E.3 (Research Docs, Charts, PDF, ZIP) | `PASS` | 9 docs, 10 charts (`>=260 DPI`), `1.30 MiB` PDF, `dist/research/ConvFormer-Nano-Phase12-Research.zip`. |
| Phase 12F (Final CPU Benchmark) | `PASS` (target `i5-1135G7` `PENDING_MANUAL`) | `cpu_final.{json,csv,md}`, `cpu_latency.png`, `cpu_memory.png`. |
| Phase 12G (v1.1.0 Exe, Installer, Release) | `PASS` (unsigned, internal RC) | Version-isolated `dist/v1.1.0/` and `dist/release/v1.1.0/`; v1.0.0 artifacts verified unchanged. |

## Protected Model Contract (All 5 Unchanged)
- `mevit_int8.onnx`: `49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240` (`101.52 MiB`)
- `calibrated_threshold.json`: `f4c88b7c3b3e020031f8e50ba9b66e3c759aaf6a937e380abde9330122d60aff`
- `model_bundle_meta.json`: `4bae2fb994d5db84245b917a3b1b1c57679aa8c29626d163ca1a4b000f59895e`
- `validated.json`: `73b560a5e6c370456d0dc0d45a3d7b1780ce1f142b71a4631cd7dafb6dfbc112`
- `gradcam_tail.pt.gz`: `a3c644a5ab79889b3adc6170cb338510325273dceee8d2249d2e0520aa6d0d70`

## Artifacts Summary
- **v1.1.0 Executable:** `dist/v1.1.0/ConvFormer-Nano/ConvFormer-Nano.exe` (`39,809,505` B, SHA-256 `4fee23893e8bf386f1662c37ee9749be884361cdac681cd660a83484fb0f9f87`, payload `1,015.33 MiB`, `3,787` files, `345.77 s`).
- **v1.1.0 Installer:** `dist/v1.1.0/installer/ConvFormer-Nano-Setup-v1.1.0-x64.exe` (`365,192,652` B / `348.27 MiB`, SHA-256 `d957231dac11d3918d92f2115fa04249e9d2efc4c92e2b401c8bd3274bc89085`, `466.42 s`, unsigned, `/SOLID lzma` 64 MB).
- **Previous v1.0.0 Preserved:** exe `164ddc1347a97b8b7f400b906c17a8584c2feacdf64bd27b831ad52c0c0d67e2`, installer `5ad166faf622ea2cb8c6830132d7325f7ddf4ceee1ed4d2a322a6f2c5a1c21c9`.
- **Distribution Archive:** `dist/release/ConvFormer-Nano-v1.1.0-Windows-x64.zip` (`365,403,207` B, SHA-256 `3fedf678a99334d91037a0732865f86f025eb293288a1336df10ddaa8cd46e3a`).
- **Research Archive:** `dist/research/ConvFormer-Nano-Phase12-Research.zip` (`1,562,493` B, SHA-256 `1249b7bed1a12b4bb5db832fe40afd5ff6bed3ad45d0b286ee6ef50f5951b652`).
- **Test Suite:** `335 passed, 0 failed` across Phases 9–12G (after updating 2 v1.0.0-era mock update versions in `test_phase11g_updates.py` from `1.1.0` to `1.2.0`).

## Remaining Manual Requirements & Blockers
- Clean-machine v1.1.0 install/launch/uninstall check (`PENDING_MANUAL`).
- Target `Intel Core i5-1135G7` real-image latency benchmark (`PENDING_MANUAL`).
- Authorized real-media acceptance & physical Wi-Fi-off check (`PENDING_MANUAL`).
- Historical Cell 60 aggregate drift (`REVIEW_REQUIRED`, root cause `UNCONFIRMED`).
- Licensing/signing blockers: PyAV/FFmpeg GPL (`libx264`/`libx265`) & Apache-2.0 (`opencore-amr`), FF++ dataset redistribution terms, final software license, SourceForge eligibility, Windows Authenticode signing.
