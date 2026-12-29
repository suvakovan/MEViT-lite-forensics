# Changelog

All notable project milestones are documented here. No `v1.0` tag has been published yet.

## Unreleased — Phase 10 (Release Preparation)
- Added automated offline acceptance test suite (`tests/test_phase10_acceptance.py`).
- Added reusable scripts: `verify_offline.py`, `evaluate_local_samples.py`, `run_final_benchmark.py`, `build_offline_package.py`, `prepare_wheelhouse.py`, and `release_check.py`.
- Added Windows launcher scripts: `setup_windows.bat`, `run_tests_windows.bat`, `benchmark_windows.bat`, and upgraded `start_windows.bat`.
- Synchronized research metrics (`docs/METRICS_REFERENCE.json`, `docs/RESEARCH_RESULTS.md`) with verified Phase 8 research archive and clearly tagged user-supplied Phase 7 results.
- Added complete architecture, flow, privacy, offline operation, reproducibility, limitations, testing, troubleshooting, and release checklist documentation.
- Rewrote `README.md` into a polished research-oriented GitHub project page.
- Updated `.gitignore` to exclude `local_acceptance/`, `acceptance_outputs/`, `benchmark_outputs/`, `release_outputs/`, `dist/`, and `wheelhouse/`.

## Phase 9A (`6fd4c33`)
- Fixed broken PNG evidence icons caused by Streamlit 1.60 Starlette gzip HTTP 500 bug using embedded offline base64 PNG data URIs and download anchors.
- Replaced prominent `Fake Probability` with `Manipulation Score`, added ±0.05 UX review-band heuristic (`REVIEW RECOMMENDED` amber card), and added inline SVG horizontal score gauge.
- Refactored PDF export into explicit 2-step `Generate Report` → `Download PDF` workflow (`MEViT_Report_Scan_XXX.pdf`).
- Added artifact-fingerprint bundle caching (~460× faster reruns) and cached `FaceCropper`.
- Hardened mandatory validation receipt checks and separated research-only `src/explain/gradcam_research.py`.

## Phase 9 (`8dc958f`)
- Built offline Torch-free Windows CPU forensic Streamlit dashboard with 5-stage flow, OpenCV ELA Q90, Spatial Activation Heatmap, SQLite history, and single-page ReportLab PDF.

## Phase 8B (`8b2e7fe`)
- Added versioned numerical acceptance policies (`original_strict`, `phase8a_v1`, `phase8b_v1`) and streaming full 3,518-frame FP32 fidelity gate.

## Phase 8A (`d2810e3`)
- Separated FP32 logit and feature-map parity gates with genuine gradient-based Grad-CAM fidelity checks.
