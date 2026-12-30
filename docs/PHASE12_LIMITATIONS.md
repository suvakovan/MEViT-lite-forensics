# Phase 12 Known Limitations & Release Blockers

- **Target hardware untested:** All Phase 12 local benchmarks ran on `Intel Core i5-13450HX` (10c/16t), NOT `Intel Core i5-1135G7` (4c/8t). `target_laptop_benchmark_passed = false`.
- **Historical aggregate drift:** Cell 60 remains `REVIEW_REQUIRED` (root cause `UNCONFIRMED`; historical per-sample/video INT8 parity `NOT_ESTABLISHED`).
- **Validation vs held-out test:** Reported metrics are FF++ validation and positive-only AI validation (`FLUX1_dev`, `SDXL`) on pre-extracted crops, NOT raw MP4 end-to-end or independent held-out test sets.
- **No unseen-generator claim:** `177/177` AI recall does not imply `FLUX1_pro` or general unseen-generator performance.
- **Heavy compression (`c40`):** Recall drops sharply on `c40`, especially under Conservative/Low-FPR video detection (`44.32%`).
- **Explainability honesty:** Deployed UI shows a **Spatial Activation Heatmap** (ReLU-mean), NOT class-specific gradient-based Grad-CAM.
- **Scores are uncalibrated:** Manipulation Score is not a statistically calibrated probability of forgery.
- **Pending manual acceptance:** Real authorized media acceptance, physical Wi-Fi-off desktop walkthrough, and clean-machine v1.1.0 installation test remain `PENDING_MANUAL`.
- **Licensing & signing blockers (unresolved):**
  1. Bundled PyAV/FFmpeg GPL codecs (`libx264`, `libx265`) and Apache-2.0 `opencore-amr` redistribution review.
  2. Training dataset (FF++) model redistribution terms.
  3. Final ConvFormer-Nano software license selection & SourceForge eligibility review.
  4. Windows Authenticode code signing (installer and executable are unsigned).
  5. `production_approved = false`, `public_distribution_approved = false`.
