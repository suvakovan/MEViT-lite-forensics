# v1.0 Release Preparation Checklist

> **Status:** Prepared for review — **do NOT create or push the `v1.0` tag until target laptop and physical Wi-Fi-off checks are signed off.**

- [x] Phase 7 calibration frozen & SHA-256 verified (`0.88`/`0.48` single-pass, `0.74`/`0.58` Flip-TTA)
- [x] Phase 8B `phase8b_v1` parity & full 3,518-frame FP32 fidelity passed (`0` verdict disagreements)
- [x] INT8 `dynamic_linear` model validated (`< 0.01` pp AUC delta vs FP32)
- [x] Torch-free local runtime verified in `%LOCALAPPDATA%\MEViT-Phase9-CPU`
- [x] Live browser UI & embedded base64 evidence rendering verified (`0` HTTP 500s, `0` console errors)
- [x] Offline simulated network-block verification script executed
- [x] Development laptop (`i5-13450HX`) CPU benchmark executed
- [x] Local offline deployment package (`dist/MEViT_Offline_CPU_v1.0.zip`) built & extraction-verified
- [x] Complete documentation, privacy notice, and OneDrive warning written
- [x] Git tree clean of models, checkpoints, datasets, DBs, ZIPs, and secrets
- [ ] **PENDING:** Physical Wi-Fi-off verification on target `Intel Core i5-1135G7` laptop
- [ ] **PENDING:** Target `Intel Core i5-1135G7` CPU benchmark (`< 1,000 ms` E2E target)
- [ ] **PENDING:** Real-world evaluation with user-authorized known-provenance `local_acceptance/` samples
- [ ] **PENDING:** Optional clean-machine test of `wheelhouse\` fully offline installation
- [ ] **PENDING:** Final `v1.0` tag and GitHub Release authorization
