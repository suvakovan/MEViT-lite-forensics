# Phase 10 Completion Report

## Status Summary

- **Phase 10 engineering deliverables:** Complete (`scripts/`, `tests/test_phase10_acceptance.py`, Windows launchers, research metrics synchronization, documentation, `README.md`, `CHANGELOG.md`, release checklist, offline deployment ZIP).
- **Release tag (`v1.0`):** **NOT created** — awaiting final target laptop (`Intel Core i5-1135G7`), physical Wi-Fi-off, and user-authorized real-world sample acceptance.
- **Production approval:** Preserved honestly as `production_approved=False` (Academic Demonstration Mode).

## Key Verified Artifacts

- `MEViT_Phase8_Deployment.zip` (`118,072,940` bytes) — SHA-256 `9077f07f1fd183cb8aa289462d10f71d03d36bbb97eb2021d21ce68aa6d6ccd2` (verified)
- `MEViT_Phase8_Research_Reports.zip` (`525,143` bytes) — SHA-256 `1c6e582c9ce871687a9b007fbe0c5f15b71fa2c905ad732a37cf022969b90c05` (verified)
- `MEViT_Offline_CPU_v1.0.zip` (`118,402,785` bytes / `112.92 MiB`, `35` files, extraction verified) — SHA-256 `a0d699289872f1cee843e6b81548f2aa2bf549d361747073583fffe6dfa47ec2` (local ignored `dist/`)
- `checkpoints/onnx/` — all 5 files present and SHA-256 verified against `validated.json` and `model_bundle_meta.json`.

## Development Host Benchmark (`i5-13450HX`, NOT target `i5-1135G7`)

- End-to-end Flip-TTA image (Haar, 3 warm-up / 20 measured): mean `391.20 ms`, median `304.69 ms`, P95 `677.24 ms`.
- Peak process RAM: `433.19 MiB` (`298.97 MiB` baseline → `299.53 MiB` model loaded → `433.19 MiB` detector loaded / steady).
- Eight-frame Flip-TTA video (5 runs): mean `3,232.25 ms`, P95 `3,990.10 ms`.
- Does **not** certify `Intel Core i5-1135G7`.

## Pending Manual Acceptance Steps

1. Run physical Wi-Fi-off checklist from `docs/OFFLINE_OPERATION.md` on the target `Intel Core i5-1135G7` laptop.
2. Run `benchmark_windows.bat` on the target `Intel Core i5-1135G7` laptop (`< 1,000 ms` E2E target).
3. Place known-provenance authorized samples in `local_acceptance/` and run `scripts/evaluate_local_samples.py`.
4. Optionally test `scripts/prepare_wheelhouse.py` clean offline installation on a disconnected Windows machine.
5. Authorize and create the `v1.0` release tag only after steps 1–2 pass.
