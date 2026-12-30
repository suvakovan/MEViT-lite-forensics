# Release Checklist — ConvFormer-Nano v1.0.0 (`release_candidate`)

## Completed (Phases 11A–11E Preparation)
- [x] Standalone PyInstaller one-dir build (`dist/ConvFormer-Nano/`, `3,768` files, `1,006.19 MiB`)
- [x] NSIS 3.13 offline per-user installer (`362,379,087` bytes / `345.59 MiB`, `/SOLID lzma` 64 MB)
- [x] Complete 3,768-file SHA-256 inventory generated (`full_payload_inventory.json`)
- [x] Critical 6-entry manifest preserved unchanged (`ConvFormer-Nano_SHA256_MANIFEST.txt`)
- [x] Public documentation, Model Card, Privacy Notice, SourceForge draft, and metadata prepared
- [x] Automated offline distribution verification and unit tests executed

## Outstanding Phase 11D Verification (ALL Remain `PENDING` Until Evidenced)
- [ ] Clean Windows installation without Python
- [ ] Physical Wi-Fi-off verification
- [ ] Real image inference
- [ ] AI-generated image inference
- [ ] Video inference
- [ ] Heatmap and ELA rendering
- [ ] PDF export
- [ ] SQLite history persistence
- [ ] Clean application shutdown
- [ ] Repair installation
- [ ] Upgrade testing
- [ ] Safe uninstallation
- [ ] Target `Intel Core i5-1135G7` benchmark
- [ ] Full payload integrity comparison (automated script runs read-only check separately)

## Release Blockers (MUST Be Cleared Before Public Distribution)
- [ ] Third-party license review completed (PyAV/FFmpeg GPL `libx264`/`libx265` + `opencore-amr`, `clr-loader`)
- [ ] Dataset (`FF++`) & model weight redistribution permission verified
- [ ] Original ConvFormer-Nano software license selected by project owner
- [ ] SourceForge platform eligibility reviewed
- [ ] Code signing decision resolved (currently unsigned)
- [ ] Explicit owner sign-off changing `public_distribution_approved` / `production_approved`
