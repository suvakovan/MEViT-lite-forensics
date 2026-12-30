# ConvFormer-Nano Phase 12E.1 — Desktop Acceptance Guide

This document describes how to run isolated offline functional acceptance, CPU profile
numerical parity checks, and resource stability verification for **ConvFormer-Nano v1.1**
(`QuantaConvViT`).

## Authorized Acceptance Media Layout (Git-Ignored)

Never commit user media or private datasets. Place **only explicitly authorized** local
test media under `acceptance_inputs/` (ignored by `.gitignore`):

```text
acceptance_inputs/
    real/
    manipulated/
    ai_generated/
    videos/
    no_face/
    invalid/
```

The acceptance script never searches personal directories and never downloads datasets.
If `acceptance_inputs/` is empty or absent, real-media acceptance is explicitly recorded
as `PENDING`.

## Commands (Windows CMD)

```cmd
run_phase12e1.cmd --quick
run_phase12e1.cmd --full
run_phase12e1.cmd --media-dir acceptance_inputs
```

## Generated Reports (Git-Ignored)

All outputs are written to `eval_outputs/phase12e1/`:

- `desktop_acceptance.json` / `desktop_acceptance.md`
- `profile_parity.json`
- `resource_stability.json`
- `offline_verification.json`
- `media_acceptance.csv`
- `manual_acceptance_checklist.md`
- `acceptance_summary.json`

## Manual Physical Wi-Fi-Off Verification

Automated socket guards verify zero unexpected non-loopback network requests during
inference and UI checks, but **physical offline testing remains `PENDING` until performed
by a human operator**:

1. Disconnect Wi-Fi / Ethernet manually.
2. Launch `%LOCALAPPDATA%\ConvFormer-Desktop-Build\Scripts\python.exe -m desktop.launcher`.
3. Analyze one authorized image and one short MP4 video.
4. Generate and download a PDF report.
5. Verify all three evidence panels render cleanly with zero broken images.
6. Switch CPU profile (`Automatic` → `Performance` → `Apply Settings`), restart the app,
   verify `%LOCALAPPDATA%\ConvFormer-Nano\settings\runtime_preferences.json` persisted,
   then click `Reset to Automatic`.

## Honest Status Flags

`acceptance_summary.json` keeps these flags strictly separate:

- `automated_tests_passed`
- `synthetic_parity_passed`
- `real_media_acceptance_passed`
- `physical_offline_test_passed`
- `resource_stability_passed`
- `full_ffpp_parity_passed`
- `target_laptop_benchmark_passed`
- `production_approved`
