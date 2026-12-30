# Release Notes — ConvFormer-Nano v1.0.0 (Release Candidate)

- **Version:** `1.0.0`
- **Status:** `release_candidate` (controlled distribution preparation; **not** publicly released)
- **Platform:** Windows 10 / 11 x64 (CPU-only, offline-first)
- **Architecture:** Compact MEViT-B4 + 3 frozen SRM filters (`QuantaConvViT`, `40,763,624` parameters)
- **Installer:** `ConvFormer-Nano-Setup-v1.0.0-x64.exe` (`362,379,087` bytes / `345.59 MiB`, NSIS 3.13 `/SOLID lzma` 64 MB)
- **Installer SHA-256:** `5ad166faf622ea2cb8c6830132d7325f7ddf4ceee1ed4d2a322a6f2c5a1c21c9`

## Highlights

- Standalone per-user Windows installer requiring no Python, pip, Git, Streamlit, or CUDA.
- Dedicated PyWebView / Microsoft Edge WebView2 desktop shell with monochrome GitHub-dark UI, Lynx branding, splash screen, and localhost-only default-browser fallback.
- Dynamic Linear INT8 ONNX model (`101.52 MiB`, `34.68%` smaller than FP32) running strictly on `CPUExecutionProvider`.
- Safe manifest-based uninstaller that preserves local scan history and reports by default.
- Honest **Manipulation Score** display with `±0.05` UX review-band heuristic and **Spatial Activation Heatmap** disclosure.

## Important Disclosures

- Installer is **unsigned** (Windows SmartScreen may display an unrecognized-app warning).
- `production_approved=false` and `public_distribution_approved=false`.
- Clean-machine Phase 11D verification, target `Intel Core i5-1135G7` benchmark, and third-party license/redistribution sign-off remain pending.
