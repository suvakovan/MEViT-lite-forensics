# SourceForge Project Listing Draft — ConvFormer-Nano v1.0.0

> **Eligibility Notice:** SourceForge project eligibility for software whose original license is
> still pending / not approved as OSI open-source **requires review** prior to creating a project
> or uploading files. **Do not create a public project or upload until approved.**

## Project Title
ConvFormer-Nano — Offline AI Face Forensics

## Short Description
Offline Windows x64 desktop application for academic deepfake and AI-generated face analysis using CPU-only ONNX Runtime (`Compact MEViT-B4 + SRM`).

## Full Description
ConvFormer-Nano v1.0.0 (*Powered by QuantaConvViT* — *Attention Alone Is Not Enough.*) is an
offline facial forensics application designed to assist users in identifying manipulated deepfakes
and AI-generated facial images using a compact convolutional and Vision Transformer architecture
optimized for CPU inference.

All processing runs locally on your PC using an INT8 quantized ONNX model — zero cloud uploads,
zero API keys, zero telemetry, and no Python installation required.

## Feature List
- Offline image analysis (JPEG, PNG, WEBP, up to 25 MiB)
- MP4 video analysis (up to 8 sampled frames + highest-score evidence frame)
- Horizontal Flip-TTA scoring
- Face detection (MediaPipe / OpenCV Haar) with 1.3x expanded context crop
- Spatial Activation Heatmap (ReLU-mean visualization, **not** class-specific Grad-CAM)
- OpenCV Error Level Analysis (JPEG Q90)
- SHA-256 fingerprinting and EXIF / XMP / unverified C2PA marker inspection
- Local SQLite scan history (`saved_outputs`)
- Explicit single-page A4 PDF forensic report export
- Per-user offline Windows installer (no admin privileges, safe manifest uninstall)

## Supported Operating Systems & Hardware
- Windows 10 / 11 (64-bit)
- x64 CPU (no GPU/CUDA required), 8 GB RAM min (16 GB recommended), ~1.05 GB free disk space
- Microsoft Edge WebView2 Runtime optional (automatic localhost browser fallback if absent)

## Installation
Download `ConvFormer-Nano-Setup-v1.0.0-x64.exe`, verify SHA-256 against `SHA256SUMS.txt`, run offline, and keep default per-user path `%LOCALAPPDATA%\Programs\ConvFormer-Nano`.

## Privacy & Limitations
100% local processing with no network uploads. Academic demonstration only (`production_approved=false`). Scores are uncalibrated model outputs that may contain false positives/negatives and never guarantee authenticity.

## Suggested Categories
Security & Utilities · Scientific/Engineering · Image Processing · Artificial Intelligence

## Suggested Keywords
deepfake detection, ai face forensics, offline inference, onnx runtime, cpu, vision transformer, efficientnet, srm, windows desktop, privacy-first

## Suggested Screenshots (Authorized Demo Media Only)
1. Splash screen (Lynx branding, monochrome GitHub-dark theme)
2. Analyze Media screen (before analysis)
3. Result card showing Manipulation Score gauge & near-threshold review band
4. Three aligned visual evidence panels (Face Crop, Spatial Activation Heatmap, ELA)
5. Exported single-page A4 PDF forensic report preview

## Support & Issue Reporting
Report reproducible bugs or documentation issues via the project's approved GitHub repository issue tracker without attaching private faces or personal data.
