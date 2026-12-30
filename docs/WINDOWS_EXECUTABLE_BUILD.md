# ConvFormer-Nano v1.0 — Standalone Windows Executable Build (Phase 11B)

Builds a **one-directory** Windows x64 executable (`dist/ConvFormer-Nano/ConvFormer-Nano.exe`)
using PyInstaller inside the isolated `%LOCALAPPDATA%\ConvFormer-Desktop-Build` environment.
End users do **not** need Python, pip, Streamlit, or any Python packages installed.

## Environment Separation

| Environment | Purpose |
| --- | --- |
| `.localenv` | Research/training/export (PyTorch CPU) |
| `%LOCALAPPDATA%\MEViT-Phase9-CPU` | Browser-only clean CPU runtime |
| `%LOCALAPPDATA%\ConvFormer-Desktop-Build` | Desktop shell + PyInstaller build env (`requirements_build.txt`) |
| `dist/ConvFormer-Nano/` | Frozen standalone Windows distribution (Torch-free) |

## Reproducible Build

```cmd
build_windows.bat
```

Or via PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File packaging\windows\build_windows.ps1
```

## Outputs (Git-ignored)

- `dist/ConvFormer-Nano/ConvFormer-Nano.exe` — main windowed executable (Lynx icon, version metadata)
- `dist/ConvFormer-Nano/_internal/` — Python runtime, Streamlit frontend, ONNX Runtime CPU, MediaPipe models, PyWebView/WebView2 bridge, and verified 5-file INT8 model bundle
- `dist/phase11b_build_report.json` — measured sizes, SHA-256 digests, asset checks, and isolated smoke-test timings
- `dist/ConvFormer-Nano_SHA256_MANIFEST.txt` — SHA-256 manifest for executable and model bundle

## System Prerequisite & Fallback

- **Microsoft Edge WebView2 Runtime** enables the embedded desktop window (pre-installed on most Windows 11 systems).
- If unavailable, `ConvFormer-Nano.exe` displays an actionable message and falls back to the default browser strictly at `http://127.0.0.1:<port>` without auto-downloading anything.

## Verification

```powershell
& "$env:LOCALAPPDATA\ConvFormer-Desktop-Build\Scripts\python.exe" packaging\windows\verify_build.py
& "$env:LOCALAPPDATA\ConvFormer-Desktop-Build\Scripts\python.exe" -m pytest tests\test_phase11b_packaging.py -v
```
