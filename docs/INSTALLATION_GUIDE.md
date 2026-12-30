# ConvFormer-Nano v1.0 — End-User Installation Guide

No Python, pip, Git, Streamlit, or CUDA installation is required.

## Installing

1. Run `ConvFormer-Nano-Setup-v1.0.0-x64.exe` (works 100% offline).
2. Read the **Academic and Privacy Notice** and click **I Understand**.
3. Choose optional shortcuts (**Desktop shortcut**, **Start menu shortcut**).
4. Keep the default per-user directory (`%LOCALAPPDATA%\Programs\ConvFormer-Nano`) or pick an empty writable folder. No administrator rights are required.
5. Click **Install**, then optionally check **Launch ConvFormer-Nano** on the Finish page.

## Silent Install & Uninstall

- Silent install: `ConvFormer-Nano-Setup-v1.0.0-x64.exe /S` (does **not** auto-launch).
- Silent uninstall: `"%LOCALAPPDATA%\Programs\ConvFormer-Nano\Uninstall.exe" /S` (always **preserves** user data).

## Data Location & Uninstall

Your scan history, preferences, heatmaps, ELA images, logs, and exported PDF reports are stored separately in `%LOCALAPPDATA%\ConvFormer-Nano\`. By default, uninstalling removes only application files and keeps all user data. Removing user data requires checking the opt-in box and confirming interactively.

## WebView2 Prerequisite

Microsoft Edge WebView2 Runtime enables the embedded desktop window. If missing, ConvFormer-Nano automatically opens `http://127.0.0.1` in your default browser without downloading anything.

## Limitations

ConvFormer-Nano is an academic demonstration (`production_approved=False`). Predictions are probabilistic model scores and never guarantee authenticity or prove manipulation.
