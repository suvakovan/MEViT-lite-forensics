# ConvFormer-Nano Desktop Shell (`desktop/`)

Phase 11A PyWebView (Microsoft Edge WebView2) desktop wrapper around the existing
Torch-free offline Streamlit forensic dashboard.

## Modules

- `__init__.py` — Product identity, version, and dependency constants.
- `runtime_paths.py` — Read-only resource vs writable `%LOCALAPPDATA%\ConvFormer-Nano\` path resolver (frozen-ready).
- `server_manager.py` — Loopback-only (`127.0.0.1`) owned Streamlit lifecycle manager, port picker, health poller, PID lock.
- `splash.py` — Branded offline HTML/SVG splash screen with real startup stages (zero external assets, zero fake percentages).
- `window.py` — Edge WebView2 detection, AppUserModelID, window creation, restricted Save As dialog, safe localhost browser fallback.
- `launcher.py` — Desktop entrypoint, `--server-worker` mode (for Phase 11B PyInstaller), `--browser-fallback`, `--dry-run-check`, `--smoke-server-only`.
- `assets/logo.svg`, `assets/app.ico` — Original vector emblem and multi-resolution Windows icon.

## Launch

Double-click `run_desktop_windows.bat` or run:

```powershell
& "$env:LOCALAPPDATA\ConvFormer-Desktop-Build\Scripts\python.exe" -m desktop.launcher
```
