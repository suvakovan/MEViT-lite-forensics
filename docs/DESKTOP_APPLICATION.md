# ConvFormer-Nano Desktop Application (Phase 11A)

**Product:** ConvFormer-Nano v1.0.0  
**Architecture Brand:** QuantaConvViT *(Based on Compact MEViT-B4 + SRM)*  
**Tagline:** *Attention Alone Is Not Enough.* — *Convolution Sees. Attention Connects. Residuals Reveal.*

## Architecture

```mermaid
flowchart LR
    L["run_desktop_windows.bat / desktop.launcher"] --> P["runtime_paths.py (%LOCALAPPDATA%\\ConvFormer-Nano)"]
    L --> LK["InstanceLock (PID check)"]
    L --> SP["Branded Splash Screen (inline SVG)"]
    L --> SM["ServerManager (127.0.0.1 free port)"]
    SM --> ST["Streamlit Dashboard (minimal toolbar)"]
    ST --> ORT["ONNX Runtime CPU INT8 (mevit_int8.onnx)"]
    ST --> DB["SQLite (saved_outputs)"]
    ST --> PDF["ReportLab Single-Page PDF"]
    L --> W["PyWebView / Edge WebView2 (1280x800)"]
    W --> ST
    L -. "WebView2 unavailable" .-> BF["Localhost Browser Fallback"]
```

## Storage Separation

- **Read-only resources:** repository root (or `sys._MEIPASS` in future Phase 11B frozen builds).
- **Model bundle:** `MEVIT_MODEL_DIR` override or `<resource_root>/checkpoints/onnx/`.
- **Writable per-user data:** `%LOCALAPPDATA%\ConvFormer-Nano\`
  - `data/local_outputs.db` (single `saved_outputs` table, untouched dev history)
  - `outputs/gradcam/`, `outputs/ela/`, `outputs/pdf/`
  - `logs/application.log`, `logs/server.log`
  - `settings/preferences.json`

## One-Time Desktop Environment Setup

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv "$env:LOCALAPPDATA\ConvFormer-Desktop-Build"
& "$env:LOCALAPPDATA\ConvFormer-Desktop-Build\Scripts\python.exe" -m pip install -r requirements_desktop.txt
& "$env:LOCALAPPDATA\ConvFormer-Desktop-Build\Scripts\python.exe" -m pip check
```

## Launch & Diagnostic Modes

- Normal desktop launch: double-click `run_desktop_windows.bat`
- Browser fallback: `python -m desktop.launcher --browser-fallback`
- Diagnostics (no GUI loop): `python -m desktop.launcher --dry-run-check`
- Owned server smoke test: `python -m desktop.launcher --smoke-server-only`
- Existing browser launcher preserved unchanged: `start_windows.bat`

## Phase Boundaries

- **Included in 11A:** PyWebView desktop shell, Edge WebView2 integration, splash screen, server lifecycle manager, branding/SVG/ICO, isolated user data directories, Save As support, browser fallback, tests.
- **Excluded (future phases):** PyInstaller `.exe` (11B), NSIS installer `.exe` (11C; NSIS 3.13 verified at `C:\Program Files (x86)\NSIS\makensis.exe`), clean-VM install verification (11D), public distribution (11E), website integration (11F), optional updater (11G).
