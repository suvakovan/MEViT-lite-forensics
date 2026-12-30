# Installation Guide — ConvFormer-Nano v1.0.0

No Python, pip, Git, Streamlit, or CUDA installation is required.

## Interactive Installation

1. Verify the SHA-256 of `ConvFormer-Nano-Setup-v1.0.0-x64.exe` against `SHA256SUMS.txt`.
2. Double-click `ConvFormer-Nano-Setup-v1.0.0-x64.exe` (works completely offline).
   *(Because the installer is currently unsigned, Windows SmartScreen may show a warning.)*
3. Read the **Academic and Privacy Notice** and click **I Understand**.
4. Choose optional shortcuts (**Desktop shortcut**, **Start menu shortcut**).
5. Confirm the per-user installation path (default: `%LOCALAPPDATA%\Programs\ConvFormer-Nano`) — no administrator rights required.
6. Click **Install**. Optionally check **Launch ConvFormer-Nano** on the Finish page.

## Silent Install & Uninstall

- Silent install (no auto-launch): `ConvFormer-Nano-Setup-v1.0.0-x64.exe /S`
- Silent uninstall (always preserves user data): `"%LOCALAPPDATA%\Programs\ConvFormer-Nano\Uninstall.exe" /S`

## User Data & Removal

Scan history, settings, logs, heatmaps, ELA images, and exported PDF reports are stored separately in `%LOCALAPPDATA%\ConvFormer-Nano\`. By default, uninstalling removes only application files and keeps all user data. Removing user data requires checking the opt-in box and confirming interactively.

## WebView2 Fallback

Microsoft Edge WebView2 Runtime enables the embedded desktop window. If missing, ConvFormer-Nano automatically opens its localhost interface (`127.0.0.1`) in your default browser without downloading anything.
