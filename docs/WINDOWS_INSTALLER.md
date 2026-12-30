# ConvFormer-Nano v1.0 — Windows Installer Build (Phase 11C)

Builds `dist/installer/ConvFormer-Nano-Setup-v1.0.0-x64.exe` using **NSIS 3.13** (`MUI2`,
per-user installation, `/SOLID lzma`, zero admin privileges, zero internet downloads).

## Reproducible Build

```cmd
build_installer.bat
```

Or specify a dictionary size explicitly via PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File installer\windows\build_installer.ps1 -DictSizeMB 32
```

## Architecture

- `installer/windows/ConvFormer-Nano.nsi` — main NSIS script (`Unicode True`, `RequestExecutionLevel user`, `SetRegView 64`).
- `installer/windows/installer_config.nsh` — product metadata, paths, registry keys, and constants.
- `installer/windows/installer_pages.nsh` — 6-page MUI2 setup wizard + opt-in user-data uninstall page.
- `installer/windows/installer_checks.nsh` — running-app check (`tasklist`, never kills unrelated processes), unsafe destination guards, upgrade/repair/downgrade protection, reparse-point check, and manifest-only uninstaller (never `RMDir /r $INSTDIR`).
- `installer/windows/NOTICE.txt` — informational Academic and Privacy Notice (no fabricated EULA/license).
- `installer/windows/assets/` — `welcome.bmp` (`164×314`), `header.bmp` (`150×57`), `installer.ico`, `uninstaller.ico`.
- `installer/windows/verify_installer.py` — PE header, version metadata, SHA-256, compression ratio, and Phase 11B preservation verifier.

## Honest Disclosures

- Installer is **unsigned** (no fabricated certificate; Windows SmartScreen may display an unrecognized-app prompt).
- Clean-machine isolated installation, launch, and uninstall smoke testing belong to **Phase 11D**.
