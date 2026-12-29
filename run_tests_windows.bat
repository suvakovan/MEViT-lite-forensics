@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1

set "APP_PY="
if exist "%LOCALAPPDATA%\MEViT-Phase9-CPU\Scripts\python.exe" set "APP_PY=%LOCALAPPDATA%\MEViT-Phase9-CPU\Scripts\python.exe"
if not defined APP_PY if exist ".venv\Scripts\python.exe" set "APP_PY=.venv\Scripts\python.exe"
if not defined APP_PY (
    echo ERROR: No deployment Python environment found. Run setup_windows.bat first.
    exit /b 1
)

echo Running Phase 9/9A/10/10B deployment tests with: %APP_PY%
"%APP_PY%" -m pytest tests/test_phase10_acceptance.py tests/test_phase10b_release_integrity.py tests/test_phase9a_fixes.py tests/test_phase9_app_modules.py tests/test_local.py -v
exit /b %ERRORLEVEL%
