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

echo Running offline CPU benchmark with: %APP_PY%
"%APP_PY%" scripts\run_final_benchmark.py --warmup_runs 3 --measured_runs 20 --detector haar
exit /b %ERRORLEVEL%
