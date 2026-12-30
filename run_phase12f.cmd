@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1

set "PY=%LOCALAPPDATA%\ConvFormer-Desktop-Build\Scripts\python.exe"
if not exist "%PY%" (
    echo ERROR: Desktop build environment not found at "%PY%".
    exit /b 1
)

echo [1/3] Checking dependencies...
"%PY%" -m pip check
if errorlevel 1 exit /b 1

echo [2/3] Compiling Phase 12F final benchmark...
"%PY%" -m py_compile scripts\benchmark_phase12_final.py
if errorlevel 1 exit /b 1

echo [3/3] Running Phase 12F final CPU benchmark (20 runs, 3 warmups, isolated workers)...
"%PY%" scripts\benchmark_phase12_final.py --runs 20 --warmups 3
if errorlevel 1 exit /b 1

echo.
echo Phase 12F outputs written to eval_outputs\phase12_final\
exit /b 0
