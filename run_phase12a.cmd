@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1

set "PY=%LOCALAPPDATA%\ConvFormer-Desktop-Build\Scripts\python.exe"
if not exist "%PY%" (
    echo ERROR: Desktop build environment not found at "%PY%".
    exit /b 1
)

echo [1/4] Verifying dependencies...
"%PY%" -m pip check
if errorlevel 1 exit /b 1

echo [2/4] Compiling benchmark script...
"%PY%" -m py_compile scripts\benchmark_cpu_baseline.py
if errorlevel 1 exit /b 1

echo [3/4] Running Phase 12A tests...
"%PY%" -m pytest tests\test_phase12a_baseline.py -v
if errorlevel 1 exit /b 1

echo [4/4] Running CPU baseline benchmark (20 timed runs per scenario, 3 warmup)...
"%PY%" scripts\benchmark_cpu_baseline.py --runs 20
if errorlevel 1 exit /b 1

echo.
echo Reports generated:
echo   eval_outputs\cpu_baseline.json
echo   eval_outputs\cpu_baseline.csv
echo   eval_outputs\cpu_baseline.md
exit /b 0
