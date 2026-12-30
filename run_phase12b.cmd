@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1

set "MODE=--full"
if /I "%~1"=="--quick" set "MODE=--quick"
if /I "%~1"=="--full" set "MODE=--full"
if not "%~1"=="" if /I not "%~1"=="--quick" if /I not "%~1"=="--full" (
    echo Usage: run_phase12b.cmd [--quick^|--full]
    exit /b 2
)

set "PY=%LOCALAPPDATA%\ConvFormer-Desktop-Build\Scripts\python.exe"
if not exist "%PY%" (
    echo ERROR: Desktop build environment not found at "%PY%".
    exit /b 1
)

echo ============================================================
echo ConvFormer-Nano Phase 12B - ONNX Runtime CPU Optimization
echo Mode: %MODE%
echo ============================================================

echo [1/5] Hardware overview...
"%PY%" -c "import platform, os, psutil; vm=psutil.virtual_memory(); print(f'OS={platform.platform()} CPUs={psutil.cpu_count(logical=False)}c/{os.cpu_count()}t RAM={vm.total/(1024**3):.2f}GiB (avail {vm.available/(1024**3):.2f}GiB)')"
if errorlevel 1 exit /b 1

echo [2/5] Verifying dependencies...
"%PY%" -m pip check
if errorlevel 1 exit /b 1

echo [3/5] Compiling Phase 12B modules...
"%PY%" -m py_compile src\export\onnx_inference.py scripts\benchmark_ort_optimization.py
if errorlevel 1 exit /b 1

echo [4/5] Running Phase 12B unit and smoke tests...
"%PY%" -m pytest tests\test_phase12b_runtime.py -v
if errorlevel 1 exit /b 1

echo [5/5] Executing ONNX Runtime optimization benchmark (%MODE%)...
"%PY%" scripts\benchmark_ort_optimization.py %MODE%
if errorlevel 1 exit /b 1

echo.
echo Phase 12B reports generated in:
echo   eval_outputs\phase12b\runtime_thread_sweep.json
echo   eval_outputs\phase12b\runtime_thread_sweep.csv
echo   eval_outputs\phase12b\runtime_configuration_comparison.json
echo   eval_outputs\phase12b\runtime_configuration_comparison.csv
echo   eval_outputs\phase12b\numerical_fidelity.json
echo   eval_outputs\phase12b\optimization_summary.json
echo   eval_outputs\phase12b\optimization_summary.md
echo   eval_outputs\phase12b\benchmark_progress.json
exit /b 0
