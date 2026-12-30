@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1

set "MODE=--full"
if /I "%~1"=="--quick" set "MODE=--quick"
if /I "%~1"=="--full" set "MODE=--full"
if not "%~1"=="" if /I not "%~1"=="--quick" if /I not "%~1"=="--full" (
    echo Usage: run_phase12c.cmd [--quick^|--full]
    exit /b 2
)

set "PY=%LOCALAPPDATA%\ConvFormer-Desktop-Build\Scripts\python.exe"
if not exist "%PY%" (
    echo ERROR: Desktop build environment not found at "%PY%".
    exit /b 1
)

echo ============================================================
echo ConvFormer-Nano Phase 12C - Batch Video Inference Benchmark
echo Mode: %MODE%
echo ============================================================

echo [1/4] Verifying dependencies...
"%PY%" -m pip check
if errorlevel 1 exit /b 1

echo [2/4] Compiling Phase 12C modules...
"%PY%" -m py_compile src\export\onnx_inference.py scripts\benchmark_batch_inference.py
if errorlevel 1 exit /b 1

echo [3/4] Running Phase 12C automated tests...
"%PY%" -m pytest tests\test_phase12c_batch.py -v
if errorlevel 1 exit /b 1

echo [4/4] Running batch inference & numerical fidelity benchmark (%MODE%)...
"%PY%" scripts\benchmark_batch_inference.py %MODE%
if errorlevel 1 exit /b 1

echo.
echo Phase 12C reports generated in:
echo   eval_outputs\phase12c\batch_benchmark.json
echo   eval_outputs\phase12c\batch_benchmark.csv
echo   eval_outputs\phase12c\batch_fidelity.json
echo   eval_outputs\phase12c\batch_composition_analysis.json
echo   eval_outputs\phase12c\batch_memory_comparison.csv
echo   eval_outputs\phase12c\batch_strategy_comparison.md
echo   eval_outputs\phase12c\batch_selection_report.json
echo   eval_outputs\phase12c\benchmark_progress.json
exit /b 0
