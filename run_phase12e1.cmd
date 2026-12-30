@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1

set "MODE=--full"
set "MEDIA_ARGS="

:parse
if "%~1"=="" goto done
if /I "%~1"=="--quick" (
    set "MODE=--quick"
    shift
    goto parse
)
if /I "%~1"=="--full" (
    set "MODE=--full"
    shift
    goto parse
)
if /I "%~1"=="--media-dir" (
    if "%~2"=="" (
        echo ERROR: --media-dir requires a directory path.
        exit /b 2
    )
    set "MEDIA_ARGS=--media-dir "%~2""
    shift
    shift
    goto parse
)
echo Usage: run_phase12e1.cmd [--quick^|--full] [--media-dir acceptance_inputs]
exit /b 2

:done
set "PY=%LOCALAPPDATA%\ConvFormer-Desktop-Build\Scripts\python.exe"
if not exist "%PY%" (
    echo ERROR: Desktop build environment not found at "%PY%".
    exit /b 1
)

echo ============================================================
echo ConvFormer-Nano Phase 12E.1 - Desktop Acceptance Suite
echo Mode: %MODE% %MEDIA_ARGS%
echo ============================================================

echo [1/4] Verifying dependencies...
"%PY%" -m pip check
if errorlevel 1 exit /b 1

echo [2/4] Compiling acceptance script...
"%PY%" -m py_compile scripts\desktop_acceptance.py
if errorlevel 1 exit /b 1

echo [3/4] Running Phase 12E.1 automated tests...
"%PY%" -m pytest tests\test_phase12e1_acceptance.py -v
if errorlevel 1 exit /b 1

echo [4/4] Running desktop acceptance suite (%MODE%)...
"%PY%" scripts\desktop_acceptance.py %MODE% %MEDIA_ARGS%
if errorlevel 1 exit /b 1

echo.
echo Reports generated in eval_outputs\phase12e1\
exit /b 0
