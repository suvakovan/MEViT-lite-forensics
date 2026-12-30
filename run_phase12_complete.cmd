@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1

set "ACTION=%~1"
if "%ACTION%"=="" set "ACTION=--full"

set "PY=%LOCALAPPDATA%\ConvFormer-Desktop-Build\Scripts\python.exe"
set "NSIS=C:\Program Files (x86)\NSIS\makensis.exe"

if not exist "%PY%" (
    echo ERROR: Desktop build Python not found: "%PY%"
    exit /b 1
)
if not exist "%NSIS%" (
    echo ERROR: NSIS compiler not found: "%NSIS%"
    exit /b 1
)

if /I "%ACTION%"=="--verify" goto do_verify
if /I "%ACTION%"=="--benchmark" goto do_bench
if /I "%ACTION%"=="--build" goto do_build
if /I "%ACTION%"=="--installer" goto do_installer
if /I "%ACTION%"=="--full" goto do_full

echo Usage: run_phase12_complete.cmd [--verify^|--benchmark^|--build^|--installer^|--full]
exit /b 2

:do_verify
"%PY%" -m pip check || exit /b 1
"%PY%" -m pytest tests\test_phase12e3_reports.py tests\test_phase12f_final_benchmark.py tests\test_phase12g_packaging.py -v || exit /b 1
exit /b 0

:do_bench
"%PY%" scripts\benchmark_phase12_final.py --runs 20 --warmups 3 || exit /b 1
"%PY%" scripts\generate_phase12_reports.py || exit /b 1
exit /b 0

:do_build
powershell -NoProfile -ExecutionPolicy Bypass -File "packaging\windows\build_v110.ps1" || exit /b 1
exit /b 0

:do_installer
powershell -NoProfile -ExecutionPolicy Bypass -File "installer\windows\build_installer_v110.ps1" || exit /b 1
"%PY%" scripts\prepare_release_v110.py || exit /b 1
exit /b 0

:do_full
call :do_verify || exit /b 1
call :do_bench || exit /b 1
call :do_build || exit /b 1
call :do_installer || exit /b 1
echo Phase 12 complete workflow finished.
exit /b 0
