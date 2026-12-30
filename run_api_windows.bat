@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1

set "PY=%LOCALAPPDATA%\ConvFormer-API\Scripts\python.exe"
if not exist "%PY%" (
    echo ERROR: Isolated API environment not found at "%PY%".
    exit /b 1
)
set "PYW=%LOCALAPPDATA%\ConvFormer-API\Scripts\pythonw.exe"
if exist "%PYW%" (
    start "" "%PYW%" "%~dp0ConvFormer-API-Launcher.pyw"
    exit /b 0
)
"%PY%" "%~dp0ConvFormer-API-Launcher.pyw"
exit /b %ERRORLEVEL%
