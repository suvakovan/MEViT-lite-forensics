@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1

set "DESK_VENV=%LOCALAPPDATA%\ConvFormer-Desktop-Build"
set "DESK_PY=%DESK_VENV%\Scripts\python.exe"
set "DESK_PYW=%DESK_VENV%\Scripts\pythonw.exe"

if not exist "%DESK_PY%" (
    echo ERROR: Desktop environment not found at "%DESK_VENV%".
    echo Run one-time setup with Python 3.12 x64:
    echo   python -m venv "%DESK_VENV%"
    echo   "%DESK_PY%" -m pip install -r requirements_desktop.txt
    pause
    exit /b 1
)

"%DESK_PY%" -c "import sys,struct; assert sys.version_info[:2]==(3,12) and struct.calcsize('P')==8" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Selected interpreter is not 64-bit Python 3.12: "%DESK_PY%"
    pause
    exit /b 1
)

"%DESK_PY%" -c "import numpy, cv2, onnxruntime, streamlit, reportlab, PIL" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Required dependencies are missing in "%DESK_PY%".
    echo Run: "%DESK_PY%" -m pip install -r requirements_desktop.txt
    pause
    exit /b 1
)

if not exist "app\streamlit_app.py" (
    echo ERROR: Application resource app\streamlit_app.py not found.
    pause
    exit /b 1
)

if exist "%DESK_PYW%" (
    start "" "%DESK_PYW%" -m desktop.launcher %*
) else (
    "%DESK_PY%" -m desktop.launcher %*
)
exit /b %ERRORLEVEL%
