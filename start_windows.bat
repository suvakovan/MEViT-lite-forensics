@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1

if /I "%~1"=="--install" (
    call "%~dp0setup_windows.bat"
    if errorlevel 1 exit /b 1
)

set "APP_PY="
if exist "%LOCALAPPDATA%\MEViT-Phase9-CPU\Scripts\python.exe" set "APP_PY=%LOCALAPPDATA%\MEViT-Phase9-CPU\Scripts\python.exe"
if not defined APP_PY if exist ".venv\Scripts\python.exe" set "APP_PY=.venv\Scripts\python.exe"
if not defined APP_PY (
    echo ERROR: No deployment Python environment found.
    echo Run setup_windows.bat once to create .venv with Torch-free local CPU dependencies.
    exit /b 1
)

"%APP_PY%" -c "import sys,struct; assert sys.version_info[:2]==(3,12) and struct.calcsize('P')==8" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Selected interpreter is not 64-bit Python 3.12: "%APP_PY%"
    exit /b 1
)

"%APP_PY%" -c "import numpy, cv2, onnxruntime, streamlit, reportlab, PIL" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Required offline dependencies are missing in "%APP_PY%". Run setup_windows.bat.
    exit /b 1
)

for %%D in (data checkpoints\onnx outputs\gradcam outputs\ela outputs\pdf) do (
    if not exist "%%D" mkdir "%%D"
)

if not exist "checkpoints\onnx\mevit_int8.onnx" (
    echo WARNING: Deployment model not found at checkpoints\onnx\mevit_int8.onnx.
    echo The dashboard will launch with clear setup instructions and block inference.
)

"%APP_PY%" -m src.db.db_helper
if errorlevel 1 (
    echo ERROR: SQLite database initialization failed.
    exit /b 1
)

netstat -ano | findstr ":8501 " | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo ERROR: Port 8501 is already in use. Stop the existing server before launching a new instance.
    exit /b 1
)

echo Starting MEViT AI Face Forensics (100%% offline CPU mode)...
echo Interpreter: %APP_PY%
echo Open http://127.0.0.1:8501
"%APP_PY%" -m streamlit run "app\streamlit_app.py" --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
exit /b %ERRORLEVEL%
