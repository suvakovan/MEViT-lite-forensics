@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1

set "VENV_PY=.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto check_existing
if exist .venv (
    echo ERROR: .venv exists but its Python executable is missing. Repair or rename it before retrying.
    exit /b 1
)

py -3.12 -c "import sys,struct; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8" >nul 2>&1
if not errorlevel 1 (
    py -3.12 -m venv .venv
) else (
    python -c "import sys,struct; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8" >nul 2>&1
    if errorlevel 1 (
        echo ERROR: 64-bit Python 3.12 was not found. Install Python 3.12 x64 and retry.
        exit /b 1
    )
    python -m venv .venv
)
if errorlevel 1 (
    echo ERROR: Could not create .venv. Check permissions and disk space.
    exit /b 1
)

:check_existing
"%VENV_PY%" -c "import sys,struct; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Existing .venv is not 64-bit Python 3.12. Preserving it without modification.
    exit /b 1
)

if exist "wheelhouse" (
    echo Installing offline dependencies from local wheelhouse\...
    "%VENV_PY%" -m pip install --no-index --find-links wheelhouse -r requirements_local.txt
) else (
    echo Installing Torch-free local CPU dependencies from requirements_local.txt...
    "%VENV_PY%" -m pip install -r requirements_local.txt
)
if errorlevel 1 (
    echo ERROR: Dependency installation failed.
    exit /b 1
)

"%VENV_PY%" -c "from importlib.metadata import distributions; names={d.metadata['Name'].lower().replace('_','-') for d in distributions()}; bad=names.intersection({'opencv-python','opencv-python-headless','opencv-contrib-python-headless','tensorflow','tensorflow-intel','tensorflow-cpu','onnxruntime-gpu','albumentations'}); assert not bad, f'Incompatible packages: {bad}'; assert not any(n.startswith('nvidia-') for n in names), 'NVIDIA GPU package present'"
if errorlevel 1 (
    echo ERROR: Incompatible package detected. Use a clean Python 3.12 environment.
    exit /b 1
)

"%VENV_PY%" -m pip check
if errorlevel 1 (
    echo ERROR: pip check failed.
    exit /b 1
)

for %%D in (data checkpoints\onnx outputs\gradcam outputs\ela outputs\pdf) do (
    if not exist "%%D" mkdir "%%D"
)
"%VENV_PY%" -m src.db.db_helper
echo Setup complete. Launch offline anytime with start_windows.bat
exit /b 0
