@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "VENV_PY=.venv\Scripts\python.exe"

rem Preserve an existing environment; never delete or silently replace it.
if exist "%VENV_PY%" goto check_venv
if exist .venv (
    echo ERROR: .venv exists but its Python executable is missing. Repair or rename it before retrying.
    exit /b 1
)
py -3.12 -c "import sys,struct; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8" >nul 2>&1
if not errorlevel 1 goto create_with_py
python -c "import sys,struct; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Install 64-bit Python 3.12 with the Python launcher or add it to PATH, then reopen the terminal.
    exit /b 1
)
python -m venv .venv
if errorlevel 1 goto venv_error
goto check_venv
:create_with_py
py -3.12 -m venv .venv
if errorlevel 1 goto venv_error

:check_venv
"%VENV_PY%" -c "import sys,struct; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8; assert sys.prefix != sys.base_prefix" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Existing .venv is invalid or is not 64-bit Python 3.12. Repair or rename it before retrying.
    exit /b 1
)
"%VENV_PY%" -m pip --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: pip is unavailable in .venv. Repair it with .venv\Scripts\python.exe -m ensurepip --upgrade.
    exit /b 1
)
if not exist requirements_local.txt (
    echo ERROR: requirements_local.txt is missing. Restore it from the repository.
    exit /b 1
)
rem Bind readiness to both requirements and setup logic. A failed install never marks ready.
"%VENV_PY%" -c "from pathlib import Path; from hashlib import sha256; expected=sha256(Path('requirements_local.txt').read_bytes()+Path('start_windows.bat').read_bytes()).hexdigest(); p=Path('.venv/locked-ready'); assert p.is_file() and p.read_text().strip()==expected" >nul 2>&1
if errorlevel 1 goto install
"%VENV_PY%" -c "import torch; assert torch.__version__.split('+')[0]=='2.7.1' and torch.version.cuda is None" >nul 2>&1
if errorlevel 1 goto install
"%VENV_PY%" -m pip check >nul 2>&1
if errorlevel 1 goto install
goto runtime

:install
echo Preparing local CPU dependencies. Initial setup or changed requirements need internet.
if exist .venv\locked-ready del /q .venv\locked-ready
rem --force-reinstall is used only if the existing torch is absent or has the wrong build.
"%VENV_PY%" -c "import torch; assert torch.__version__.split('+')[0]=='2.7.1' and torch.version.cuda is None" >nul 2>&1
if not errorlevel 1 goto local_requirements
"%VENV_PY%" -m pip install --force-reinstall torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    echo ERROR: CPU PyTorch installation failed. Check connectivity to download.pytorch.org and available disk space.
    exit /b 1
)
:local_requirements
"%VENV_PY%" -m pip install -r requirements_local.txt
if errorlevel 1 (
    echo ERROR: Local dependency installation failed. Review pip output above; retry after resolving the failure.
    exit /b 1
)
"%VENV_PY%" -c "import torch; from importlib.metadata import distributions; names={d.metadata['Name'].lower().replace('_','-') for d in distributions()}; assert torch.__version__.split('+')[0]=='2.7.1' and torch.version.cuda is None; assert not names.intersection({'opencv-python','opencv-python-headless','opencv-contrib-python-headless','tensorflow','tensorflow-intel','tensorflow-cpu','onnxruntime-gpu'}); assert not any(n.startswith('nvidia-') for n in names)" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Environment has an incompatible GPU, TensorFlow or OpenCV distribution. Use a separate clean Python 3.12 environment.
    exit /b 1
)
"%VENV_PY%" -m pip check
if errorlevel 1 (
    echo ERROR: Dependency compatibility check failed. Review pip output above.
    exit /b 1
)
"%VENV_PY%" -c "from pathlib import Path; from hashlib import sha256; Path('.venv/locked-ready').write_text(sha256(Path('requirements_local.txt').read_bytes()+Path('start_windows.bat').read_bytes()).hexdigest())"
if errorlevel 1 (
    echo ERROR: Cannot write the setup marker. Check permissions for .venv.
    exit /b 1
)

:runtime
for %%D in (data models checkpoints outputs\gradcam outputs\ela outputs\pdf) do (
    if not exist "%%D" mkdir "%%D"
    if not exist "%%D" (
        echo ERROR: Cannot create runtime directory %%D. Check local write permissions.
        exit /b 1
    )
)
"%VENV_PY%" -m src.db.db_helper
if errorlevel 1 (
    echo ERROR: SQLite initialization failed. Check data directory permissions and any existing database schema.
    exit /b 1
)
echo Open http://127.0.0.1:8501
"%VENV_PY%" -m streamlit run app\streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
if errorlevel 1 (
    echo ERROR: Streamlit failed. Review the error above and check whether port 8501 is available.
    exit /b 1
)
exit /b 0

:venv_error
echo ERROR: Could not create .venv. Check Python 3.12 installation and local write permissions.
exit /b 1
