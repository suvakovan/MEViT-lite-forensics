@echo off
cd /d "%~dp0"
if not exist models mkdir models
if not exist .venv\Scripts\python.exe (
    py -3.12 -m venv .venv || exit /b 1
)
if not exist .venv\locked-ready (
    .venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu || exit /b 1
    .venv\Scripts\python.exe -m pip install -r requirements_local.txt || exit /b 1
    echo Installed > .venv\locked-ready
)
.venv\Scripts\python.exe -m src.db.db_helper || exit /b 1
echo Open http://127.0.0.1:8501
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
