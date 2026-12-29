# Testing Guide

## 1. Clean CPU Deployment Environment (No PyTorch)

```bat
"%LOCALAPPDATA%\MEViT-Phase9-CPU\Scripts\python.exe" -m pytest tests/test_phase10_acceptance.py tests/test_phase9a_fixes.py tests/test_phase9_app_modules.py tests/test_local.py -v
```
*(Or double-click `run_tests_windows.bat`. Note: `tests/test_local.py::test_cam` honestly skips because genuine gradient Grad-CAM requires PyTorch.)*

## 2. Research / Export Environment (`.localenv`)

```bat
.localenv\Scripts\python.exe -m pytest tests/test_phase8_onnx.py tests/test_gate.py -v
.localenv\Scripts\python.exe -m pytest tests/ --ignore=tests/test_local.py -q
```

## 3. Genuine Grad-CAM Research Test (`.venv` with `av` + `torch`)

```bat
.venv\Scripts\python.exe -m pytest tests/test_local.py -k test_cam -v
```

## 4. Acceptance & Packaging Scripts

```bat
"%LOCALAPPDATA%\MEViT-Phase9-CPU\Scripts\python.exe" scripts/verify_offline.py
"%LOCALAPPDATA%\MEViT-Phase9-CPU\Scripts\python.exe" scripts/run_final_benchmark.py --warmup_runs 3 --measured_runs 20 --detector haar
"%LOCALAPPDATA%\MEViT-Phase9-CPU\Scripts\python.exe" scripts/evaluate_local_samples.py
"%LOCALAPPDATA%\MEViT-Phase9-CPU\Scripts\python.exe" scripts/build_offline_package.py
"%LOCALAPPDATA%\MEViT-Phase9-CPU\Scripts\python.exe" scripts/release_check.py
```
