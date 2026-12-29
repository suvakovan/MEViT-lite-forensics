# Windows Installation Guide

Target: **Windows 11 x64**, **Python 3.12 x64**, **16 GB RAM**, CPU-only (no CUDA required).

## Option A — Standard One-Time Setup (Internet Once)

1. Extract `MEViT_Offline_App_v1.0.zip` (end-user app) or `MEViT_Offline_Acceptance_v1.0.zip` (engineering tests & benchmarks) into a **non-OneDrive local directory**, e.g. `C:\MEViT-Offline-App\`.
2. Ensure 64-bit Python 3.12 is installed (`py -3.12 --version`).
3. Run:
   ```bat
   setup_windows.bat
   ```
   Creates a clean Torch-free `.venv` using `requirements_local.txt`, checks for forbidden/competing packages, creates runtime folders, and initializes SQLite.
4. Place the 5 verified bundle files inside `checkpoints\onnx\`:
   - `mevit_int8.onnx`
   - `gradcam_tail.pt.gz`
   - `model_bundle_meta.json`
   - `calibrated_threshold.json`
   - `validated.json`
5. Disconnect Wi-Fi if desired and launch anytime with:
   ```bat
   start_windows.bat
   ```
   Open `http://127.0.0.1:8501`.

## Option B — Fully Network-Free Installation (Local Wheelhouse)

On an internet-connected machine with Windows Python 3.12 x64:
```bat
python scripts\prepare_wheelhouse.py
```
Copy `wheelhouse\` alongside the extracted package on the target laptop, then install offline:
```bat
pip install --no-index --find-links wheelhouse -r requirements_local.txt
```
*(Or run `setup_windows.bat`, which automatically detects `wheelhouse\`.)*

> Note: Fully network-free installation should only be considered certified after testing on a clean offline machine.
