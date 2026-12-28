# Phase 1 verification report

## Environment and checkout

The initial workspace was empty. The existing repository was cloned directly into C:\Users\Solitude\Documents\MEViT-V.2, without a nested checkout.

- Origin: https://github.com/suvakovan/MEViT-lite-forensics.git
- Branch: main
- Baseline/current commit: 23170ac
- Git: 2.56.1.windows.2, installed successfully through winget.
- Python: existing 3.12.10 reused; pip 26.2. No Python reinstall.
- User PATH now includes the existing Python312 and Scripts directories before WindowsApps; Git installer added its machine PATH entry. Refreshed terminal checks passed for git, python, py -3.12 and pip. Existing Codex sandbox processes can retain their old PATH/launcher visibility; new normal terminals receive the updated PATH.

## Existing files and changes

The baseline has 39 tracked files: three notebooks, 29 Python files (including package initializers), schema.sql, Streamlit configuration, README, two requirements files, startup script and .gitignore.

New: data/.gitkeep, models/.gitkeep, checkpoints/.gitkeep, outputs/gradcam/.gitkeep, outputs/ela/.gitkeep, outputs/pdf/.gitkeep, and this report.

Modified: .gitignore, requirements_train.txt, requirements_local.txt, start_windows.bat, README.md.

All 34 original source, application, test, notebook and Streamlit configuration files remain unchanged according to git diff HEAD. Existing model architecture, loss, label conversion, Grad-CAM reconstruction, metadata handling and database logic are preserved. No functional source module was erased. The Streamlit configuration already matched the requested values.

## Checks executed

- Required directories, ten package initializers, six placeholders and all required foundation/configuration files exist.
- git check-ignore --no-index confirms all six placeholders and src/data/labels.py and src/models/compact_mevit.py remain trackable.
- git check-ignore --no-index confirms 40 representative sensitive/generated paths are excluded, including virtual environments, secrets, weights, media, databases, reports, datasets and private download scripts. No sensitive fixture files were created.
- Python 3.12 syntax compilation passed for all 29 Python source files and three notebook code cells. No notebook cells were executed.
- Streamlit TOML matches the required local address, headless mode, upload limit, disabled static serving and disabled usage statistics.
- Heuristic scans of tracked text and decoded notebook cells found no hardcoded token/private-key/literal credential candidates. No secret values were printed. This is not an exhaustive security audit.
- Standard-library label checks passed for the named Hugging Face inversion and unchanged FaceForensics++ mapping.
- Temporary SQLite checks passed: exact single application table and column order, repeated initialization preserving records, map saving, initial NULL pdf_path, and PDF export updating the same row. SQLite connections were explicitly closed for Windows temporary-folder cleanup. These used synthetic byte fixtures without inference or real user media.
- Startup failure checks executed with cmd.exe in isolated temporary folders: an incomplete .venv is preserved and reported; missing Python produces a clear error. Neither case installed packages or launched the application.
- git diff --check passed. git status --short and git diff --stat were inspected; only the five intended tracked foundation files are modified. Seven new files are untracked and ready for review, without staging or committing.

## Dependency compatibility findings

The official PyTorch previous-version instructions pair torch 2.7.1 with torchvision 0.22.1 and provide the CPU wheel index. MediaPipe 0.10.21 publishes a CPython 3.12 Windows x64 wheel. References:

- https://pytorch.org/get-started/previous-versions/
- https://pypi.org/project/mediapipe/0.10.21/#files

Training uses opencv-python-headless, while local inference/preprocessing uses opencv-contrib-python; these must remain separate environments. NumPy stays below 2. MediaPipe transitive dependencies (including JAX/JAXlib and protobuf), broad datasets/huggingface-hub ranges and the full Windows environment still require resolver/import validation. No project ML dependencies were installed during Phase 1.

The startup script installs CPU torch from the official CPU index before resolving local requirements and checks CPU build/package consistency. It fingerprints both requirements and setup logic to avoid repeated installations. Kaggle instructions preserve compatible preinstalled CUDA torch/torchvision using a filtered requirements file and installed-version constraints. No CUDA checks were run in this phase.

## Deferred validation and remaining limitations

Full startup installation/reuse, ML dependency imports, the existing pytest suite, actual Grad-CAM/model parity, Windows offline inference, model artifact validation, target-laptop latency and Kaggle T4 execution were not run. Startup's successful install/launch path was reviewed statically; its two early failure paths were executed. These deferred checks do not block completion of the Phase 1 foundation work.

No trained deployment artifacts are present: later inference needs models/mevit_int8.onnx, models/gradcam_tail.pt.gz and models/validated.json. The upstream README's random-weight size/check reports are retained as historical upstream claims and were not reproduced. No accuracy, AUC or latency results were produced. The upstream repository has no LICENSE file; clarify redistribution rights before distribution.

No datasets were downloaded, preprocessing/training/evaluation/export/deployment performed, application launched, or commits/pushes made. GPU hours consumed: **zero**.

## Final tree

Git internals and ignored Python bytecode caches are omitted below.

```text
MEViT-V.2/
|-- .streamlit/
|   `-- config.toml
|-- app/
|   |-- __init__.py
|   `-- streamlit_app.py
|-- checkpoints/
|   `-- .gitkeep
|-- data/
|   `-- .gitkeep
|-- models/
|   `-- .gitkeep
|-- notebooks/
|   |-- 01_data_prep_kaggle.ipynb
|   |-- 02_train_compact_mevit.ipynb
|   `-- 03_eval_and_export_onnx.ipynb
|-- outputs/
|   |-- ela/
|   |   `-- .gitkeep
|   |-- gradcam/
|   |   `-- .gitkeep
|   `-- pdf/
|       `-- .gitkeep
|-- src/
|   |-- data/
|   |   |-- __init__.py
|   |   |-- augmentations.py
|   |   |-- face_crop.py
|   |   |-- labels.py
|   |   `-- media.py
|   |-- db/
|   |   |-- __init__.py
|   |   |-- db_helper.py
|   |   `-- schema.sql
|   |-- explain/
|   |   |-- __init__.py
|   |   |-- gradcam_ela.py
|   |   |-- integrity.py
|   |   `-- tail.py
|   |-- export/
|   |   |-- __init__.py
|   |   `-- quantize_onnx.py
|   |-- models/
|   |   |-- __init__.py
|   |   |-- compact_mevit.py
|   |   `-- srm_layer.py
|   |-- report/
|   |   |-- __init__.py
|   |   `-- pdf_generator.py
|   |-- training/
|   |   |-- __init__.py
|   |   `-- losses.py
|   `-- __init__.py
|-- tests/
|   |-- __init__.py
|   |-- smoke_export.py
|   |-- test_gate.py
|   |-- test_labels.py
|   |-- test_local.py
|   `-- test_train.py
|-- .gitignore
|-- PHASE1_REPORT.md
|-- README.md
|-- requirements_local.txt
|-- requirements_train.txt
`-- start_windows.bat
```

## Later local startup

From PowerShell in the checkout, run `.\start_windows.bat` when application setup is authorized. First setup needs Internet. Later inference uses local artifacts and should be accepted with Wi-Fi disconnected.

**Phase 1 foundation: complete.** Stop before Phase 2.
