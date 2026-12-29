# Optimized MEViT — Offline Deepfake & AI-Generated Face Detection System

**Repository:** `MEViT-lite-forensics` · **Target:** Windows 11 CPU-only, 100% offline inference (zero PyTorch, zero CUDA, zero cloud APIs)

## Abstract

An academic B.E. capstone system adapting **Compact MEViT-B4** (`EfficientNet-B4` + 3 frozen `5×5` SRM high-pass filters + 6-layer Transformer encoder, `40,763,624` parameters) for compression-robust binary detection of manipulated and AI-generated human faces (`0 = REAL`, `1 = FAKE`). The trained model is exported to **ONNX opset 17**, quantized via **Dynamic Linear INT8** (`101.52 MiB`, `34.68%` smaller than FP32), validated under the versioned `phase8b_v1` fidelity policy across `3,518` FF++ validation frames (`0` FP32 verdict disagreements), and deployed inside an offline Streamlit forensic dashboard with embedded base64 evidence visualization, SQLite history, and on-demand single-page A4 ReportLab PDF reporting.

## Key Contributions

1. **Compression-aware paired training** using `L_total = L_BCE + 0.5 * L_PDL + 0.5 * L_DAL` (real-patch compactness + real/fake cosine separation + clean/compressed CORAL alignment).
2. **Frequency-domain SRM branch** (3 frozen `5×5` SRM noise residual filters) fused with `EfficientNet-B4` (`model.rgb.blocks[-1]`, `[B, 448, 7, 7]`).
3. **Versioned ONNX numerical acceptance (`phase8b_v1`)** preserving historical `original_strict` and `phase8a_v1` failure records separately.
4. **Honest offline explainability & verdict UX**: `Manipulation Score` (uncalibrated sigmoid), `±0.05` UX near-threshold review band (`REVIEW RECOMMENDED`), embedded base64 PNG data URIs bypassing Streamlit 1.60 Starlette `/media/*.png` HTTP 500 errors, and transparent disclosure that the Torch-free Spatial Activation Heatmap is **not** class-specific Grad-CAM.
5. **100% offline CPU deployment** with SHA-256 bundle verification, artifact-fingerprint caching, single-table SQLite (`saved_outputs`), and explicit 2-step PDF reporting (`Generate Report` → `Download PDF`).

## System Architecture & Five-Stage Workflow

```mermaid
flowchart LR
    A["Input Media<br/>JPG/PNG/WEBP/MP4 <=25 MiB"] --> B["Stage 2: Integrity<br/>SHA-256 + EXIF/XMP/C2PA"]
    B --> C["Stage 3: Face Crop<br/>1.3x Expanded 224x224"]
    C -->|"No face"| NF["NO_FACE<br/>(NULL score)"]
    C -->|"Crop(s)"| D["Stage 4: ONNX INT8 CPU<br/>CPUExecutionProvider (4 threads)"]
    D --> E["Stage 5: Results<br/>Gauge + 3 Evidence Panels<br/>SQLite + Explicit PDF"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/APPLICATION_FLOW.md](docs/APPLICATION_FLOW.md) for complete diagrams.

## Model & Dataset Summary

| Attribute | Specification |
| --- | --- |
| Backbone | `efficientnet_b4` (40,763,624 parameters) |
| Noise Branch | 3 frozen `5×5` SRM filters + 3-stage CNN |
| Transformer | `D = 512`, `6` layers, `8` attention heads (`49` patches + `CLS`) |
| ONNX Contract | Opset `17`, input `input_rgb` `[B,3,224,224]` in `[0,1]`, outputs `logit [B,1]` & `feat_map [B,448,7,7]` |
| Quantization | `dynamic_linear` INT8 (`101.52 MiB`; complete bundle `120.19 MiB`) |
| Binary Mapping | `0 = REAL` · `1 = FAKE` (`NO_FACE` is workflow abstention) |
| Dataset (User-supplied Kaggle) | `33,730` total (`6,462` REAL, `27,268` FAKE; `32,292` FF++, `1,438` AI faces) |
| Splits | Train `26,118` · Val `3,695` (`3,518` FF++ + `177` AI) · Test `3,917` (`3,658` FF++ + `259` `FLUX1_pro`) |
| Training | 15 epochs, best epoch 15, train accuracy `90.6830%` (~1.95 h/epoch on Kaggle) |

## Held-Out Test, Calibration & Quantization Results

### Calibrated Thresholds (FF++ Validation Only — Verified)

| Mode | Image Threshold | Video Threshold | Low-FPR (<= 0.15) |
| --- | ---: | ---: | --- |
| Single-pass | `0.88` | `0.48` | Video `0.80` |
| Flip-TTA (default) | `0.74` | `0.58` | Video `0.79` · Image unavailable in `[0.05, 0.95]` |

### Phase 7 Independent FF++ Test (Flip-TTA — User-Supplied Kaggle Results)

| Level | Overall AUC | c23 AUC | c40 AUC | Bal. Acc. | FPR (Before → After Cal.) |
| --- | ---: | ---: | ---: | ---: | --- |
| Image | 78.92% | 84.51% | 72.89% | 70.35% | 43.72% → 34.02% |
| Video | 82.84% | 87.09% | 78.63% | 74.05% | 46.74% → 35.87% |

- **Manipulation-wise Image / Video AUC (Flip-TTA):** Deepfakes `84.41% / 88.42%`, FaceSwap `80.91% / 84.97%`, Face2Face `78.94% / 82.76%`, NeuralTextures `71.45% / 75.20%`.
- **JPEG Stress (Flip-TTA Image AUC):** Stored baseline `78.922%` → QF100 `78.716%` → QF80 `76.661%` → QF60 `73.274%` → QF40 `69.162%`.
- **Independent `FLUX1_pro` (259 FAKE-only images, not mixed-class accuracy):** Recall `100%` @ `0.50`, `99.61%` (`258/259`) @ `0.74`.

### Phase 8B ONNX INT8 Validation (Verified from Research Archive)

| Mode | FP32 Val AUC | INT8 Val AUC | Delta (pp) | Agreement |
| --- | ---: | ---: | ---: | ---: |
| Single-pass | 79.779875% | 79.777679% | 0.002196 | 99.8294% |
| Flip-TTA | 80.739464% | 80.740474% | 0.001010 | 100.0000% |

Full historical metrics and provenance tags: [docs/RESEARCH_RESULTS.md](docs/RESEARCH_RESULTS.md) · [docs/METRICS_REFERENCE.json](docs/METRICS_REFERENCE.json) · [docs/EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md).

## Windows Installation & Offline Launch

```bat
rem 1. One-time Torch-free CPU setup (uses local wheelhouse\ if present):
setup_windows.bat

rem 2. Extract the 5 verified bundle files into checkpoints\onnx\
rem    (mevit_int8.onnx, gradcam_tail.pt.gz, model_bundle_meta.json,
rem     calibrated_threshold.json, validated.json)

rem 3. Launch 100% offline on http://127.0.0.1:8501:
start_windows.bat
```

Direct launch:
```bat
"%LOCALAPPDATA%\MEViT-Phase9-CPU\Scripts\python.exe" -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

*(For strictly private offline use, place the folder outside OneDrive synchronization. See [docs/PRIVACY.md](docs/PRIVACY.md).)*

## Testing & Verification

```bat
run_tests_windows.bat
benchmark_windows.bat
```

See [docs/TESTING.md](docs/TESTING.md) and [docs/OFFLINE_OPERATION.md](docs/OFFLINE_OPERATION.md).

## Project Structure

```text
MEViT-lite-forensics/
├── app/streamlit_app.py          # Offline CPU Streamlit forensic dashboard
├── src/
│   ├── data/                     # Preprocessing, face cropping, MP4 sampling, labels
│   ├── db/                       # Single-table SQLite helper & schema.sql
│   ├── explain/                  # Spatial activation CAM, ELA, verdict, integrity, research Grad-CAM
│   ├── export/                   # Torch-free ONNX engine, Phase 8B exporter, CPU benchmark
│   ├── models/                   # CompactMEViT-B4 & frozen SRM layer (research/export)
│   ├── report/                   # Single-page A4 ReportLab PDF generator
│   └── training/                 # Losses, evaluation, training runner (research)
├── scripts/                      # Offline verify, local eval, benchmark, packaging, release check
├── docs/                         # Research metrics, architecture, flow, privacy, testing, checklist
├── tests/                        # Unit, integration, parity, and Phase 10 acceptance suites
├── .streamlit/config.toml        # Localhost-only, 25 MiB limit, telemetry disabled
├── requirements_local.txt        # Torch-free Windows CPU dependencies
├── requirements_train.txt        # Separate GPU training dependencies
├── setup_windows.bat             # One-time clean CPU venv setup
├── start_windows.bat             # Offline launcher
├── run_tests_windows.bat         # Acceptance test runner
├── benchmark_windows.bat         # Offline CPU benchmark runner
├── CHANGELOG.md
└── README.md
```

## Limitations & Status

- Running in **Academic Demonstration Mode** (`production_approved=False`): target `Intel Core i5-1135G7` latency benchmarking, physical Wi-Fi-off testing, and real-world known-provenance sample evaluation remain pending.
- Spatial Activation Heatmap is **not** class-specific Grad-CAM.
- Full limitations: [docs/LIMITATIONS.md](docs/LIMITATIONS.md).
- Screenshots are intentionally omitted from Git pending authorized non-sensitive demonstration media.

## References

- *MEViT: Generalization of Deepfake Detection With Meta-Learning EfficientNet Vision Transformer*, IEEE Open Journal of the Computer Society (2025). *(Base architecture inspiration; this repository implements the project's own binary SRM + PDL + DAL adaptation.)*
- FaceForensics++ dataset (c23/c40 compressed facial manipulations).

## Author & Academic Information

- **Student:** Suvakovan S.
- **Programme:** B.E. Computer Science and Engineering (`2023–2027`)
- **Institution:** University College of Engineering Kanchipuram
- **University:** Anna University
