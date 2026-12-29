# System Architecture

## End-to-End Architecture

```mermaid
flowchart LR
    A["FF++ + AI Faces<br/>(33,730 crops)"] --> B["Source-Disjoint Splits<br/>& Paired Augmentation"]
    B --> C["Compact MEViT-B4<br/>(Kaggle T4 x2 Training)"]
    C --> D["Phase 7 Eval &<br/>Val-Only Calibration"]
    C --> E["Phase 8B ONNX Export<br/>(Opset 17 + Dynamic Linear INT8)"]
    D --> F["Verified Bundle<br/>(checkpoints/onnx/)"]
    E --> F
    F --> G["Offline Windows CPU App<br/>(Streamlit + ONNX Runtime)"]
```

## Model & Inference Pipeline

```mermaid
flowchart TB
    X["Input RGB [B,3,224,224]<br/>float32 in [0,1]"] --> N["Internal ImageNet Norm"]
    N --> EB["EfficientNet-B4<br/>model.rgb.blocks[-1] -> feat_map [B,448,7,7]"]
    X --> SRM["3 Frozen 5x5 SRM Filters<br/>+ 3-stage Noise CNN"]
    EB --> FUSE["1x1 + 3x3 Fusion -> 49 Patches"]
    SRM --> FUSE
    FUSE --> VIT["CLS + 49 Patches -> 6-Layer ViT<br/>(D=512, 8 heads)"]
    VIT --> LOG["logit [B,1]"]
    LOG --> SIG["Stable Sigmoid<br/>(Flip-TTA: mean of sigmoids)"]
```

## Composite Training Loss (Research Only)

`L_total = L_BCE + 0.5 * L_PDL + 0.5 * L_DAL` (`BCEWithLogitsLoss`, real-patch compactness + real/fake cosine separation `PDL`, and clean/compressed CORAL covariance alignment `DAL`).

## Deployment Stack (Zero PyTorch)

- **UI:** Streamlit `1.60.0` (localhost `127.0.0.1:8501`, telemetry disabled, embedded base64 PNG data URIs bypassing Starlette `/media/*.png` HTTP 500 bug)
- **Inference:** ONNX Runtime `1.21.1` (`CPUExecutionProvider`, `ORT_ENABLE_ALL`, `intra=4`, `inter=1`)
- **Vision & Media:** OpenCV (`opencv-contrib-python`), Pillow, MediaPipe (with Haar fallback), PyAV
- **Persistence:** SQLite (`saved_outputs` single table, no BLOBs) + ReportLab single-page A4 PDF
