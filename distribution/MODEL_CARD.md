# Model Card — ConvFormer-Nano v1.0.0 (`Compact MEViT-B4 + SRM`)

## Overview

- **Product:** ConvFormer-Nano v1.0.0 (*Powered by QuantaConvViT*)
- **Tagline:** *Attention Alone Is Not Enough.*
- **Architecture:** Compact MEViT-B4 (`efficientnet_b4`) + 3 frozen 5x5 SRM high-pass filters + 6-layer Transformer encoder (`embed_dim=512`, `heads=8`)
- **Parameters:** `40,763,624`
- **Input:** `224 x 224` RGB face crop (`1.3x` expanded context box)
- **Outputs:** `logit` (`[B, 1]`), `feat_map` (`[B, 448, 7, 7]`)
- **Binary Mapping:** `0 = REAL`, `1 = FAKE`
- **Quantization:** Dynamic Linear INT8 (`CPUExecutionProvider`, `ORT_ENABLE_ALL`, `intra=4`, `inter=1`)
- **Model Sizes:** FP32 `155.43 MiB` -> INT8 `101.52 MiB` (**`34.68%`** size reduction)
- **Status:** Academic Demonstration Mode (`production_approved=false`)

## Calibration Thresholds (FF++ Validation Only)

| Mode | Image Threshold | Video Threshold |
| --- | ---: | ---: |
| Horizontal Flip-TTA (default) | `0.74` | `0.58` |
| Single-pass | `0.88` | `0.48` |

A `±0.05` near-threshold amber review band is a presentation-only UX heuristic and has not been independently validated.

## Validation Metrics (FF++ Validation — NOT Independent Test Performance)

- **FF++ validation frames:** `3,518`
- **Single-pass INT8 ROC-AUC:** `79.7777%` *(vs FP32 `79.7799%`, Δ `0.0022 pp`)*
- **Flip-TTA INT8 ROC-AUC:** `80.7405%` *(vs FP32 `80.7395%`, Δ `0.0010 pp`, `100.0%` verdict agreement)*
- **Flip-TTA INT8 validation accuracy:** `73.1381%` *(user-supplied Phase 8 validation summary)*
- **AI-generated validation recall:** `177 / 177` *(fake-only recall on validation split, **not** mixed-class accuracy; user-supplied Phase 8 validation summary)*

> **Evaluation Scope Warning:** ROC-AUC, accuracy, precision, recall, and verdict agreement measure distinct properties and must not be conflated. Validation metrics above are **not** independent held-out test results. See repository `docs/RESEARCH_RESULTS.md` for separately reported held-out test figures.

## Explainability & Score Honesty

- The offline Torch-free app displays a **Spatial Activation Heatmap** (ReLU-mean activations at `model.rgb.blocks[-1]`, horizontally unflipped before averaging under Flip-TTA). **It is NOT class-specific gradient-based Grad-CAM.**
- **Manipulation Score** is an uncalibrated sigmoid output and is **not** a guaranteed probability of forgery or authenticity.
- Universal AI-generated image detection is **not** claimed.
