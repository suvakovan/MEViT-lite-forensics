# ConvFormer-Nano v1.0.0

**Powered by QuantaConvViT**  
*Attention Alone Is Not Enough.*

ConvFormer-Nano is an offline facial forensics application designed to assist users in
identifying manipulated deepfakes and AI-generated facial images using a compact
convolutional and Vision Transformer architecture optimized for CPU inference.

## Key Features

- Offline image analysis (`.jpg`, `.jpeg`, `.png`, `.webp`) up to 25 MiB
- MP4 video analysis (up to 8 uniformly sampled frames, highest-score evidence frame)
- Horizontal Flip-TTA probability averaging (enabled by default)
- Face detection (MediaPipe / OpenCV Haar) with 1.3x expanded facial context crop
- Spatial Activation Heatmap (ReLU-mean feature map visualization — **not** class-specific Grad-CAM)
- OpenCV Error Level Analysis (JPEG Q90 recompression difference map)
- SHA-256 fingerprinting and EXIF / XMP / unverified C2PA marker inspection
- Local SQLite scan history (`%LOCALAPPDATA%\ConvFormer-Nano\data\local_outputs.db`)
- Single-page A4 PDF forensic report export (explicit Generate -> Download flow)
- 100% local CPU-only ONNX Runtime (`INT8`, `CPUExecutionProvider`)

## Release Status

`release_candidate` — **academic demonstration only** (`production_approved=false`,
`public_distribution_approved=false`). Do not treat predictions as guaranteed proof of
authenticity or manipulation.

## Quick Verification

Verify the installer checksum against `SHA256SUMS.txt` before running:

```powershell
Get-FileHash .\ConvFormer-Nano-Setup-v1.0.0-x64.exe -Algorithm SHA256
```

Expected SHA-256: `5ad166faf622ea2cb8c6830132d7325f7ddf4ceee1ed4d2a322a6f2c5a1c21c9`
