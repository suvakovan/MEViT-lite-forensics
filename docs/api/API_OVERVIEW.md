# ConvFormer-Nano REST API v1.0.0 — Overview

**Powered by QuantaConvViT** (*Compact MEViT-B4 + 3 frozen 5×5 SRM filters*)
**Default Local Inference API:** `http://127.0.0.1:8000` (loopback only)
**Local Developer Console:** `http://127.0.0.1:8001` (loopback only)

- **Status:** Academic Demonstration Mode (`production_approved = false`, `public_distribution_approved = false`).
- **Offline-first:** CPU-only ONNX Runtime (`CPUExecutionProvider`), zero PyTorch, zero cloud APIs, zero external CDNs.
- **Separation:** Public inference API (`app/api_server.py`) mounts **zero** administrative key-management routes.
- **Model contract:** Frozen `mevit_int8.onnx` (`101.52 MiB`), sequential video inference only (`predict_batch_crops` disabled).
