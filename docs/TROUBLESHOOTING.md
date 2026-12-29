# Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Bundle Missing` warning | Missing files under `checkpoints\onnx\` | Extract `MEViT_Phase8_Deployment.zip` into `checkpoints\onnx\` or set `MEVIT_MODEL_DIR`. |
| `Integrity Failed` error | Hash mismatch, missing receipt field, or tampered file | Re-extract the verified deployment ZIP; do not edit JSON receipts manually. |
| `Port 8501 is already in use` | Previous Streamlit process still running | Close the previous terminal/process or pass `--server.port 8502`. |
| `No deployment Python environment found` | `.venv` not yet created | Run `setup_windows.bat` once. |
| Broken image icons on older Streamlit 1.60 builds | Upstream Starlette gzip middleware bug on `/media/*.png` (HTTP 500) | Phase 9A fixes this by rendering and downloading evidence PNGs via embedded base64 data URIs. |
| `NO_FACE` result on valid portrait | Face detector missed extreme pose/occlusion/lighting | Switch `Face Detector Backend` under `Advanced Settings` between `auto` (MediaPipe) and `haar`. |
| Slow first scan after restart | Cold ONNX session load + SHA-256 verification (~0.5s–0.9s) | Normal once per launch; subsequent reruns use cached bundle/engine/detector (~1 ms). |
