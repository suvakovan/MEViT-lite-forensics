# Privacy & Confidentiality Notice — ConvFormer-Nano v1.0.0

- **Local Processing:** All image/video decoding, face detection, ONNX Runtime CPU inference, heatmap/ELA generation, and PDF reporting execute locally on your device.
- **Zero Cloud Calls:** ConvFormer-Nano makes no cloud inference calls, performs no uploads, collects no telemetry, and performs no automatic update checks.
- **Localhost Only:** The internal dashboard server binds strictly to `127.0.0.1` (never exposed to LAN/internet). Optional browser fallback opens only `http://127.0.0.1:<port>`.
- **Local Data Storage:** Scan history (`saved_outputs`), settings, logs, heatmaps, ELA images, and exported PDF reports are stored under `%LOCALAPPDATA%\ConvFormer-Nano\`. Original uploaded media is processed in memory and not copied into the SQLite database.
- **User-Controlled Exports:** PDF reports are created only when you explicitly click **Generate Report** and saved only to your chosen path when downloaded.
- **Data Deletion:** Uninstalling removes only application files by default and preserves your local data. Deletion of `%LOCALAPPDATA%\ConvFormer-Nano\` requires explicit interactive opt-in and confirmation.
- **Synchronized Folders Risk:** Avoid copying or exporting sensitive media/reports into cloud-synced folders (such as OneDrive, Google Drive, or Dropbox) if you require strictly local confidentiality.
- **Model Confidentiality Disclosure:** The distributed INT8 ONNX model (`mevit_int8.onnx`) is shipped inside the installer so it can run offline. **Any user with access to the installer can extract the ONNX model weights.** Do not treat the model file as confidential or copy-protected.
- **Authorized Media Only:** Analyze only media you own or have explicit permission to examine.
