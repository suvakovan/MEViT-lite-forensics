# Security Policy — ConvFormer-Nano v1.0.0

- **Offline Localhost Design:** The embedded server binds strictly to `127.0.0.1` (never `0.0.0.0`), with `enableStaticServing=false`, `enableCORS=true`, `enableXsrfProtection=true`, and `gatherUsageStats=false`.
- **Integrity Verification:** Verify installer downloads against `SHA256SUMS.txt` before execution. At runtime, ConvFormer-Nano validates SHA-256 hashes of the ONNX model, calibration JSON, and receipts before loading.
- **No Auto-Updates or Secrets:** No credentials, API keys, remote telemetry endpoints, or auto-updaters are included.
- **Safe Uninstall:** Uses an ownership marker (`.convformer_install_owner`) and file manifest (`.convformer_installed_files.txt`) so only owned files are deleted.
- **Known Security Considerations:**
  - The Windows installer is **unsigned** (no code-signing certificate).
  - Bundled ONNX model weights (`mevit_int8.onnx`) are extractable from the installer.
  - Bundled third-party FFmpeg/codec libraries require licensing & security patch monitoring before any public release.
- **Reporting Issues:** Report suspected vulnerabilities via the project's private/authorized issue channel without uploading private face media or sensitive personal data.
