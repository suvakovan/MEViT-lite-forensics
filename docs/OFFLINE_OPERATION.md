# Offline Operation & Wi-Fi-Off Checklist

The local application runs **100% offline** after one-time dependency installation and deployment bundle placement:
- Binds strictly to `127.0.0.1:8501` (`headless = true`, `enableStaticServing = false`, `gatherUsageStats = false`).
- Zero cloud APIs, zero Hugging Face downloads, zero external fonts, zero CDN assets.
- Evidence PNG images and PNG downloads use embedded offline base64 data URIs.

## Automated vs Physical Offline Verification

- **Automated simulation:** `python scripts/verify_offline.py` blocks external `socket.create_connection` and `socket.getaddrinfo` inside the Python process while allowing `127.0.0.1`.
- **Physical Wi-Fi-off test (manual checklist):**
  1. Enable Airplane Mode / disable Wi-Fi and Ethernet on the target Windows laptop.
  2. Run `start_windows.bat` and open `http://127.0.0.1:8501`.
  3. Confirm sidebar displays `Model Ready`, `Offline CPU`, `INT8`, `Academic Demonstration Mode`.
  4. Analyze an authorized portrait image and verify all 3 evidence panels render.
  5. Click `Generate Report`, then `Download PDF`, confirming the file saves under `outputs/pdf/`.
  6. Analyze a short MP4 video and verify per-frame scores + highest-scoring evidence frame.
  7. Analyze a no-face image and verify `NO_FACE` with `NULL` score.
  8. Refresh the browser and verify `Scan History` retains all records.
