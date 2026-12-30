# API Limitations

- **Academic Demonstration Mode:** `production_approved = false`, `public_distribution_approved = false`.
- **Uncalibrated scores:** `fake_probability` / `manipulation_score` is a model-derived sigmoid score, not a statistically calibrated probability of forgery.
- **Explainability honesty:** `spatial_activation_heatmap_png_b64` shows ReLU-mean neural activations, NOT class-specific Grad-CAM.
- **Single-worker CPU capacity:** Designed for local CPU inference (`1` Uvicorn worker, `1` concurrent inference slot).
- **No cloud deployment yet:** Hugging Face Spaces Docker deployment is deferred to Phase 14.
- **Conservative mode:** Video-only (`0.79`); heavily compressed `c40` recall drops to `44.32%`.
