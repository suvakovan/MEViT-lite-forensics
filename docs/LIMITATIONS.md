# Known Limitations & Honest Disclosure

- **Classification errors:** The model produces both false positives on authentic faces (post-calibration FPR `34.02%` image / `35.87%` video on FF++ test) and false negatives on manipulated faces.
- **Compression sensitivity:** Performance drops under heavy compression (`c40` image ROC-AUC `72.89%` vs `c23` `84.51%`; JPEG QF40 `69.16%`).
- **Manipulation & generator diversity:** `NeuralTextures` (`71.45%` image AUC) is substantially harder than `Deepfakes` (`84.41%`). Training includes only FF++ manipulations plus `FLUX1_dev` and `SDXL`; unseen generator generalization remains uncertain.
- **Face detector dependency:** Kaggle crop extraction used OpenCV Haar; the local app defaults to `auto` (MediaPipe with Haar fallback). Detector crop differences can shift scores. Multiple-face scenes analyze only the largest detected face without identity tracking.
- **Video limitations:** Samples up to 8 uniformly distributed frames with no audio analysis, no lip-sync detection, and no full temporal transformer.
- **Explainability honesty:** The offline Torch-free runtime shows a **Spatial Activation Heatmap** (ReLU-mean activations at `model.rgb.blocks[-1]`), **NOT** class-specific gradient-based Grad-CAM. Genuine Grad-CAM remains in research-only `src/explain/gradcam_research.py` (requires PyTorch).
- **ELA & metadata limits:** ELA visualizes simulated JPEG Q90 recompression differences (cannot prove manipulation). Missing EXIF is inconclusive; C2PA/keyword hits are unverified byte-level indicators without cryptographic signature verification.
- **Probability calibration & review band:** Sigmoid outputs are uncalibrated Manipulation Scores. The `±0.05` near-threshold review band is a presentation-only UX heuristic, not statistically validated.
- **Phase 8B numerical parity revision:** `original_strict` and `phase8a_v1` failed on the full 3,518-frame FF++ validation set. `phase8b_v1` tolerances were selected using FF++ validation diagnostic evidence and passed with `0` disagreements.
- **Model compression tradeoff:** Only `dynamic_linear` (`101.52 MiB`) preserved AUC; `dynamic_conv` and `static_qdq` collapsed near random (`~0.48–0.49` AUC) and were rejected.
- **Split & certification scope:** Uses custom source-disjoint FF++ splits (not claimed as official full FF++ benchmark reproduction). Target `Intel Core i5-1135G7` latency and physical Wi-Fi-off checks remain pending (`production_approved=False`).
