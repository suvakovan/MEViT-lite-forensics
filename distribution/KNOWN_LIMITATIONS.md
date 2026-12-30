# Known Limitations — ConvFormer-Nano v1.0.0

- **Academic Demonstration Only:** `production_approved=false`; not certified for legal, evidentiary, or production forensic decisions.
- **False Positives & False Negatives:** Authentic faces may be flagged as `FAKE`, and manipulated/AI-generated faces may be scored as `REAL`.
- **Compression Sensitivity:** Heavy JPEG or video compression (e.g., FF++ `c40`) substantially lowers detection accuracy.
- **Manipulation & Generator Coverage:** Lower ROC-AUC on subtle manipulations (`NeuralTextures`). Generalization to unseen future AI generators is uncertain.
- **Face Requirement:** Requires a visible human face; analyzes only the largest detected face (1.3x crop). No audio or lip-sync analysis.
- **Video Sampling:** Analyzes up to 8 uniformly sampled frames per MP4 clip.
- **Detector Distribution Shift:** Kaggle preprocessing used OpenCV Haar; MediaPipe crops can differ slightly (selectable under Advanced Settings).
- **Explainability Scope:** Offline UI displays a **Spatial Activation Heatmap**, **not** class-specific gradient-based Grad-CAM. ELA visualizes JPEG Q90 recompression differences only and cannot prove forgery.
- **Uncalibrated Score & UX Band:** Manipulation Score is an uncalibrated sigmoid output; the `±0.05` review band is an unvalidated UX heuristic.
- **Metadata Scope:** Missing EXIF does not imply forgery; C2PA/XMP hits are unverified byte-level indicators.
- **Hardware & Offline Pending:** Development timing uses Intel Core i5-13450HX; target **Intel Core i5-1135G7** latency benchmark and physical Wi-Fi-off confirmation remain pending.
- **Installer Unsigned & Model Extractable:** Windows SmartScreen may warn, and ONNX weights inside the installer can be extracted by end users.
- **Numerical Parity History:** Original strict (`1e-4`) and Phase 8A gates failed on FF++ validation diagnostics; active versioned policy `phase8b_v1` passed all 7,036 comparisons with 0 verdict disagreements.
