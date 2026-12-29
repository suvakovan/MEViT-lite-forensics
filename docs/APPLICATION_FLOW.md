# Application Flow

## Five-Stage Offline Analysis Workflow

```mermaid
flowchart TD
    S1["Stage 1: Input Media<br/>JPG/JPEG/PNG/WEBP/MP4 (<=25 MiB)"] --> S2["Stage 2: Integrity & Metadata<br/>SHA-256 + EXIF/XMP/C2PA scan"]
    S2 --> S3["Stage 3: Preprocessing<br/>1.3x Face Crop (224x224) / <=8 MP4 Frames"]
    S3 -->|"No face"| NF["NO_FACE Status<br/>NULL score in SQLite"]
    S3 -->|"Face crop(s)"| S4["Stage 4: CPU ONNX Inference<br/>Dynamic Linear INT8 + Flip-TTA"]
    S4 --> S5["Stage 5: Results & Reporting<br/>Score Gauge + 3 Visual Panels + SQLite + Explicit PDF"]
```

## Image vs Video Processing

- **Image:** Single frame decoded with EXIF transpose → largest face expanded `1.3×` → resized to `224×224` RGB → `engine.predict_crop()` (`B=1` single-pass or `B=2` Flip-TTA) → calibrated image threshold (`0.88` / `0.74`).
- **Video:** Up to `8` uniformly spaced MP4 frames preserving frame index and timestamp → valid face crops → `engine.predict_video_crops(..., evidence_frame="highest_prob")` → mean score across valid face frames compared against calibrated video threshold (`0.48` / `0.58`). Visual evidence displays the **highest-scoring** frame separately from the aggregate video score.

## SQLite & Explicit PDF Flow

```mermaid
sequenceDiagram
    participant U as User
    participant A as Streamlit App
    participant DB as SQLite saved_outputs
    U->>A: Click Analyze Media
    A->>A: Face crop + ONNX inference + Activation/ELA PNGs
    A->>DB: insert_scan_output(..., pdf_path=NULL)
    A-->>U: Render verdict + gauge + 3 base64 PNG panels
    U->>A: Click Generate Report
    A->>A: generate_forensic_pdf() -> outputs/pdf/MEViT_Report_Scan_XXX.pdf
    A->>DB: update_pdf_path(row_id, pdf_path)
    A-->>U: Display Download PDF button
```
