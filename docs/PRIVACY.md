# Privacy & Data Handling

- **Local Processing Only:** Uploaded media is processed strictly in memory (or temporary MP4 file deleted in a `finally` block) on the user's computer. Zero files are uploaded externally.
- **No Raw Media BLOBs in SQLite:** `data/local_outputs.db` contains a single table (`saved_outputs`) with metadata only (`id`, `filename`, `sha256`, `verdict`, `fake_probability`, `gradcam_path`, `ela_path`, `pdf_path`, `created_at`).
- **Derived Files Stored on Disk:**
  - `outputs/gradcam/<uuid>_activation.png` (Spatial Activation Heatmap; path stored in legacy `gradcam_path` column)
  - `outputs/ela/<uuid>_ela.png` (JPEG Q90 ELA visualization)
  - `outputs/pdf/MEViT_Report_Scan_XXX.pdf` (created only when user clicks `Generate Report`)
  - Original uploaded media is **not** permanently archived.
- **OneDrive Sync Warning:** If this project folder resides inside a OneDrive-synchronized directory (e.g. `OneDrive\Documents\...`), Windows may automatically synchronize `data/local_outputs.db` and `outputs/` to cloud storage. For strictly private offline forensic use, extract the package to a local non-synchronized path such as `C:\MEViT-Offline\`.
- **Git Exclusion:** All models, checkpoints, databases, outputs, local acceptance datasets, benchmark reports, deployment ZIPs, and credentials are excluded via `.gitignore`.
