# Optimized MEViT: Compression-Robust, Explainable, CPU-Deployable Binary Deepfake Detection System

Project: **MEViT-lite-forensics**. Phase 1 establishes the foundation; Phase 2 extends integrity/storage APIs; Phase 3 adds reusable preprocessing, datasets and leakage-safe splits.

Binary facial media classifier for the UCEK capstone. REAL = 0, FAKE = 1, including synthetic faces. No face ends processing. No trained checkpoint is included. The starter can display the crop and integrity information before model deployment.

## 1. Local setup

Clone the repository or extract its ZIP. Install 64-bit Python 3.12 on Windows and run `start_windows.bat` from the extracted folder. The first run requires internet for package installation. Open http://127.0.0.1:8501. Subsequent launches reuse the environment. The startup script fingerprints requirements and its own setup logic; changes automatically trigger dependency checks and setup. A valid environment is reused without repeated installation. An invalid environment is preserved and reported for repair. Keep this environment separate from training.

Manual Windows setup from the project root

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements_local.txt
.venv\Scripts\python.exe -m src.db.db_helper
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

On Linux use python3.12 and .venv/bin/python. For tests install pytest and run `python -m pytest -q tests/test_local.py` with the local interpreter. MediaPipe uses packaged face detector weights. All processing is local. Verify with Wi-Fi disconnected on the deployment machine.

## 2. Kaggle preflight

Keep GPU off. Enable Internet and grant the notebook access to the existing HF_TOKEN secret. Run 01_data_prep_kaggle.ipynb. It checks identity and file header access without printing the token or downloading the dataset. A failure may mean access, file layout or connectivity needs attention. Never paste credentials into source. The remaining notebooks provide setup and export cells, not a complete training loop.

Use a separate Python 3.12 training environment with requirements_train.txt. Preserve CUDA-capable PyTorch and torchvision on Kaggle. Check CUDA availability before spending training time. For CPU testing install the matching CPU wheels first. Run `python -m pytest -q tests/test_train.py tests/test_gate.py tests/test_labels.py`. Use the local dependencies for MediaPipe crop preparation in a separate preprocessing environment to avoid OpenCV package collisions.

For the next sprint block use the gated smoke set first. For FF++ use the approved script with --server EU2 and c23/c40 only. Split by source video before frame extraction. Keep corresponding fakes, compression variants and frames together. Reserve Celeb-DF v2 for zero-shot testing. Include licensed AI-generated face examples as FAKE. Record source and pairing provenance.

## 3. Training contract

Pass raw labels to notebook 02. The training step calls `src/data/labels.py` exactly once for raw-label callers before duplicating labels for the two views. Dataset wrappers already standardize labels: their callers must pass `labels_are_standardized=True` explicitly.

| Source | Raw values | Training values |
|---|---|---|
| `prithivMLmods/Deepfake-vs-Real` | Fake 0, Real 1 | Fake 1, Real 0 |
| `FaceForensics++` | original 0, manipulated 1 | unchanged |

Use `sources=FFPP` for FF++ or a list of source IDs for mixed batches. Unregistered sources raise an error. For validation NPZ files, store the converted labels in y. Never invert labels again in the loss or export step.

Read src/models/srm_layer.py, compact_mevit.py, then src/training/losses.py. Use 224×224 RGB uint8 crops. Apply src/data/augmentations.py once. Only training gets random transforms. Input is float32 NCHW in [0,1]. RGB normalization and SRM scaling happen inside the model.

The six-layer transformer takes 49 patch tokens and a learned CLS token. Training returns a single CLS logit [B,1], patch outputs [B,49,512] and CLS features [B,512]. Evaluation returns logit and feat_map [B,C,7,7] from rgb.blocks[-1] before the EfficientNet head. C is 448 for B4 or 352 for B2. Older weights and validation receipts are incompatible.

### Exact loss contract

This is the project's own adaptation. Each source provides a clean view (original/c23, domain 0) and a compressed view (matched c40 or JPEG, domain 1). Both keep their binary label, including FAKE for synthetic faces. Include at least two sources and both classes in each batch. Use training_views(seed=7) on clean crops to generate aligned JPEG pairs. JPEG is guaranteed for the compressed partner. The separate single-view transforms(training=True) retains p=0.6 for ordinary augmentation and must not be used to assign domain labels. Use the same spatial transform for matched c23 and c40 frames. Gather outputs from both GPUs before computing the loss.

- BCE uses BCEWithLogitsLoss with mean reduction on the CLS logit.
- PDL L2-normalizes each patch along its embedding dimension with epsilon 1e-8. Pool all authentic patches into R and all fake patches into F. Average 1 minus cosine over distinct unordered pairs within R. Add the average positive part of cosine over all R × F pairs. A cosine at or below zero pays no separation penalty. There is no fake-fake compactness penalty.
- DAL uses CORAL. Compute each domain's centered sample covariance of CLS vectors with denominator n−1. Sum the squared elementwise covariance differences and divide by 4D².
- Total = BCE + 0.5 PDL + 0.5 DAL. Compute losses in FP32 even with mixed precision. Test values against an explicit pairwise reference in tests/test_train.py.

Notebook 02 includes train_step(clean, compressed, raw_labels, sources=HF_STARTER). Supply float32 [N,3,224,224] clean and compressed tensors and [N] labels. The effective batch is 2N. Call scheduler.step() once per epoch. Dataset loading, epoch loops and model selection remain separate work.

## 4. Export after training

Save the unwrapped model state_dict to best_auc.pt. Prepare validation.npz with x (float32 RGB N×3×224×224 in [0,1]) and y (N binary labels with both classes). Use representative held-out data, never test data. From the training environment run

```bash
python -m src.export.quantize_onnx best_auc.pt validation.npz
```

Append --backbone efficientnet_b2 only for B2. The exporter tests FP32 parity and absolute ROC-AUC difference below 0.01 with and without flip averaging. It writes validated.json only on success. Copy validated.json, mevit_int8.onnx and gradcam_tail.pt.gz together into models/ and restart the local app. The receipt detects file mismatches. It cannot establish dataset quality or absolute accuracy. Review the measured AUC before using any model.

## 5. Local acceptance

Test portrait, synthetic face, compressed image, no-face image and short MP4. Files are limited to 25 MB. MP4 requires indexed frames and samples 5–8 evenly spaced positions. The app averages scores over detected crops, using the largest face per frame without identity tracking. The displayed sample is closest to the mean. Video decoding is sequential and may be slower than image inference.

Metadata scanning checks raw byte markers only. Missing metadata does not prove stripping. C2PA signatures are not verified. Scores are uncalibrated. A successful scan automatically writes Grad-CAM and ELA PNGs plus one saved_outputs row with NULL pdf_path. Clicking Export PDF writes the report and updates that same row by ID. The download payload is prepared in memory. Repeated clicks reuse the file. The active upload is cached for Streamlit reruns. A fresh session, new upload or changed TTA setting triggers a new scan. Protect the outputs folder and the database because they contain sensitive face data.

Pillow inspects Make, Model, Software and DateTimeOriginal. camera_exif_present requires Make or Model. metadata_stripped means no recognized camera information was found on a readable image and is displayed as "No recognized camera metadata found." Specific AI markers take precedence as c2pa_ai_detected, an unverified indicator status that never assigns the model verdict. An unsupported container or failed read gets metadata_unavailable. Raw keyword matches can be incidental. Optional c2pa import is guarded. No remote requests or C2PA signature checks occur.

## Grad-CAM deployment

ONNX outputs logit and feat_map. A feature map alone cannot provide gradients. The exporter saves the downstream graph separately with the largest matching tensors removed. At startup it reconstructs those tensors from INT8 initializers. This requires CPU PyTorch and ONNX locally. Only use your own trusted artifacts. A file hash alone does not authenticate a model.

For the selected face, differentiate the signed class logit through the floating-point reconstruction at the exported final EfficientNet block. Spatially average gradients per channel, combine channels, apply ReLU and blend at 0.45. Flip mode aligns both maps. The derivative approximates quantized inference. No attention rollout is used. A zero map leaves the crop unchanged. The model verdict always uses the INT8 score.

## Development checks

Run python -m tests.smoke_export from the training environment for both backbone exports. The upstream README reports random-weight Linux CPU checks with Python 3.12 passed at batch sizes 1 and 2 for both models. B4 has 40,763,624 parameters and B2 has 30,670,242. The B4 INT8 file measured 41.39 MB and the compressed Grad-CAM graph 14.94 MB. This excludes installed libraries. Trained sizes may differ. Accuracy, calibration, robustness, trained-model parity, Windows offline operation and target laptop speed remain unverified. The current AUC gate checks the supplied validation set as a whole. Report separate c23 and c40 results before deployment.


## Phase 1 foundation and research scope

The research problem is to detect manipulated and AI-generated human faces despite compression, while retaining useful explanations and fitting a consumer CPU deployment. The base paper is *MEViT: Generalization of Deepfake Detection With Meta-Learning EfficientNet Vision Transformer*, IEEE Open Journal of the Computer Society (2025), DOI [10.1109/OJCS.2025.3568044](https://doi.org/10.1109/OJCS.2025.3568044). The loss here is the project's locked binary adaptation, rather than a claim of exact paper reproduction.

Only REAL = 0 and FAKE = 1 are classification labels. FAKE includes deepfakes, face swaps, manipulated facial content and AI-generated human faces. No face is an abstention, not a third class. Multiclass/four-class detection, MC-PDL, ISO/IEC 19794-5 compliance, audio/voice detection, lip-sync verification, cloud inference, accounts, complaint workflows and non-face classification are outside scope.

The five finalized enhancements are:

1. Compression-aware augmentation and three frozen 5x5 SRM high-pass filters.
2. Face cropping with 1.3x expanded context.
3. Grad-CAM and Error Level Analysis (ELA).
4. Compact MEViT with INT8 ONNX quantization.
5. A fully offline local CPU application after dependency setup and trusted artifact transfer.

The five-stage application workflow is:

1. Read uploaded bytes locally; compute SHA-256 before decoding/resizing and inspect metadata.
2. Decode the image or sample video frames, detect faces and form 1.3x context crops. Stop if no face is detected.
3. Validate the local deployment files and run binary ONNX inference with CPUExecutionProvider.
4. Display the score, Grad-CAM and ELA; automatically save both PNG maps and one SQLite row with NULL pdf_path.
5. On Export PDF, save the report locally and update pdf_path on that same row by its ID.

The primary pretrained backbone is efficientnet_b4; efficientnet_b2 is the fallback. The RGB branch and three-stage noise CNN fuse into a six-layer transformer (D=512, eight heads, MLP ratio 4.0, GELU, dropout 0.1), with 49 spatial patches and one CLS token. There is one binary logit. Pretraining is requested during later Kaggle training setup, never local inference. The locked loss is:

```text
L_total = L_BCE + 0.5 * L_PDL + 0.5 * L_DAL
BCE: BCEWithLogitsLoss on [B, 1] CLS logits
PDL: authentic patch compactness and real/fake cosine separation on [B, 49, D]
DAL: CORAL covariance alignment of clean/compressed CLS embeddings [B, D]
```

Grad-CAM targets `model.rgb.blocks[-1]` (equivalent to `efficientnet.blocks[-1]`), producing [B, C_rgb, 7, 7]. ONNX output names are `['logit', 'feat_map']`. The differentiable shared-weight tail requires CPU PyTorch and ONNX locally. No ViT attention rollout is used.

The 8,000-image Hugging Face starter dataset's original mapping is Fake=0, Real=1; apply `y = 1 - label` once only for `prithivMLmods/Deepfake-vs-Real`. FaceForensics++ retains original=0 and Deepfakes/Face2Face/FaceSwap/NeuralTextures=1. AI-generated human faces are FAKE=1. `src/data/labels.py` remains the conversion authority. Converted validation labels must not be inverted again.

## Repository layout

```text
MEViT-V.2/                      # local checkout of MEViT-lite-forensics
|-- .streamlit/config.toml
|-- app/{__init__.py,streamlit_app.py}
|-- notebooks/                  # three existing setup/export notebooks
|-- src/
|   |-- __init__.py
|   |-- data/                   # augmentations, face_crop, labels, media
|   |-- models/                 # compact_mevit, srm_layer
|   |-- training/               # losses
|   |-- export/                 # quantize_onnx
|   |-- explain/                # gradcam_ela, integrity, tail
|   |-- db/                     # db_helper, schema.sql
|   `-- report/                 # pdf_generator
|-- tests/                      # original test suite and smoke_export
|-- data/.gitkeep
|-- models/.gitkeep
|-- checkpoints/.gitkeep
|-- outputs/{gradcam,ela,pdf}/.gitkeep
|-- .gitignore
|-- requirements_train.txt
|-- requirements_local.txt
|-- start_windows.bat
|-- PHASE1_REPORT.md
`-- README.md
```

Every Python package above retains its existing __init__.py. Data, checkpoints, deployment weights, databases, reports and private download scripts are excluded from Git. Source paths src/data and src/models remain tracked.

## Environments and dependency compatibility

Later training uses Kaggle Notebooks, Tesla T4 x2, FP16 automatic mixed precision, Internet during setup, and an approximately 30-hour weekly GPU budget. Phase 1 does not run notebooks, download datasets, install ML packages, train, evaluate, export or deploy models.

The reference training pair torch 2.7.1 / torchvision 0.22.1 is listed together in the [official PyTorch previous-version instructions](https://pytorch.org/get-started/previous-versions/). Kaggle's image can change: inspect its runtime first and keep a compatible CUDA-enabled pair. Do not blindly install the full training file over preinstalled torch/torchvision or use the CPU index there. The following are **future setup commands**, not Phase 1 execution:

```python
import torch, torchvision
print(torch.__version__, torchvision.__version__, torch.version.cuda)
assert torch.version.cuda is not None, 'GPU training requires a CUDA build'
# At the later GPU preflight, also verify torch.cuda.is_available() and both T4s.
```

When retaining a preinstalled pair, prepare a requirements copy that excludes the two reference pins and constrain their installed versions so timm cannot silently replace them:

```python
from pathlib import Path
from importlib.metadata import version
lines = Path('requirements_train.txt').read_text().splitlines()
Path('/tmp/mevit-train-extra.txt').write_text('\n'.join(
    line for line in lines if not line.startswith(('torch==', 'torchvision=='))
) + '\n')
Path('/tmp/mevit-torch-constraints.txt').write_text(
    f"torch=={version('torch')}\ntorchvision=={version('torchvision')}\n"
)
```

```bash
python -m pip install --dry-run -r /tmp/mevit-train-extra.txt -c /tmp/mevit-torch-constraints.txt
# Review the resolver plan, then during later authorized training setup:
python -m pip install -r /tmp/mevit-train-extra.txt -c /tmp/mevit-torch-constraints.txt
python -m pip check
```

Check the installed pair against PyTorch's compatibility listing before using this procedure. If incompatible, select a matched CUDA pair deliberately. The pinned reference file is suitable for a fresh training environment with an appropriate CUDA wheel source. Inspect Kaggle's preinstalled OpenCV packages before installation: only one distribution providing cv2 can be present. Training uses opencv-python-headless; MediaPipe face preprocessing belongs in a separate CPU environment using the local requirements and opencv-contrib-python. Do not merge these environments.

The target local environment is Windows x64, Python 3.12, Intel Core i5-1135G7 (4 cores/8 threads), 16 GB RAM, no NVIDIA GPU, and ONNX Runtime CPUExecutionProvider. [MediaPipe 0.10.21 publishes a CPython 3.12 Windows x64 wheel](https://pypi.org/project/mediapipe/0.10.21/#files). Its transitive dependencies (including JAX/JAXlib and protobuf) still require resolver and import validation on the target machine. NumPy stays below 2. These are reference version constraints, not a fully frozen transitive lockfile. Do not install TensorFlow, CUDA packages, timm, torchvision or other training-only packages into the local environment. Pillow provides EXIF extraction; c2pa-python remains optional. No ML dependency installation was performed in Phase 1.

From PowerShell in the checkout, the supported later startup command is:

```powershell
.\start_windows.bat
```

It reuses a valid .venv, installs CPU PyTorch through the official CPU wheel index before the local requirements, creates runtime directories, initializes SQLite through src.db.db_helper and binds Streamlit to 127.0.0.1:8501. Initial setup requires Internet; inference requires no network access. A changed requirements file triggers setup again. Existing invalid environments are reported for repair without deletion. Retain all existing databases and records. Disconnect Wi-Fi for the later offline acceptance check.

## Metadata, storage and privacy

Hash original raw bytes before any decode or resize. Pillow extracts Make, Model, Software and DateTimeOriginal. Status values are c2pa_ai_detected, camera_exif_present, metadata_stripped and metadata_unavailable. The AI status is an unverified supporting indicator only. The name metadata_stripped describes absent fields on a readable image; it does not establish that anyone removed metadata. Missing EXIF never proves manipulation. Best-effort raw/XMP keyword signals are c2pa, adobe, midjourney, dall-e, gemini and generated. They are unverified keyword matches, not verified C2PA cryptographic authentication. Optional c2pa imports are guarded against missing libraries and runtime failures.

SQLite uses exactly one application table, saved_outputs, with id, filename, sha256, verdict, fake_probability, gradcam_path, ela_path, pdf_path and created_at. SQLite's internal sqlite_sequence is not an application table. Images, videos and model weights are never stored as database blobs. Successful inference saves two map PNGs and inserts one row with pdf_path=NULL; PDF export updates that existing row by ID. Initialization is idempotent and preserves records.

Keep HF_TOKEN in Kaggle Secrets or environment variables. Never print tokens, hardcode credentials, commit private download scripts, datasets, model weights or generated reports, or upload user media. User media processing and report storage remain local. Protect maps, reports and the database: face maps contain sensitive content. Bind only to 127.0.0.1; Streamlit telemetry and static serving are disabled. Only load trusted artifacts; digest matching detects mismatches but does not authenticate the publisher.

## Current status, targets and future work

Existing source modules, notebooks and tests are preserved. Training notebooks are starter components: dataset loading, epoch orchestration and model selection remain incomplete. No trained model is included and the system is not claimed to be fully trained. The complete local inference package requires all three files together:

```text
models/mevit_int8.onnx
models/gradcam_tail.pt.gz
models/validated.json
```

Engineering targets, **not measured trained-model results**, are approximately 40-60M parameters for B4, approximately 45-60 MB of deployment model artifacts (ONNX plus compressed Grad-CAM tail, excluding installed libraries), less than 1,000 ms per image on the target laptop, and less than 1.0 percentage point ROC-AUC difference after INT8 quantization. Upstream random-weight size/check results in Development checks are historical reports and were not reproduced during Phase 1. No accuracy, AUC or latency measurements were produced in this phase.

Known limitations include incomplete training orchestration, uncalibrated probabilities, approximate gradients through the reconstructed quantized tail, heuristic ELA/metadata signals, largest-face selection without tracking, slower sequential video decoding, and unverified target-laptop performance. The original repository does not include a LICENSE file; confirm reuse/distribution rights before distributing it or adding external code. Preserve attribution and any applicable upstream/data/model licenses.

Future authorized phases cover licensed dataset setup and leakage-safe splits, paired preprocessing, Kaggle training, per-compression and cross-dataset evaluation, quantization validation, calibration, offline acceptance and target-laptop profiling. Phase 1 stops at foundation configuration and verification; see PHASE1_REPORT.md for executed checks and remaining validation.


## Phase 2: local database, integrity and metadata APIs

`src/db/schema.sql` is preserved: one application table, `saved_outputs`, with the existing nine columns and non-unique SHA-256 index. No records are removed or automatically reused as predictions. Duplicate lookup is informational because a later model, threshold or TTA setting may change the result.

Database entry points in `src.db.db_helper`:

```python
init_db(db_path="data/local_outputs.db")
insert_scan_output(filename, sha256, verdict, fake_probability,
                   gradcam_path, ela_path, db_path="data/local_outputs.db") -> int
update_pdf_path(record_id, pdf_path, db_path="data/local_outputs.db") -> None
find_by_sha256(sha256, db_path="data/local_outputs.db") -> list[dict]
list_recent_outputs(limit=20, db_path="data/local_outputs.db") -> list[dict]
```

Relative database paths resolve against the project root; absolute paths support isolated testing. SHA-256 input must contain 64 hex characters and is normalized to lowercase. Verdicts are validated, probabilities must be finite and in [0,1] when supplied, and IDs/limits must be positive integers. NO_FACE can explicitly store nullable probability and artifact paths; the application does not automatically persist no-face inputs. Queries use bound parameters, writes use transactions, and connections close reliably. Lookup/history order is created_at DESC then id DESC. Artifact paths within the project are stored relatively when appropriate.

Existing `initialize(root=ROOT)`, `save_maps(name, digest, verdict, probability, gradcam, ela, root=ROOT)` and `save_pdf(row_id, pdf, root=ROOT)` callers are preserved. Map insertion uses the validated reusable insert helper. PDF export serializes writes, reuses successful exports, avoids overwriting an occupied report path, and rolls back/cleans newly written files on failure. Uploaded filenames are stored as labels; artifact filenames are generated separately. The existing Streamlit active-inference cache continues to prevent duplicate inserts on reruns.

Integrity entry points in `src.explain.integrity`:

```python
compute_sha256_bytes(raw_bytes: bytes) -> str
compute_sha256_file(file_path: str) -> str  # pathlib.Path also accepted; 64 KB chunks
inspect_metadata(raw_bytes: bytes, filename: str = "") -> dict
inspect_bytes(raw_bytes: bytes)  # backward-compatible (digest, metadata) tuple
```

Pillow supports JPEG, PNG and WEBP EXIF including nested DateTimeOriginal. MP4, unsupported and corrupt bytes are handled safely; MP4 EXIF is unavailable because this phase does not parse video metadata. Raw-byte marker scanning still runs for all containers. Original bytes are always hashed before decoding.

The metadata dictionary retains `status`, `exif`, `keywords` and `c2pa`, and adds `xmp_hits`, `c2pa_available`, `c2pa_marker_present`, `ai_marker_present` and `provenance_verified`. `keywords` is a backward-compatible alias by value for `xmp_hits`. Marker order is deterministic and duplicates are removed. The xmp_hits name describes a best-effort byte scan, not proof of a parsed XMP manifest.

Generic c2pa/jumbf/adobe/generated matches do not establish AI origin. More specific markers include named generator strings, ai-generated wording and IPTC trainedAlgorithmicMedia/compositeWithTrainedAlgorithmicMedia terms. Even these can occur incidentally: c2pa_ai_detected is a legacy indicator name, not C2PA authentication or a REAL/FAKE decision. Provenance remains unverified. Optional c2pa import failures are guarded; no manifests, certificates or user media are fetched or uploaded.

Run the CPU-only tests from the checkout:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_phase2_db_integrity.py -v
.venv\Scripts\python.exe -m pytest tests/test_local.py -v
```

Tests use synthetic media and temporary databases. The existing metadata regression now expects the explicitly requested AI-marker precedence while retaining camera EXIF extraction assertions and adding unverified-provenance checks. See PHASE2_REPORT.md for actual results and limitations. No trained artifacts or GPU work are needed for Phase 2.


## Phase 3: preprocessing and dataset pipeline

The external numerical contract is RGB uint8 HWC [0,255] into RGB float32 CHW/NCHW [0,1] at 224x224. EfficientNet ImageNet normalization and SRM intensity scaling stay inside the unchanged model. IMAGENET_MEAN and IMAGENET_STD are documentation constants only; no external A.Normalize is used. Validation, NumPy ONNX input, flip TTA and stress transforms share this scaling. The Streamlit predictor now calls the same NumPy preprocessing helpers.

### Offline face detection and sampling

`FaceCropper(model_selection=1, min_detection_confidence=0.5, backend="auto")` owns one reusable native detector and supports close/context-manager usage. Auto selects MediaPipe when initialization succeeds and otherwise uses OpenCV's bundled frontal-face Haar cascade; no-face results never trigger backend switching. Explicit mediapipe and haar modes are available. Initialization errors are distinct from no-face results. The active `backend` and optional `fallback_reason` are exposed. Haar confidence is None because it is unavailable/un-calibrated; it is never invented. A no-face response retains confidence=0.0 as the requested sentinel.

`FaceCropper.crop_face(rgb_image, scale=1.3, out_size=224)` selects the largest valid detection, using confidence as a tie-breaker, then expands, clamps and resizes it. RGB channel order is the caller's contract; shape and dtype can be validated, but RGB versus BGR cannot be inferred reliably from pixels. The successful result contains face_detected, crop_rgb, bbox and confidence; crop_rgb is contiguous RGB uint8. Native detectors must be created inside their owning process, not placed on datasets sent to Windows workers.

`expand_and_clamp_bbox` uses a centered square with side=1.3*max(width,height), rounded coordinates and image clamping. For a 200x200 image, (50,50,150,150) becomes (35,35,165,165); for 100x100, (0,0,20,20) becomes (0,0,23,23), and (80,80,100,100) becomes (77,77,100,100). Entirely outside or invalid detections are rejected before expansion. The legacy bounds(width,height,xywh) adapter retains outward floor/ceil rounding and returns None for invalid detections. detector() and crop_face(rgb,engine) remain usable by Streamlit; the latter still returns a crop or None and accepts native MediaPipe engines too.

`sample_video_frames(video_path, num_frames=8)` accepts local MP4 paths, samples unique chronological linspace indices including endpoints where possible, and returns frame_index, timestamp_sec and contiguous RGB frame_rgb. Short clips return up to their total frame count. Invalid or unavailable FPS gives timestamp_sec=None. Corrupt/zero-frame/failed-decode inputs raise clear errors, and VideoCapture is always released. There is no training-video upload-size limit here. The existing in-memory PyAV frames() still enforces Streamlit's 25 MB input limit and 5-8 frame samples for supported indexed clips; local uploads are recommended to be at most 30 seconds. Raw-byte hashing remains before decoding.

### Preprocessing and augmentation APIs

```python
from src.data.augmentations import preprocess_for_onnx, preprocess_tta_pair_for_onnx
x = preprocess_for_onnx(crop_rgb_224)           # (1,3,224,224), float32, contiguous
pair = preprocess_tta_pair_for_onnx(crop_rgb_224)  # (2,3,224,224): original then flip
```

Black maps to 0, white to 1 and mid-gray to approximately 128/255. These helpers, bbox expansion, FaceCropper and file-based sampling can be used without importing torch or Albumentations. PyAV is imported only by the existing in-memory video branch.

Training-only factories lazy-import Albumentations 2.0.8 and ToTensorV2:

| API | Behavior |
|---|---|
| get_train_transforms(img_size=224, seed=42) | Resize; JPEG Q40-95 p=.6; Gaussian/motion blur p=.25; downscale .5-.85 p=.25; horizontal flip p=.5; color jitter p=.3; float conversion; CHW tensor |
| get_val_transforms(img_size=224) | Deterministic resize, float [0,1], CHW tensor |
| get_jpeg_stress_transform(quality, img_size=224) | Fixed-quality JPEG p=1 after resize; float and CHW conversion |
| training_views(seed=42) | Picklable paired shared augmentation and guaranteed JPEG partner Q40-95 |

Color jitter uses brightness=.15, contrast=.15, saturation=.1 and hue=.02. Gaussian blur uses kernels 3-5 and motion blur kernel 3. Seeded pipelines advance their own random sequences across samples; seeds are not reset per image. Stress settings are QF100/80/60/40. QF100 is recompressed JPEG, not an untouched baseline; get_val_transforms provides the additional untouched baseline. No benchmark results were calculated in Phase 3.

PairedTrainingViews optionally accepts an actual compressed_image of the same shape. It applies the same shared spatial/photometric parameters to both real partners and does not recompress c40 again. Synthetic pairs get guaranteed JPEG compression on the compressed partner after shared augmentation. Both preserve source face identity and label. Picklable classes replace the former nested transform closure.

### Dataset labels and compression domains

| Source | Incoming label | Wrapper output |
|---|---|---|
| prithivMLmods/Deepfake-vs-Real | Fake=0, Real=1 | FAKE=1, REAL=0, converted once through labels.py |
| FaceForensics++ | original=0, manipulated=1 | unchanged |
| AI-generated human face records | FAKE=1 | unchanged; source="ai_generated" is separate metadata |

| Compression view | domain_id |
|---|---|
| Source/original/c23 training view | 0 |
| JPEG partner/c40 view | 1 |

Domain 0 describes the chosen training view; it does not prove the source had no compression. Dataset source is never a third CORAL domain or a third classification label.

`HFDeepfakeDataset(split, transform=None, image_column="image", label_column="label")` accepts an already loaded split and decodes one row at a time. It converts PIL grayscale/RGBA images to RGB, supports uint8 image arrays, defaults to validation transforms, and returns (tensor, float_label, domain=0). It performs no downloads. `remap_hf_deepfake_label` delegates to the existing binary_label implementation.

`FFPPFrameDataset(records, transform=None, source=FFPP)` accepts (image_path, standardized_label, binary_domain) records, loads RGB pixels lazily and returns (tensor, float_label, domain). AI face records may use source="ai_generated", which enforces label=1 and still allows only domain 0/1. Missing/unreadable paths and invalid labels/domains are errors rather than silently skipped samples.

`PairedFaceDataset(dataset, compressed_dataset=None, pair_ids=None, compressed_pair_ids=None, transform=None)` returns (clean_tensor, compressed_tensor, standardized_label). A single base dataset creates JPEG partners. Real c23/c40 datasets require matching explicit (canonical_video_id, frame_index) keys, matching labels and domains 0/1; shape/correspondence failures are rejected. Source and pairing keys remain separately available for provenance. The wrapper bypasses each base dataset's single-view transform so partners cannot receive unrelated random crops/flips.

The existing notebook retains raw-label support with default labels_are_standardized=False. Use the following integration for paired dataset wrappers when training is authorized later:

```python
# clean, compressed, labels = a batch from PairedFaceDataset
# train_step(clean, compressed, labels, sources=paired_dataset.source,
#            labels_are_standardized=True)
```

standardize_training_labels implements this explicit contract; it never guesses whether inversion already happened. Both labels and compression domains remain binary.

### Splitting and reproducibility

`create_video_level_splits(video_ids, train_ratio=.70, val_ratio=.15, seed=42)` deduplicates, sorts before local-RNG shuffling and never mutates input IDs. Ratios must be positive with sum below one. For at least three unique groups, every split is nonempty. One group goes to train only; two groups go to train/test with empty val. Empty input is rejected. These small-set outcomes must not be treated as valid three-way evaluation datasets.

`group_ffpp_sources` and `create_ffpp_splits` use connected components of original numeric source IDs. 000.mp4, 003.mp4, 000_003.mp4 and 003_000.mp4 stay together, as do compression/method variants and image frames beneath the same video directory. Ambiguous frame layouts are rejected; provide canonical video IDs explicitly. `validate_source_disjoint_splits` rejects any cross-split source overlap.

Supply official_splits={"train": ..., "val": ..., "test": ...} with canonical IDs or official source pairs to use official assignments. Missing sources, related videos crossing boundaries and overlapping definitions raise errors. Without supplied definitions, the deterministic custom grouping is not claimed to reproduce official benchmarks. Dense source graphs may collapse into one component and leave evaluation splits empty; add independent source groups rather than splitting related frames.

`seed_everything(42)` explicitly seeds Python, NumPy and CPU PyTorch and returns a DataLoader generator. `seed_worker` is a top-level Windows-spawn-compatible initializer that seeds Python/NumPy and each dataset's Albumentations pipelines from the PyTorch worker seed. For example:

```python
from torch.utils.data import DataLoader
from src.data.datasets import seed_everything, seed_worker
# loader = DataLoader(dataset, batch_size=8, num_workers=2,
#                     worker_init_fn=seed_worker, generator=seed_everything(42))
```

No module import resets global random seeds. Custom user transforms sent to Windows workers must also be picklable.

### Phase 3 verification environments

Local inference remains in .venv with opencv-contrib-python and without Albumentations/timm/torchvision. The separate ignored .localenv contains matched CPU torch 2.7.1 + torchvision 0.22.1, timm 1.0.15, Albumentations 2.0.8, opencv-python-headless 4.11.0.86, NumPy 1.26.4, pytest and Pillow. Its Hugging Face dependency follows the repository's >=0.27,<2 range. Only the CPU test subset of training dependencies was installed; no dataset loader/download is needed for the synthetic tests. Kaggle continues to use its separately validated CUDA-enabled environment.

```powershell
.venv\Scripts\python.exe -m pytest tests/test_phase2_db_integrity.py tests/test_phase3_data.py -v
.venv\Scripts\python.exe -m pytest tests/test_local.py -v
.localenv\Scripts\python.exe -m pytest tests/test_phase3_data.py tests/test_labels.py tests/test_train.py -v
```

Only genuinely training-specific cases skip in .venv when Albumentations is absent; all run in .localenv. Existing synthetic model-gradient tests use CPU random tensors and do not fit a dataset or download pretrained weights. See PHASE3_REPORT.md for actual results and limitations. Phase 3 does not initiate real preprocessing jobs, dataset downloads, model fitting or Phase 4.
