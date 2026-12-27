# Optimized MEViT | Locked binary adaptation

Binary facial media classifier for the UCEK capstone. REAL = 0, FAKE = 1, including synthetic faces. No face ends processing. No trained checkpoint is included. The starter can display the crop and integrity information before model deployment.

## 1. Local setup

Clone the repository or extract its ZIP. Install 64-bit Python 3.12 on Windows and run `start_windows.bat` from the extracted folder. The first run requires internet for package installation. Open http://127.0.0.1:8501. Subsequent launches reuse the environment. Delete the locked-ready marker inside .venv to reinstall after changing requirements. Keep this environment separate from training.

Manual Windows setup from the project root

```powershell
py -3.12 -m venv .venv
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

Pass raw labels to notebook 02. The training step calls `src/data/labels.py` exactly once before duplicating labels for the two views.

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

Pillow inspects Make, Model, Software and DateTimeOriginal. camera_exif_present means at least one of those fields is populated. metadata_stripped means none were found on a readable image. An unsupported container or failed read gets metadata_unavailable. Raw keyword matches can be incidental. Optional c2pa import is guarded. No remote requests or C2PA signature checks occur.

## Grad-CAM deployment

ONNX outputs logit and feat_map. A feature map alone cannot provide gradients. The exporter saves the downstream graph separately with the largest matching tensors removed. At startup it reconstructs those tensors from INT8 initializers. This requires CPU PyTorch and ONNX locally. Only use your own trusted artifacts. A file hash alone does not authenticate a model.

For the selected face, differentiate the signed class logit through the floating-point reconstruction at the exported final EfficientNet block. Spatially average gradients per channel, combine channels, apply ReLU and blend at 0.45. Flip mode aligns both maps. The derivative approximates quantized inference. No attention rollout is used. A zero map leaves the crop unchanged. The model verdict always uses the INT8 score.

## Development checks

Run python -m tests.smoke_export from the training environment for both backbone exports. Random-weight Linux CPU checks with Python 3.12 passed at batch sizes 1 and 2 for both models. B4 has 40,763,624 parameters and B2 has 30,670,242. The B4 INT8 file measured 41.39 MB and the compressed Grad-CAM graph 14.94 MB. This excludes installed libraries. Trained sizes may differ. Accuracy, calibration, robustness, trained-model parity, Windows offline operation and target laptop speed remain unverified. The current AUC gate checks the supplied validation set as a whole. Report separate c23 and c40 results before deployment.
