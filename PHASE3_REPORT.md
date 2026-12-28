# Phase 3 completion report

## 1. Existing implementations inspected

Confirmed the existing main checkout at baseline 23170ac. Audited face_crop.py, augmentations.py, media.py, labels.py, compact_mevit.py, srm_layer.py, losses.py, quantize_onnx.py, integrity.py, streamlit_app.py, notebooks 01/02, both requirements files and all requested Phase 2/local/training/label tests. Earlier uncommitted Phase 1/2 work was preserved.

The model performs ImageNet normalization internally and the SRM branch scales [0,1] RGB to intensity units. The existing external contract is therefore float32 RGB NCHW [0,1], without external ImageNet normalization. Labels are binary, and CORAL domains are clean=0/compressed=1. Missing work included detector fallback/lifecycle management, pure-NumPy input APIs, reusable file sampling, picklable augmentation, dataset wrappers and source-safe splitting. The former paired-view nested closure was unsuitable for Windows worker serialization; the notebook's raw-label inversion needed an explicit standardized-label path.

## 2. Files created

- src/data/validation.py
- src/data/datasets.py
- tests/test_phase3_data.py
- PHASE3_REPORT.md

A separate ignored .localenv CPU test environment was created. No environment packages were added to the Git index.

## 3. Files modified in Phase 3

- src/data/face_crop.py: reusable cropper/backends and shared bbox calculation with legacy adapters.
- src/data/augmentations.py: pure NumPy APIs, lazy training imports, augmentation factories and picklable paired transform.
- src/data/media.py: lazy PyAV import plus local-file MP4 sampling; original upload processing retained.
- app/streamlit_app.py: predictor delegates numerical input preparation to the shared NumPy helpers.
- notebooks/02_train_compact_mevit.ipynb: backward-compatible explicit labels_are_standardized flag.
- README.md: Phase 3 APIs, mappings, splitting, environment and integration documentation.

Existing requirements, ignore rules, locked schema and Phase 2 modules required no Phase 3 edits. Other modifications shown in git status predate Phase 3.

## 4. Existing functionality preserved

bounds(), detector(), functional crop_face(rgb, engine), frames(), transforms(), training_views(), label conversion and local storage/report workflows remain usable. bounds retains outward floor/ceil rounding and None on invalid detections. Functional crop_face still returns a crop or None and accepts native MediaPipe engines as well as FaceCropper. The adapter detector exposes process, close and context-manager usage through the reusable cropper.

No model architecture, SRM filters, loss equation, dataset label authority, export contract or database schema was changed. Raw uploaded bytes are still hashed before decoding. No existing regression test was weakened or modified during Phase 3.

## 5. Face detection backend implementation

Auto tries MediaPipe FaceDetection(model_selection=1, min_detection_confidence=.5) once at initialization, falling back to the bundled OpenCV frontal-face Haar cascade on initialization failure. Explicit mediapipe and haar modes are supported. A normal no-face result does not switch backends. Haar load failure or failure of both backends raises an actionable error rather than returning a no-face verdict. The backend and fallback exception type are exposed for reproducibility. Native resources close with close()/context-manager usage; detectors should be owned by their process.

The largest valid face wins, with confidence breaking area ties. Crops are contiguous uint8 RGB and use INTER_AREA when downscaling and INTER_CUBIC when upscaling. Haar confidence is None because no calibrated confidence is available. No-face results use the requested 0.0 sentinel. Actual RGB versus BGR order cannot be inferred from an arbitrary array; shape/dtype are validated and RGB order remains a documented caller contract. Detector weights are packaged locally; no downloads are implemented.

## 6. Bounding-box expansion examples

| Image dimensions | Detection XYXY | Expanded/clamped XYXY |
|---|---|---|
| 200 x 200 | (50,50,150,150) | (35,35,165,165) |
| 100 x 100 | (0,0,20,20) | (0,0,23,23) |
| 100 x 100 | (80,80,100,100) | (77,77,100,100) |
| 100 x 100 | (-10,10,10,30) | (0,7,13,33) |
| 200 x 80 | (100,20,140,60) | (94,14,146,66) |

Expansion uses a centered square with side 1.3*max(w,h), int(round()) boundaries and clamping. Invalid dimensions/scales/boxes raise errors, and entirely out-of-image detections are rejected before expansion so nearby unrelated pixels do not become a manufactured face.

## 7. ONNX input shape and numerical range

preprocess_for_onnx returns contiguous float32 (1,3,224,224); preprocess_tta_pair_for_onnx returns (2,3,224,224), original then exact horizontal flip. Input must be uint8 RGB (224,224,3). Values are divided by 255: black=0, white=1, gray128 approximately .5019608. No external mean/std normalization is applied. Validation-to-NumPy parity passed with absolute tolerance 1e-7. ImageNet constants remain available for documentation only.

The CPU preprocessing modules import neither torch nor Albumentations. A subprocess test actively rejects those imports and checks Python/NumPy RNG state is unchanged on import. File-based video sampling uses local MP4 paths only, rejects remote UNC paths, uniformly samples unique chronological indices and converts BGR to contiguous RGB. Invalid/missing FPS gives None timestamps; failed decoding is explicit and VideoCapture releases in finally. The existing in-memory PyAV restrictions remain separate from unrestricted-size authorized training-file sampling.

## 8. Training augmentation configuration

Resize to 224; JPEG Q40-95 p=.6; Gaussian kernels 3-5 or motion blur kernel 3 p=.25; downscale .5-.85 p=.25; horizontal flip p=.5; color jitter brightness=.15/contrast=.15/saturation=.1/hue=.02 p=.3; ToFloat(255); ToTensorV2. Validation uses only resize/float/tensor. Fixed JPEG stress transforms use p=1 at QF100/80/60/40. QF100 is recompressed JPEG; an untouched validation baseline remains available.

Seeded Compose instances advance across samples and reproduce the same sequences across runs. The module-level PairedTrainingViews class is picklable. Synthetic clean/JPEG partners share spatial/photometric transforms before guaranteed JPEG. Actual compressed partners share transform parameters and are not recompressed. Real paired datasets require matching (canonical_video_id, frame_index), label and domain correspondence. Windows spawned DataLoader workers and paired-transform pickling were exercised successfully.

## 9. Dataset label mapping

| Source | Incoming mapping | Standardized mapping |
|---|---|---|
| prithivMLmods/Deepfake-vs-Real | Fake=0, Real=1 | FAKE=1, REAL=0, exactly one labels.py conversion |
| FaceForensics++ | original=0, manipulated=1 | unchanged |
| AI-generated face records | FAKE=1 | unchanged; source metadata is separate |

HFDeepfakeDataset accepts an already loaded split and loads one image row at a time; no constructor downloads a dataset. PIL RGB/grayscale/RGBA and appropriate uint8 arrays are supported. FFPPFrameDataset loads path records lazily and never inverts FF++ labels. Both default to deterministic validation transforms and return a float32 CHW tensor, float label and binary domain. AI-generated source records enforce label 1.

Dataset wrapper outputs require labels_are_standardized=True when passed into the notebook train_step. Existing raw-label callers retain default False. standardize_training_labels validates the explicit choice and never guesses whether labels were converted. Notebook setup/training cells were syntax-checked and inspected, not executed; pretrained weights were not downloaded.

## 10. Compression domain mapping

| Training view | domain_id |
|---|---|
| Source/original/c23 view | 0 |
| JPEG/c40 partner | 1 |

A domain-0 view is not proof that the original image was compression-free. Source identity such as ai_generated is not a third domain or class. PairedFaceDataset returns clean/compressed tensors and the standardized label, compatible with the existing train_step's binary-domain construction and locked MEViTLoss.

## 11. Video-level leakage prevention

create_video_level_splits deduplicates, sorts unique IDs, uses random.Random(seed) and does not modify caller input. Invalid ratios and empty inputs are rejected. With at least three groups all splits are nonempty. One group is train only; two groups are train/test with empty validation. These outcomes are explicit and cannot support a normal three-way evaluation.

FF++ grouping uses connected components of original source IDs: originals, reverse swaps, methods, compression variants and frames under the corresponding video directory stay together. A cross-split source validator detects overlap. Supplied official definitions are used directly and checked for missing or crossing sources. The fallback custom 70/15/15 group split is not claimed to reproduce official benchmark definitions. Dense connected graphs can collapse into one group; independent sources are needed to form valid held-out splits rather than breaking leakage protection. No actual dataset split or preprocessing job was run.

## 12. Tests passed

All 78 Phase 3 test cases passed in the separate CPU training-compatible environment. The final exact training-compatibility command executed was:

```powershell
.localenv\Scripts\python.exe -m pytest tests/test_phase3_data.py tests/test_labels.py tests/test_train.py -v
```

Result: **85 passed, 0 failed, 0 skipped** (78 Phase 3 + 2 existing label + 5 existing training tests). GPU visibility was disabled, the Hugging Face hub was placed offline and CPU thread counts were bounded. Existing model tests use random CPU tensors, including a synthetic gradient check, without fitting a dataset or taking an optimizer training step.

The dedicated local Phase 2/3 command was also executed; its initial result was 139 passed/18 skipped. After adding the missing-FPS/UNC safety case, the final guarded local run covered Phase 2, Phase 3 and the existing local regression suite together: **149 passed, 18 skipped, 0 failed**. Its breakdown is 80 Phase 2 + 60 CPU-only Phase 3 + 9 existing local tests passing.

## 13. Tests failed

**Zero failures remain.** Both environments' executed suites passed. No required failure was hidden with a skip marker.

## 14. Tests skipped and reasons

Exactly **18 training-specific cases skipped in .venv**, because Albumentations is intentionally absent from the inference environment. These cover training transforms, JPEG stress, paired augmentation, dataset wrappers and worker seeding. All 18 executed and passed in .localenv; no Phase 3 category remains untested for dependency reasons. There were zero skips in the separate training-compatible environment.

## 15. Regression and safety checks

The dedicated existing local regression command passed **9 tests, 0 failures**, with two upstream protobuf deprecation warnings concerning future Python 3.14 compatibility. Those same nine passed in the final guarded run. Existing label tests (2) and training tests (5) also passed. Phase 2 retained all 80 passing cases.

The final local test run wrapped sqlite3.connect to reject any database connection under the actual project data/ or outputs/ directories. No forbidden connection was attempted. Before/after content hashes, sizes and modification times matched for all application database/output files. No existing record or user artifact was modified or deleted by tests.

Syntax checks cover all new/modified Python modules and notebook code cells. Git diff confirms models, loss equations, labels.py and schema.sql remain unchanged. No tests or notebooks download datasets; no external network logic was introduced into inference. The inference preprocessing helpers remained usable with torch/Albumentations imports actively blocked.

## 16. Dependency compatibility findings

Inference .venv retains torch 2.7.1+cpu and opencv-contrib-python, without Albumentations/timm/torchvision. Separate ignored .localenv uses torch 2.7.1+cpu, torchvision 0.22.1+cpu, timm 1.0.15, Albumentations 2.0.8, opencv-python-headless 4.11.0.86, NumPy 1.26.4 and Pillow 12.3.0. Hugging Face hub follows the repository's >=0.27,<2 constraint. The CPU test subset was installed, not the full dataset-loading training environment.

pip check reports no broken requirements in either environment. Each has exactly one OpenCV distribution, and both PyTorch builds report no CUDA build. Package installation required approved network access after the sandbox blocked it; this was development setup, not inference/data transfer. No inference environment training packages were installed. Kaggle CUDA compatibility remains a later environment-specific preflight, with its preinstalled compatible CUDA pair preserved as documented in Phase 1.

## 17. Remaining issues or blockers

No Phase 3 blocker remains. Haar has limited frontal-face coverage and no calibrated confidence; no detector accuracy or real-video performance is claimed. RGB/BGR cannot be inferred from pixels. Custom source graphs may not yield three usable splits, and official assignments require caller-supplied definitions. File sampling depends on locally available OpenCV MP4 decoding. Actual large datasets, pretrained model runs, benchmarks, trained artifact validation and Kaggle execution were not performed. Protobuf's two regression warnings are nonblocking on target Python 3.12.

## 18. Completion status

**Phase 3 complete. GPU hours consumed: zero.** No Hugging Face/FaceForensics++/AI-face datasets or model weights were downloaded. No real dataset preprocessing, training, evaluation or Phase 4 work was started. No model/loss/schema redesign, multiclass behavior, cloud inference, commits or pushes were introduced.

## Public API reference

### src/data/face_crop.py

```python
expand_and_clamp_bbox(x1: int, y1: int, x2: int, y2: int, img_w: int, img_h: int, scale: float=1.3)
bounds(width, height, box)
FaceCropper.__init__(self, model_selection=1, min_detection_confidence=0.5, backend='auto')
FaceCropper.process(self, rgb_image)
FaceCropper.crop_face(self, rgb_image: np.ndarray, scale: float=1.3, out_size: int=224)
FaceCropper.close(self)
detector()
crop_face(rgb, engine)
```

### src/data/augmentations.py

```python
preprocess_for_onnx(crop_rgb_224: np.ndarray, flip: bool=False)
preprocess_tta_pair_for_onnx(crop_rgb_224: np.ndarray)
get_train_transforms(img_size: int=224, seed: int=42)
get_val_transforms(img_size: int=224)
get_jpeg_stress_transform(quality: int, img_size: int=224)
transforms(training=False)
PairedTrainingViews.__init__(self, seed=42, img_size=224)
training_views(seed=42)
```

### src/data/media.py

```python
frames(raw, video)
sample_video_frames(video_path: str, num_frames: int=8)
```

### src/data/validation.py

```python
positive_int(value, name)
validate_rgb_uint8(image, shape=None)
binary_value(value, name='label')
```

### src/data/datasets.py

```python
create_video_level_splits(video_ids: list[str], train_ratio: float=0.7, val_ratio: float=0.15, seed: int=42)
ffpp_source_ids(video_id: str)
group_ffpp_sources(video_ids)
validate_source_disjoint_splits(splits)
create_ffpp_splits(video_ids, train_ratio=0.7, val_ratio=0.15, seed=42, official_splits=None)
remap_hf_deepfake_label(raw_label: int)
standardize_training_labels(labels, *, sources, labels_are_standardized=False)
HFDeepfakeDataset.__init__(self, split, transform=None, image_column='image', label_column='label')
FFPPFrameDataset.__init__(self, records, transform=None, source=FFPP)
PairedFaceDataset.__init__(self, dataset, compressed_dataset=None, pair_ids=None, compressed_pair_ids=None, transform=None)
seed_everything(seed=42)
seed_worker(worker_id)
```
