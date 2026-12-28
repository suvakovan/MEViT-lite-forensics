# Phase 4 CPU verification

## Architecture audit and compatibility

Reviewed the existing filter, model, loss, augmentation, dataset, label, export, Grad-CAM, tail reconstruction and Streamlit paths, notebooks 02 and 03, both requirements files and the requested regression suites. The starter already transferred ownership of the EfficientNet head to the tail, normalized RGB internally, applied SRM in pixel units and returned the final block activation. Its transformer dimensions were hardcoded. It lacked RGB-only construction, explicit output selection, parameter reporting, reusable loss modules and bounded similarity computation.

Created tests/test_phase4_models.py and this report. Extended src/models/srm_layer.py, src/models/compact_mevit.py, src/training/losses.py and tests/smoke_export.py. Earlier working tree changes are included in the repository's overall git diff. The notebook, exporter, Grad-CAM tail loader and inference app retain their existing entry points.

Both EfficientNet backbones use timm with pretrained=False by default. Explicit pretrained=True delegates weight loading to timm and propagates failures. The original positional and backbone= calls and the new backbone_name= option work. Default B4 and B2 models accepted HEAD state dictionaries strictly and returned bit-identical evaluation logits and maps on the same synthetic input. The check used randomly initialized baseline modules. RGB-only checkpoints need matching use_srm=False construction.

## Observed tensors and counts

| Tensor | B4 | B2 |
|---|---|---|
| Phase 3 float32 RGB input | B x 3 x 224 x 224 | B x 3 x 224 x 224 |
| rgb.blocks[-1] | B x 448 x 7 x 7 | B x 352 x 7 x 7 |
| RGB head | B x 1792 x 7 x 7 | B x 1408 x 7 x 7 |
| Noise | B x 128 x 7 x 7 | B x 128 x 7 x 7 |
| Concatenated | B x 1920 x 7 x 7 | B x 1536 x 7 x 7 |
| Projected | B x 512 x 7 x 7 | B x 512 x 7 x 7 |
| Patch tokens | B x 49 x 512 | B x 49 x 512 |
| CLS | B x 512 | B x 512 |
| Binary logit | B x 1 | B x 1 |

Six pre-LayerNorm transformer blocks use eight heads, 4x GELU MLPs and 0.1 dropout. Each consumes 49 patch positions and one CLS position. The linear head produces a raw logit. Default training returns logit, patch tokens and CLS. Evaluation and explicit return_all=False return logit and feat_map. return_all=True exposes all four tensors as a dictionary.

| Parameter group | B4 + SRM | B4 RGB | B2 + SRM | B2 RGB |
|---|---:|---:|---:|---:|
| Backbone | 16,742,216 | 16,742,216 | 7,202,562 | 7,202,562 |
| RGB head | 806,400 | 806,400 | 498,432 | 498,432 |
| Noise CNN | 93,472 | 0 | 93,472 | 0 |
| Fusion | 4,179,584 | 4,097,664 | 3,933,824 | 3,851,904 |
| Encoder including final norm | 18,915,328 | 18,915,328 | 18,915,328 | 18,915,328 |
| Head | 512 | 512 | 512 | 512 |
| CLS | 512 | 512 | 512 | 512 |
| Position | 25,600 | 25,600 | 25,600 | 25,600 |
| Total trainable | 40,763,624 | 40,588,232 | 30,670,242 | 30,494,850 |

All four configurations have zero frozen parameters. The 75 fixed SRM coefficients are a persistent buffer. RGB-only construction omits the noise branch and removes 128 fusion channels. count_parameters reports total, trainable, frozen and total_millions. parameter_breakdown reports each component separately.

## Filters, loss math and gradients

The three float32 filters have shape [3,1,5,5], divisors 4/12/2 and zero sums within 1e-6. Tests checked the full kernels, a one-intensity impulse, constant and random fields, reflection boundaries, clipping to [-3,3], and immutability across an isolated synthetic SGD step. The learned 3 to 32 to 64 to 128 branch produces 7x7 features.

PatchDistanceLoss uses normalized float32 embeddings with epsilon 1e-8. The off-diagonal sum equals the squared norm of the summed real vectors minus their individual squared norms. Division by N(N-1) excludes self-pairs. The real/fake term averages positive cosines with a zero cutoff. Optional chunk_size checkpoints row blocks to recompute hinge masks during backward. Explicit pairwise values and gradients matched. Both classes are mandatory.

DomainAlignmentLoss centers each group, divides each scatter matrix by N-1, and computes the squared covariance difference averaged over all D squared entries and divided by four. A direct torch.cov reference and equal/different covariance examples passed. Both binary compression domains need at least two samples. The existing notebook produces paired batches.

CompositeMEViTLoss returns differentiable BCEWithLogits + 0.5 PDL + 0.5 DAL and detached float metrics bce, pdl, dal, total. MEViTLoss retains its scalar API. These are project binary adaptations. Tests verified coefficients, bad shapes, devices, binary values, nonfinite inputs and outputs, zero embeddings and gradient flow through the backbone, noise stem, transformer, classifier and final block activation.

Sensitive reductions run in FP32 with autocast disabled. CPU BF16 autocast and synthetic FP16 input gradients passed. CUDA FP16, GradScaler and dual-T4 execution await hardware verification.

## Verification

Windows Python 3.12 CPU .localenv, CUDA hidden, offline model construction and synthetic inputs. Added ONNX 1.17.0, ONNX Runtime 1.21.1 and scikit-learn to the training-compatible environment. Windows blocked a native extension in scikit-learn 1.10.0. The compatible 1.5.2 release passed the export gate and pip check.

- Phase 4 model tests passed all 46 cases.
- Existing train, label and gate tests passed all 8 cases.
- Phase 3 passed all 78 cases.
- Combined unique result across those suites was 132 passed, 0 failed, 0 skipped.
- Python compilation, Git whitespace checks and a credential-pattern scan passed. Git status and diff statistics were inspected.
- The temporary random-weight export smoke test passed both backbones at batches 1 and 2. It checked opset 17, dynamic batch, rgb input, logit and feat_map outputs, frozen kernels feeding a convolution, FP32 parity, finite INT8 results and the reconstructed differentiable Grad-CAM tail. Minimum observed gradient cosine was 0.99989 for B4 and 0.99993 for B2. Export emitted Slice constant-folding warnings and an ONNX Runtime quantization preprocessing recommendation.
- The production model and checkpoint directories contained only placeholders after verification. Smoke outputs lived in a temporary directory. The validation receipt gate remains reserved for held-out data.

Phase 4 complete. The tests measured random-weight compatibility. Trained-model performance and GPU mixed precision remain unmeasured. Zero GPU hours consumed. Work stopped at Phase 4.
