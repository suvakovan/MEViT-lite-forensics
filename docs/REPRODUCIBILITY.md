# Reproducibility Guide

## Artifact Checksums (Phase 8 Deployment & Research Archives)

| Archive | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `MEViT_Phase8_Deployment.zip` | `118,072,940` | `9077f07f1fd183cb8aa289462d10f71d03d36bbb97eb2021d21ce68aa6d6ccd2` |
| `MEViT_Phase8_Research_Reports.zip` | `525,143` | `1c6e582c9ce871687a9b007fbe0c5f15b71fa2c905ad732a37cf022969b90c05` |

## Deployment Bundle (`checkpoints/onnx/`)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `mevit_int8.onnx` | `106,451,222` | `49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240` |
| `gradcam_tail.pt.gz` | `19,561,438` | `a3c644a5ab79889b3adc6170cb338510325273dceee8d2249d2e0520aa6d0d70` |
| `calibrated_threshold.json` | `5,735` | `f4c88b7c3b3e020031f8e50ba9b66e3c759aaf6a937e380abde9330122d60aff` |
| `model_bundle_meta.json` | `3,443` | `4bae2fb994d5db84245b917a3b1b1c57679aa8c29626d163ca1a4b000f59895e` |
| `validated.json` | `1,562` | `73b560a5e6c370456d0dc0d45a3d7b1780ce1f142b71a4631cd7dafb6dfbc112` |

## Seeds, Policy & Runtime Settings

- Primary deterministic seed: `42`
- Active ONNX numerical policy: `phase8b_v1` (historical `original_strict` and `phase8a_v1` preserved as `FAILED`)
- ONNX opset: `17` · Input: `input_rgb` · Outputs: `logit`, `feat_map`
- Runtime: `CPUExecutionProvider`, `ORT_ENABLE_ALL`, `intra_op_num_threads=4`, `inter_op_num_threads=1`
- Note: FF++ dataset uses custom source-disjoint splits (not official full FF++ benchmark splits).
