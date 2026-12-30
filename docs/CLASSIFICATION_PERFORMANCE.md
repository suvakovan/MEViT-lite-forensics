# Image Classification Performance (FF++ Validation & AI Subset)

**Provenance:** `REPORTED_EXTERNAL` (owner-supplied Kaggle Cells 51–60; pre-extracted validation crops, NOT independent held-out test set). All metrics in percent (%).

## Overall FF++ Validation (`n = 3,518`; `704` real, `2,814` fake)

| Mode | Thr | Acc | Bal Acc | Prec | Rec | F1 | ROC-AUC | AP | Spec | FPR | FNR | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-Pass | 0.88 | 71.5463 | 71.9358 | 91.2233 | 71.2864 | 80.0319 | 79.7789 | 93.6529 | 72.5852 | 27.4148 | 28.7136 | 511 | 193 | 808 | 2006 |
| Flip-TTA | 0.74 | 73.1381 | 72.9309 | 91.4412 | 73.2765 | 81.3573 | 80.7395 | 94.0954 | 72.5852 | 27.4148 | 26.7235 | 511 | 193 | 752 | 2062 |

## Compression Robustness (`c23` HQ vs `c40` LQ; `n = 1,759` each)

| Mode & Subset | Acc | Bal Acc | Prec | Rec | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-Pass `c23` | 81.4099 | 77.7286 | 92.1875 | 83.8664 | 87.8303 | 85.7837 |
| Single-Pass `c40` | 61.6828 | 66.1430 | 89.8803 | 58.7065 | 71.0232 | 73.1850 |
| Flip-TTA `c23` | 82.4332 | 78.3683 | 92.2958 | 85.1457 | 88.5767 | 86.8783 |
| Flip-TTA `c40` | 63.8431 | 67.4934 | 90.2821 | 61.4072 | 73.0964 | 74.2158 |

## AI-Generated Validation Subset (Positive-Only)
- `FLUX1_dev`: **`105 / 105`** detected (both modes).
- `SDXL`: **`72 / 72`** detected (both modes).
- Combined: **`177 / 177`** (`100%` recall, `0` false negatives).
- Because this subset contains only generated images (no matched real negatives), ROC-AUC, specificity, and overall accuracy are intentionally omitted. Do not extrapolate to `FLUX1_pro` or unseen generators.
