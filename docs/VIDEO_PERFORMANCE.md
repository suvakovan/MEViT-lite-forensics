# Video Classification Performance (FF++ Validation Groups)

**Provenance:** `REPORTED_EXTERNAL` (owner-supplied Kaggle Cells 51–60). Uses **pre-extracted FF++ validation crops** grouped by `(split, compression, manipulation_method, video_id)` with arithmetic mean frame probability aggregation. Raw MP4 end-to-end acceptance is a separate test.

- Total video groups per mode: **`440`** (`220` c23, `220` c40; `88` real, `352` fake).
- Frame coverage: `438` groups with `8` frames, `2` groups with `7` frames (`mean = 7.9955`).
- Current engine parity: `0.0` max video probability/metric diff, `0` evidence-frame or verdict disagreements.

## Overall Video Operating Points (%)

| Mode (App Label) | Thr | Acc | Bal Acc | Prec | Rec | F1 | ROC-AUC | AP | Spec | FPR | FNR | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast (Single-Pass) | 0.48 | 83.4091 | 76.4205 | 90.9091 | 88.0682 | 89.4661 | 84.9335 | 95.5627 | 64.7727 | 35.2273 | 11.9318 | 57 | 31 | 42 | 310 |
| Balanced (Flip-TTA) | 0.58 | 79.7727 | 76.7045 | 92.0128 | 81.8182 | 86.6165 | 85.4371 | 95.7686 | 71.5909 | 28.4091 | 18.1818 | 63 | 25 | 64 | 288 |
| Conservative (Low-FPR) | 0.79 | 67.0455 | 73.8636 | 94.4206 | 62.5000 | 75.2137 | 85.4371 | 95.7686 | 85.2273 | 14.7727 | 37.5000 | 75 | 13 | 132 | 220 |

## By Compression (`c23` vs `c40`)

| Mode & Subset | Acc | Bal Acc | Prec | Rec | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-Pass `c23` | 88.1818 | — | — | — | 92.7374 | 91.1286 |
| Single-Pass `c40` | 78.6364 | — | — | — | 85.9701 | 79.0160 |
| Flip-TTA `c23` | 86.3636 | 79.5455 | 91.9540 | 90.9091 | 91.4286 | 91.4256 |
| Flip-TTA `c40` | 73.1818 | 73.8636 | 92.0863 | 72.7273 | 81.2698 | 80.0878 |

**Low-FPR Trade-Off:** At threshold `0.79`, `c40` video recall drops to **`44.3182%`** — reducing false positives substantially increases missed manipulations on heavily compressed video.
