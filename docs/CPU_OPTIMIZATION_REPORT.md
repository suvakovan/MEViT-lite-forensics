# CPU Optimization Report (Phases 12A–12F)

**Host CPU (`LOCALLY_REPRODUCED`):** `13th Gen Intel(R) Core(TM) i5-13450HX` (10 cores / 16 logical, `15.69 GiB` RAM)  
**Target CPU:** `Intel Core i5-1135G7` (4 cores / 8 logical) — **`PENDING` (not yet tested)**

## Phase 12A Historical Baseline (`intra=4`, `inter=1`)
- Engine initialization: `843.12 ms`
- Single-pass image mean: `37.92 ms`
- Flip-TTA image mean: `59.64 ms`
- Sequential 8-frame video single-pass mean: `329.88 ms`
- Sequential 8-frame video Flip-TTA mean: `645.47 ms`
- Peak process memory: `284.06 MiB`

## Phase 12B ONNX Runtime Configuration Sweep
- Inspected ORT `1.21.1` defaults: `ORT_ENABLE_ALL`, `ORT_SEQUENTIAL`, `enable_mem_pattern=True`, `enable_cpu_mem_arena=True` were **already defaults**.
- Lowering graph optimization (`ORT_ENABLE_EXTENDED`, `ORT_ENABLE_BASIC`, `ORT_DISABLE_ALL`) caused **2.3×–3.2× slowdowns** and **fidelity failures** (`max_logit_abs_err = 0.0155–0.0217`).
- Disabling arena + pattern regressed latency by up to `-27.47%`; disabling spinning regressed up to `-22.12%`.
- Stage C (3 alternating rounds) winner on `i5-13450HX`: **`t8_baseline_default`** — **`1.2028×` median speedup (`16.86%` latency reduction)** vs `t4_baseline_default`, exact `0.0` fidelity error, zero scenario regressions.
- Universal default remained conservative (`min(4, max(1, (cpu_count or 4) // 2))`) with user-selectable profiles in `src/runtime/cpu_profiles.py`.

## Phase 12C Cross-Frame Video Batching (Rejected)
- Evaluated `microbatch2`, `microbatch4`, and `full_batch8` vs `sequential`.
- **All 6 batch/TTA pairs failed strict numerical fidelity** (worst `high_contrast_8`: `max_logit_abs_err = 0.1498`, `max_prob_abs_err = 0.01934`) due to shared per-batch dynamic activation quantization in Transformer layers.
- CNN `feat_map` stayed bit-exact (`0.0`).
- Flip-TTA `full_batch8` (`B=16`) ran **slower** (`441.07 ms` vs `284.62 ms`, `0.645×`) and consumed **2.6× more RAM** (`786.1 MiB` vs `298.5 MiB`).
- **Decision:** Keep sequential `predict_video_crops()`.

## Phase 12D Desktop Resource Reuse
- `EngineResourceManager` (single-slot atomic swap) + `FaceCropperManager` (synchronized per-backend reuse): cold Haar init `1,907.76 ms` → warm reuse `2.25 ms` / `2.85 ms`.
- Collapsible monotonic (`time.perf_counter_ns()`) telemetry without SQLite storage or network transmission.
