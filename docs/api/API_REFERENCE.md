# API Reference (`v1.0.0`)

| Method | Path | Auth | Purpose |
| --- | --- | :---: | --- |
| `GET` | `/` | Public | Redirects to offline `/docs` |
| `GET` | `/v1/health` | Public | API & model readiness status |
| `GET` | `/v1/model` | `X-API-Key` | Model architecture, formats, frozen thresholds |
| `GET` | `/v1/usage` | `X-API-Key` | Authenticated key's own aggregate usage only |
| `POST` | `/v1/analyze` | `X-API-Key` | Analyze JPG/JPEG/PNG/WEBP/MP4 (`mode=fast\|balanced\|conservative`) |
| `POST` | `/v1/analyze/evidence` | `X-API-Key` | Analysis + base64 PNG crop, Spatial Activation Heatmap, ELA Q90 |
| `POST` | `/v1/analyze/report` | `X-API-Key` | Single-page A4 ReportLab PDF (`application/pdf`) |

## Detection Modes & Frozen Thresholds
- **Image:** `fast` (`0.88` SP), `balanced` (`0.74` Flip-TTA, default), `conservative` (**HTTP 422 unsupported** — no calibrated low-FPR image threshold).
- **Video (MP4, sequential 8-frame sampling):** `fast` (`0.48` SP), `balanced` (`0.58` Flip-TTA, default), `conservative` (`0.79` Flip-TTA low-FPR).
- `NO_FACE` returns `fake_probability: null` and never maps to `REAL`.
