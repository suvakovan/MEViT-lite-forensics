# API Security Model

- **Loopback-only binding:** Inference API `127.0.0.1:8000`, Developer Console `127.0.0.1:8001`.
- **Route isolation:** Zero key-management endpoints mounted on the inference API.
- **Developer Console protection:** HttpOnly + `SameSite=Strict` session cookie, `X-CSRF-Token` on all mutating routes, `Host`/`Origin` loopback enforcement, zero `localStorage` secret persistence.
- **Rate & resource limits:** Default `10 req/min/key`, `100 req/day/key`, `1` concurrent inference, queue depth `4`, `25 MiB` streaming body limit, `30 s` video duration limit, decompression-bomb protection (`25 MP`), magic-byte + Content-Type checks.
- **Data minimization:** Zero uploaded media, EXIF, filenames, raw keys, or individual verdicts persisted in `api_keys.db`. `data/local_outputs.db` is never touched.
- **Security headers:** `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`. Restrictive non-wildcard CORS.
