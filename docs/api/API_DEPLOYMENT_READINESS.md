# API Deployment Readiness (Future Phase 14 — Hugging Face Spaces CPU Basic)

**Current Status:** Local-only development complete (`public_distribution_approved = false`).

## Ready for Phase 14
- `CFN_API_KEY` environment-secret authentication (constant-time, Spaces Secrets compatible).
- Separate `app/api_server.py` with **zero** management/admin routes.
- Lazy single-worker CPU inference, `CPUExecutionProvider`, bounded queue, strict streaming upload limits.
- Zero PyTorch, zero Albumentations, zero external CDN dependencies.

## Required Before Public Cloud Deployment
1. Resolve licensing review (PyAV/FFmpeg GPL codecs, FF++ dataset redistribution terms, project license).
2. Add TLS termination / reverse proxy rate limits & dedicated `CFN_API_KEY` Space Secret.
3. Build minimal CPU-only `Dockerfile` (excluding `api_manager.py` and `api_dashboard/`).
4. Run 2-vCPU benchmark (`CFN_CPU_THREADS=1` vs `2`).
