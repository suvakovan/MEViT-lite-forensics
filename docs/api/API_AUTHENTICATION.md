# API Authentication & Key Management

Use the **`X-API-Key`** HTTP header (query-parameter keys are rejected).

1. **Method 1 — Environment Secret (`CFN_API_KEY`):** Constant-time verification (`hmac.compare_digest`), designed for future Hugging Face Spaces Secrets.
2. **Method 2 — Local SQLite Keys (`data/api_keys.db`):** Keys use format `cfn_live_<urlsafe32>`; only the **14-character prefix** and **SHA-256 hash** are stored. Raw keys are displayed **once** at creation time. Supports expiration, revocation, rotation, daily quotas, and per-minute limits.

Missing, invalid, revoked, or expired keys return **HTTP 401** with a consistent safe error envelope:
```json
{
  "success": false,
  "error": { "code": "UNAUTHORIZED", "message": "A valid API key is required." }
}
```
