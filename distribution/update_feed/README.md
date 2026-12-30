# Update Feed Specification (`distribution/update_feed/`)

**Status: Example only — NOT deployed, NOT signed, NOT enabled in production.**

- `latest.example.json` — unsigned development example for `ConvFormer-Nano v1.0.0`.
- `manifest.schema.json` — JSON Schema documenting field types and production requirements.
- Proposed future endpoint (requires separate website approval):
  `https://cnf-docs.convformer.workers.dev/updates/latest.json`

Production clients require an authenticated **Ed25519 signed envelope** (`envelope_version: 1`, `algorithm: "Ed25519"`, `payload_b64`, `signature_b64`) verified against a trusted pinned public key.
