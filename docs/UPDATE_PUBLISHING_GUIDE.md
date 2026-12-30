# Future Update Publishing & Signing Guide (Manual Procedure)

**Do NOT generate production keys or deploy until all Phase 11D/11E release blockers are cleared.**

1. **Generate an offline Ed25519 key pair** outside the repository (e.g., encrypted offline storage/HSM). **Never commit the private key.**
2. **Provision the public key** into `TRUSTED_ED25519_PUBLIC_KEY_B64` in `src/updates/config.py` and flip `enabled=True` only in an explicitly approved release build.
3. **Generate candidate manifest** (verifies installer size, SHA-256, and required approvals):
   ```powershell
   python scripts\generate_update_manifest.py --metadata distribution\release_metadata.json --installer dist\installer\ConvFormer-Nano-Setup-vX.Y.Z-x64.exe --download-url https://... --release-notes-url https://... --for-production --out candidate.json
   ```
4. **Sign externally** (private key stays outside repo):
   ```powershell
   python scripts\sign_update_manifest.py --manifest candidate.json --private-key C:\secure\ed25519_private.pem --out latest.json
   ```
5. **Verify offline**:
   ```powershell
   python scripts\verify_update_manifest.py --envelope latest.json --public-key C:\secure\ed25519_public.pem
   ```
6. **Manually publish** `latest.json` to the separately approved Cloudflare website endpoint (`https://cnf-docs.convformer.workers.dev/updates/latest.json`).

> **Important:** Ed25519 manifest signing authenticates release metadata only — it does **not** make an unsigned Windows installer Authenticode-signed.
