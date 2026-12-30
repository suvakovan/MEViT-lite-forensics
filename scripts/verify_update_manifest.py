"""Verify a signed Ed25519 update manifest envelope offline."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys

from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat, load_pem_public_key

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.updates.signature_verifier import verify_manifest_envelope


def _load_pubkey_b64(path_or_b64: str) -> str:
    candidate = Path(path_or_b64)
    if candidate.is_file():
        raw = candidate.read_bytes()
        if raw.lstrip().startswith(b"-----BEGIN"):
            pub = load_pem_public_key(raw)
            return base64.b64encode(pub.public_bytes(Encoding.Raw, PublicFormat.Raw)).decode("ascii")
        return raw.decode("utf-8").strip()
    return path_or_b64.strip()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--envelope", type=Path, required=True)
    p.add_argument("--public-key", required=True, help="Path to PEM/base64 public key file or raw base64 string.")
    args = p.parse_args()

    pub_b64 = _load_pubkey_b64(args.public_key)
    manifest = verify_manifest_envelope(args.envelope.read_bytes(), pub_b64)
    print(json.dumps({"verified": True, "version": manifest["version"], "platform": manifest["platform"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
