"""Sign an exact update manifest JSON file using an externally supplied Ed25519 private key.

Never generates, stores, or commits private signing keys. Keep production keys strictly
outside the repository, distribution package, and website.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.updates.manifest import parse_manifest_json
from src.updates.signature_verifier import sign_payload_bytes


def sign_manifest_file(manifest_path: Path, private_key_path: Path, out_path: Path, *, password: bytes | None = None) -> dict:
    payload_bytes = manifest_path.read_bytes()
    # Strictly validate production fields before signing
    parse_manifest_json(payload_bytes, require_production_fields=True)

    key_bytes = private_key_path.read_bytes()
    if key_bytes.lstrip().startswith(b"-----BEGIN"):
        priv = load_pem_private_key(key_bytes, password=password)
        if not isinstance(priv, Ed25519PrivateKey):
            raise TypeError("Private key must be an Ed25519 key.")
    else:
        if len(key_bytes) != 32:
            raise ValueError("Raw Ed25519 private key must be exactly 32 bytes.")
        priv = Ed25519PrivateKey.from_private_bytes(key_bytes)

    envelope = sign_payload_bytes(payload_bytes, priv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(envelope, indent=2) + "\n", encoding="utf-8")
    return envelope


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--private-key", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    env = sign_manifest_file(args.manifest, args.private_key, args.out)
    print(json.dumps({"signed": True, "out": str(args.out), "key_id": env["key_id"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
