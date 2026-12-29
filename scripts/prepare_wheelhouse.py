"""Optional helper to download Windows Python 3.12 x64 wheels for fully offline installation.

Run ONCE on an internet-connected machine:
    python scripts/prepare_wheelhouse.py

Then on an offline Windows laptop:
    pip install --no-index --find-links wheelhouse -r requirements_local.txt

Never claims fully offline installation until tested from a clean environment without network access.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--requirements", type=Path, default=ROOT / "requirements_local.txt")
    p.add_argument("--out_dir", type=Path, default=ROOT / "wheelhouse")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "download",
        "-r",
        str(args.requirements),
        "-d",
        str(args.out_dir),
    ]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
