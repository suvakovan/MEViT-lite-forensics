"""Verify Phase 11B payload manifest and emit explicit NSIS install/uninstall lists."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys


def generate(payload_dir: Path, manifest_path: Path, inc_dir: Path) -> tuple[int, int]:
    payload = payload_dir.resolve()
    manifest_path = manifest_path.resolve()
    inc_dir = inc_dir.resolve()
    inc_dir.mkdir(parents=True, exist_ok=True)

    # Verify every entry recorded in Phase 11B SHA-256 manifest
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        exp, rel = line.split(None, 1)
        target = payload / rel
        if not target.is_file():
            raise FileNotFoundError(f"Missing payload file from manifest: {rel}")
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        if got != exp:
            raise RuntimeError(f"SHA-256 mismatch for {rel}: got {got}, expected {exp}")

    files = sorted(p for p in payload.rglob("*") if p.is_file())
    dirs = sorted(
        {p.parent.relative_to(payload) for p in files if p.parent != payload},
        key=lambda x: len(x.parts),
        reverse=True,
    )

    install_lines: list[str] = []
    manifest_lines: list[str] = []
    current_dir: str | None = None
    for f in files:
        rel = f.relative_to(payload)
        rel_win = str(rel).replace("/", "\\")
        manifest_lines.append(rel_win)
        parent = rel.parent
        out_path = "$INSTDIR" if str(parent) == "." else "$INSTDIR\\" + str(parent).replace("/", "\\")
        if out_path != current_dir:
            install_lines.append(f'SetOutPath "{out_path}"')
            current_dir = out_path
        src = str(f).replace("/", "\\")
        install_lines.append(f'File "{src}"')

    (inc_dir / "nsis_payload_install.nsh").write_text("\n".join(install_lines) + "\n", encoding="utf-8")
    (inc_dir / "nsis_installed_manifest.txt").write_text("\r\n".join(manifest_lines) + "\r\n", encoding="utf-8")

    dir_lines = [f'RMDir "$INSTDIR\\' + str(d).replace("/", "\\") + '"' for d in dirs]
    (inc_dir / "nsis_payload_dirs.nsh").write_text("\n".join(dir_lines) + "\n", encoding="utf-8")
    return len(files), len(dirs)


if __name__ == "__main__":
    n_files, n_dirs = generate(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    print(f"PAYLOAD_OK files={n_files} dirs={n_dirs}")
