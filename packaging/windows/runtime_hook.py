"""PyInstaller runtime hook for ConvFormer-Nano (Windows x64 frozen one-dir bundle).

Runs before desktop.launcher to ensure:
- UTF-8 safe I/O across Unicode usernames and paths containing spaces.
- Streamlit runs in production mode (serves bundled static assets, never dev server).
- Bundled _internal DLL directories (ONNX Runtime, OpenCV, PyAV) resolve reliably.
- matplotlib uses headless Agg backend without trying to open GUI toolkits.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("STREAMLIT_GLOBAL_DEVELOPMENT_MODE", "false")
os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
os.environ.setdefault("STREAMLIT_SERVER_HEADLESS", "true")
os.environ.setdefault("MPLBACKEND", "Agg")

if getattr(sys, "frozen", False):
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        base = Path(meipass).resolve()
        base_str = str(base)
        if base_str not in sys.path:
            sys.path.insert(0, base_str)
        if hasattr(os, "add_dll_directory"):
            for rel in (".", "onnxruntime/capi", "av.libs", "cv2", "pyarrow", "numpy.libs"):
                candidate = base / rel
                if candidate.is_dir():
                    try:
                        os.add_dll_directory(str(candidate))
                    except OSError:
                        pass
