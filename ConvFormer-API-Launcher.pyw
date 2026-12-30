"""ConvFormer-Nano One-Click Local API & Developer Console Launcher (Windows GUI).

Double-click ConvFormer-API-Launcher.pyw to start:
  - Inference REST API: http://127.0.0.1:8000 (/docs, /redoc, /openapi.json)
  - Local Developer Console: http://127.0.0.1:8001

Owns and terminates ONLY its own child processes. Never touches port 8501 (desktop app),
never opens firewall ports, never requires administrator rights.
"""

from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

REPO_ROOT = Path(__file__).resolve().parent
API_PY = Path(os.environ.get("LOCALAPPDATA", "")) / "ConvFormer-API" / "Scripts" / "python.exe"
API_URL = "http://127.0.0.1:8000"
MGR_URL = "http://127.0.0.1:8001"


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _wait_http(url: str, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


class APILauncherController:
    def __init__(self) -> None:
        self.api_proc: subprocess.Popen | None = None
        self.mgr_proc: subprocess.Popen | None = None

    def _python_exe(self) -> Path:
        if API_PY.is_file():
            return API_PY
        return Path(sys.executable)

    def start(self) -> tuple[bool, str]:
        if self.api_proc is not None or self.mgr_proc is not None:
            return True, "Services already running (owned by this launcher)."
        if _port_open(8000):
            return False, "Port 8000 is already in use by another process."
        if _port_open(8001):
            return False, "Port 8001 is already in use by another process."

        py = str(self._python_exe())
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)

        self.api_proc = subprocess.Popen(
            [py, "-m", "app.api_server"],
            cwd=str(REPO_ROOT),
            env=env,
            creationflags=creation_flags,
        )
        self.mgr_proc = subprocess.Popen(
            [py, "-m", "app.api_manager"],
            cwd=str(REPO_ROOT),
            env=env,
            creationflags=creation_flags,
        )
        api_ok = _wait_http(f"{API_URL}/v1/health", 20.0)
        mgr_ok = _wait_http(f"{MGR_URL}/api/session", 20.0)
        if not (api_ok and mgr_ok):
            self.stop()
            return False, f"Startup check failed (API={api_ok}, Console={mgr_ok})."
        return True, "Running (127.0.0.1:8000 & 127.0.0.1:8001)"

    def stop(self) -> None:
        for attr in ("mgr_proc", "api_proc"):
            proc = getattr(self, attr)
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                setattr(self, attr, None)


def main() -> None:
    import tkinter as tk
    from tkinter import messagebox

    ctrl = APILauncherController()
    root = tk.Tk()
    root.title("ConvFormer-Nano API Launcher")
    root.geometry("420x250")
    root.configure(bg="#0d1117")
    root.resizable(False, False)

    status_var = tk.StringVar(value="Starting local offline services...")
    tk.Label(root, text="ConvFormer-Nano API", fg="#f0f6fc", bg="#0d1117", font=("Segoe UI", 14, "bold")).pack(pady=(16, 2))
    tk.Label(root, text="Powered by QuantaConvViT  |  Loopback Only", fg="#8b949e", bg="#0d1117", font=("Segoe UI", 9)).pack()
    tk.Label(root, textvariable=status_var, fg="#3fb950", bg="#0d1117", font=("Segoe UI", 9), wraplength=380).pack(pady=12)

    btns = tk.Frame(root, bg="#0d1117")
    btns.pack(pady=6)

    def do_start(open_browser: bool = False):
        def _bg():
            ok, msg = ctrl.start()
            root.after(0, lambda: status_var.set(msg))
            if ok and open_browser:
                webbrowser.open(MGR_URL, new=1)
        threading.Thread(target=_bg, daemon=True).start()

    def do_stop():
        ctrl.stop()
        status_var.set("Stopped.")

    def do_restart():
        ctrl.stop()
        status_var.set("Restarting...")
        do_start(open_browser=False)

    tk.Button(btns, text="Open Developer Console", width=22, command=lambda: webbrowser.open(MGR_URL, new=1)).grid(row=0, column=0, padx=4, pady=4)
    tk.Button(btns, text="Open API Documentation", width=22, command=lambda: webbrowser.open(f"{API_URL}/docs", new=1)).grid(row=0, column=1, padx=4, pady=4)
    tk.Button(btns, text="Restart API", width=22, command=do_restart).grid(row=1, column=0, padx=4, pady=4)
    tk.Button(btns, text="Stop API", width=22, command=do_stop).grid(row=1, column=1, padx=4, pady=4)

    def on_close():
        ctrl.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    do_start(open_browser=True)
    root.mainloop()


if __name__ == "__main__":
    main()
