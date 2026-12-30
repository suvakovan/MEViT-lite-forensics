"""Lifecycle manager for the internal localhost-only Streamlit server.

Guarantees:
- Binds strictly to 127.0.0.1 (never 0.0.0.0).
- Picks a free loopback port and never attaches to an unrelated service.
- Uses bounded health polling against /_stcore/health.
- Prevents duplicate desktop instances via a PID-validated lock file.
- Shuts down ONLY the exact child process spawned by this manager.
- Supports future PyInstaller frozen execution via --server-worker mode.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

from desktop.runtime_paths import DATA_DIR_ENV, DESKTOP_MODE_ENV, MODEL_DIR_ENV, DesktopPaths

LOOPBACK = "127.0.0.1"
DEFAULT_PREFERRED_PORT = 8520
CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong(0)
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok and code.value == STILL_ACTIVE)
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def is_port_free(port: int, host: str = LOOPBACK) -> bool:
    if host != LOOPBACK:
        raise ValueError("Server must bind strictly to 127.0.0.1.")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
        try:
            s.bind((host, int(port)))
            return True
        except OSError:
            return False


def select_available_port(preferred_port: int = DEFAULT_PREFERRED_PORT, max_tries: int = 40) -> int:
    """Return an available 127.0.0.1 port, never selecting a port already in use."""
    for candidate in range(preferred_port, preferred_port + max_tries):
        if is_port_free(candidate):
            return candidate
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((LOOPBACK, 0))
        return int(s.getsockname()[1])


def check_streamlit_health(port: int, timeout: float = 1.5) -> bool:
    """Confirm Streamlit's own /_stcore/health endpoint responds HTTP 200 'ok'."""
    url = f"http://{LOOPBACK}:{int(port)}/_stcore/health"
    try:
        with urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            body = resp.read(64).decode("utf-8", errors="ignore").strip().lower()
            return body == "ok"
    except (URLError, OSError, TimeoutError):
        return False


class InstanceLock:
    """File-based single-instance guard with stale-PID recovery."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = Path(lock_path)
        self._owned = False

    def acquire(self) -> tuple[bool, dict[str, Any] | None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_path.is_file():
            existing = self._read()
            pid = int(existing.get("pid", -1)) if existing else -1
            if _pid_is_alive(pid):
                return False, existing
            # Stale lock from terminated process
            self.lock_path.unlink(missing_ok=True)

        payload = {
            "pid": os.getpid(),
            "started_at": time.time(),
        }
        try:
            with self.lock_path.open("x", encoding="utf-8") as f:
                json.dump(payload, f)
            self._owned = True
            return True, None
        except FileExistsError:
            return False, self._read()

    def _read(self) -> dict[str, Any] | None:
        try:
            data = json.loads(self.lock_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def update(self, **fields: Any) -> None:
        if not self._owned:
            return
        current = self._read() or {"pid": os.getpid()}
        current.update(fields)
        self.lock_path.write_text(json.dumps(current), encoding="utf-8")

    def release(self) -> None:
        if self._owned:
            self.lock_path.unlink(missing_ok=True)
            self._owned = False


def build_streamlit_args(app_script: Path, port: int) -> list[str]:
    """Return locked offline-safe, desktop-tuned Streamlit CLI flags."""
    return [
        "run",
        str(app_script),
        "--global.developmentMode",
        "false",
        "--server.address",
        LOOPBACK,
        "--server.port",
        str(int(port)),
        "--server.headless",
        "true",
        "--server.maxUploadSize",
        "25",
        "--server.enableStaticServing",
        "false",
        "--server.enableCORS",
        "true",
        "--server.enableXsrfProtection",
        "true",
        "--browser.gatherUsageStats",
        "false",
        "--client.toolbarMode",
        "minimal",
    ]


class ServerManager:
    """Spawns, monitors, and cleanly terminates one owned Streamlit subprocess."""

    def __init__(
        self,
        paths: DesktopPaths,
        *,
        preferred_port: int = DEFAULT_PREFERRED_PORT,
        logger: logging.Logger | None = None,
        python_executable: str | None = None,
    ) -> None:
        self.paths = paths
        self.preferred_port = preferred_port
        self.logger = logger or logging.getLogger("convformer_desktop")
        self.python_executable = python_executable or sys.executable
        self.process: subprocess.Popen[str] | None = None
        self.port: int | None = None
        self.startup_ms: float | None = None
        self.shutdown_ms: float | None = None
        self._stdout_log: Any = None

    @property
    def url(self) -> str | None:
        return f"http://{LOOPBACK}:{self.port}" if self.port is not None else None

    @property
    def pid(self) -> int | None:
        return self.process.pid if self.process is not None else None

    def _build_command(self, port: int) -> list[str]:
        app_script = self.paths.resource_root / "app" / "streamlit_app.py"
        if getattr(sys, "frozen", False):
            # Frozen mode re-invokes the binary in explicit worker mode (no recursive GUI).
            return [sys.executable, "--server-worker", "--port", str(int(port)), "--app", str(app_script)]
        return [self.python_executable, "-m", "streamlit", *build_streamlit_args(app_script, port)]

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env[DESKTOP_MODE_ENV] = "1"
        env[DATA_DIR_ENV] = str(self.paths.user_data_root)
        env[MODEL_DIR_ENV] = str(self.paths.model_bundle_dir)
        env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env

    def start(self, *, timeout_sec: float = 45.0, poll_interval: float = 0.25) -> str:
        if self.process is not None and self.process.poll() is None:
            if self.url:
                return self.url

        app_script = self.paths.resource_root / "app" / "streamlit_app.py"
        if not app_script.is_file():
            raise FileNotFoundError(f"Streamlit application script not found: {app_script}")

        self.port = select_available_port(self.preferred_port)
        cmd = self._build_command(self.port)
        env = self._build_env()

        self.paths.logs_dir.mkdir(parents=True, exist_ok=True)
        server_log_path = self.paths.logs_dir / "server.log"
        self._stdout_log = server_log_path.open("a", encoding="utf-8", errors="replace")

        t0 = time.perf_counter()
        self.logger.info("Starting internal Streamlit server on %s:%s", LOOPBACK, self.port)
        kwargs: dict[str, Any] = {
            "cwd": str(self.paths.resource_root),
            "env": env,
            "stdout": self._stdout_log,
            "stderr": subprocess.STDOUT,
            "text": True,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = CREATE_NO_WINDOW
        self.process = subprocess.Popen(cmd, **kwargs)

        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            rc = self.process.poll()
            if rc is not None:
                self._close_log()
                raise RuntimeError(
                    f"Internal Streamlit server exited unexpectedly with code {rc}. "
                    f"Check log: {server_log_path}"
                )
            if check_streamlit_health(self.port):
                self.startup_ms = (time.perf_counter() - t0) * 1000.0
                self.logger.info("Streamlit server ready on %s in %.1f ms (pid=%s)", self.url, self.startup_ms, self.process.pid)
                return self.url  # type: ignore[return-value]
            time.sleep(poll_interval)

        self.stop()
        raise TimeoutError(
            f"Internal Streamlit server did not become ready on {LOOPBACK}:{self.port} within {timeout_sec:.0f}s."
        )

    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def stop(self, timeout_sec: float = 5.0) -> None:
        if self.process is None:
            self._close_log()
            return
        t0 = time.perf_counter()
        pid = self.process.pid
        if self.process.poll() is None:
            self.logger.info("Stopping owned Streamlit server (pid=%s)", pid)
            try:
                self.process.terminate()
                self.process.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                self.logger.warning("Owned server (pid=%s) did not exit gracefully; forcing kill.", pid)
                self.process.kill()
                try:
                    self.process.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    pass
            except Exception as exc:
                self.logger.warning("Error stopping server (pid=%s): %s", pid, exc)
        self.shutdown_ms = (time.perf_counter() - t0) * 1000.0
        self.logger.info("Owned server stopped in %.1f ms", self.shutdown_ms)
        self.process = None
        self._close_log()

    def _close_log(self) -> None:
        if self._stdout_log is not None:
            try:
                self._stdout_log.close()
            except Exception:
                pass
            self._stdout_log = None
