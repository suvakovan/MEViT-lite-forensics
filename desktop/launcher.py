"""Main desktop launcher and frozen-safe server worker for ConvFormer-Nano (Phase 11A).

Modes:
    (default)             Launch dedicated PyWebView desktop window with splash & owned server.
    --server-worker       Internal Streamlit worker mode (prevents recursive GUI launch when frozen).
    --browser-fallback    Run owned localhost server and open default browser instead of WebView2.
    --dry-run-check       Verify dependencies, paths, model bundle, and WebView2; print JSON and exit.
    --smoke-server-only   Start owned server, poll health, measure startup/shutdown + RAM, stop, print JSON.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import logging
import multiprocessing
from pathlib import Path
import sys
import threading
import time
from typing import Any

# Ensure package imports work regardless of current working directory
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from desktop import PRODUCT_NAME, PRODUCT_VERSION, REQUIRED_DESKTOP_MODULES
from desktop.runtime_paths import (
    DesktopPaths,
    configure_logging,
    ensure_user_directories,
    resolve_desktop_paths,
)
from desktop.server_manager import InstanceLock, ServerManager, build_streamlit_args
from desktop.splash import STARTUP_STAGES, render_splash_html
from desktop.window import (
    create_desktop_window,
    detect_webview2_version,
    open_localhost_browser_fallback,
    set_windows_app_id,
)


def _get_peak_rss_mib() -> float | None:
    if sys.platform != "win32":
        return None
    try:
        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(pmc)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        if psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024**2), 2)
    except Exception:
        pass
    return None


def check_required_dependencies() -> list[str]:
    missing: list[str] = []
    for mod in REQUIRED_DESKTOP_MODULES:
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(mod)
    return missing


def _run_server_worker(app_script: Path, port: int) -> int:
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", *build_streamlit_args(app_script, port)]
    stcli.main()
    return 0


def _verify_bundle_nonfatal(paths: DesktopPaths, logger: logging.Logger) -> dict[str, Any]:
    from src.export.onnx_inference import load_and_verify_deployment_bundle

    bundle = load_and_verify_deployment_bundle(
        paths.model_bundle_dir,
        project_root=paths.resource_root,
        verify_session=False,
    )
    logger.info("Bundle verification status=%s ready=%s", bundle["status"], bundle["ready"])
    return bundle


def _update_splash(window, idx: int, label: str) -> None:
    try:
        window.evaluate_js(f"window.setStage({idx}, {json.dumps(label)});")
    except Exception:
        pass


def _show_splash_error(window, message: str) -> None:
    try:
        window.evaluate_js(f"window.showError({json.dumps(message)});")
    except Exception:
        pass


def run_dry_run_check(paths: DesktopPaths) -> dict[str, Any]:
    ensure_user_directories(paths)
    logger = configure_logging(paths)
    missing_deps = check_required_dependencies()
    wv2 = detect_webview2_version()
    bundle = _verify_bundle_nonfatal(paths, logger)
    try:
        import webview  # noqa: F401

        pywebview_ok = True
    except Exception:
        pywebview_ok = False
    return {
        "product": f"{PRODUCT_NAME} v{PRODUCT_VERSION}",
        "is_frozen": bool(getattr(sys, "frozen", False)),
        "exe_path": sys.executable,
        "resource_root": str(paths.resource_root),
        "model_bundle_dir": str(paths.model_bundle_dir),
        "user_data_root": str(paths.user_data_root),
        "missing_dependencies": missing_deps,
        "pywebview_installed": pywebview_ok,
        "webview2_version": wv2,
        "bundle_status": bundle["status"],
        "bundle_ready": bundle["ready"],
        "production_approved": bundle.get("production_approved", False),
        "app_ico_exists": paths.app_ico.is_file(),
        "logo_svg_exists": paths.logo_svg.is_file(),
    }


def run_smoke_server_only(paths: DesktopPaths, timeout_sec: float = 45.0) -> dict[str, Any]:
    t_total = time.perf_counter()
    ensure_user_directories(paths)
    logger = configure_logging(paths)
    from src.db.db_helper import initialize as init_db

    init_db(paths.user_data_root)
    lock = InstanceLock(paths.logs_dir / "desktop_instance.lock")
    ok, existing = lock.acquire()
    if not ok:
        raise RuntimeError(f"Another ConvFormer-Nano instance appears to be running: {existing}")

    mgr = ServerManager(paths, logger=logger)
    try:
        url = mgr.start(timeout_sec=timeout_sec)
        lock.update(port=mgr.port, server_pid=mgr.pid)
        total_up_ms = (time.perf_counter() - t_total) * 1000.0
        peak_ram = _get_peak_rss_mib()
        mgr.stop()
        return {
            "url": url,
            "server_startup_ms": round(mgr.startup_ms or 0.0, 2),
            "launcher_to_ready_ms": round(total_up_ms, 2),
            "server_shutdown_ms": round(mgr.shutdown_ms or 0.0, 2),
            "peak_launcher_ram_mib": peak_ram,
            "server_running_after_stop": mgr.is_running(),
        }
    finally:
        mgr.stop()
        lock.release()


def _run_browser_fallback(paths: DesktopPaths, mgr: ServerManager, lock: InstanceLock, logger: logging.Logger) -> int:
    ensure_user_directories(paths)
    from src.db.db_helper import initialize as init_db

    init_db(paths.user_data_root)
    url = mgr.start()
    lock.update(port=mgr.port, server_pid=mgr.pid, mode="browser_fallback")
    open_localhost_browser_fallback(url, logger=logger)
    print(f"{PRODUCT_NAME} is running at {url} (browser fallback mode). Press Ctrl+C to stop.")
    try:
        while mgr.is_running():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        mgr.stop()
        lock.release()
    return 0


def launch_desktop(*, browser_fallback: bool = False) -> int:
    t_launch = time.perf_counter()
    paths = resolve_desktop_paths()
    prefs = ensure_user_directories(paths)
    logger = configure_logging(paths)
    set_windows_app_id()

    logger.info("Launching %s v%s (frozen=%s)", PRODUCT_NAME, PRODUCT_VERSION, getattr(sys, "frozen", False))

    missing = check_required_dependencies()
    if missing:
        msg = f"Missing required desktop dependencies: {', '.join(missing)}. Run setup using requirements_desktop.txt."
        logger.error(msg)
        print(f"ERROR: {msg}", file=sys.stderr)
        return 1

    lock = InstanceLock(paths.logs_dir / "desktop_instance.lock")
    acquired, existing = lock.acquire()
    if not acquired:
        existing_port = existing.get("port") if existing else None
        msg = f"{PRODUCT_NAME} is already running" + (f" (port {existing_port})." if existing_port else ".")
        logger.warning(msg)
        print(msg, file=sys.stderr)
        if existing_port:
            try:
                open_localhost_browser_fallback(f"http://127.0.0.1:{int(existing_port)}", logger=logger)
            except Exception:
                pass
        return 2

    mgr = ServerManager(paths, logger=logger)
    wv2_ver = detect_webview2_version()

    if browser_fallback or not wv2_ver:
        if not browser_fallback and not wv2_ver:
            logger.warning("Edge WebView2 Runtime not detected; using localhost browser fallback.")
            print(
                "WARNING: Microsoft Edge WebView2 Runtime was not found on this system.\n"
                "Opening ConvFormer-Nano in your default browser at http://127.0.0.1 instead.\n"
                "Install the Microsoft Edge WebView2 Runtime manually to enable the embedded desktop window.",
                file=sys.stderr,
            )
        return _run_browser_fallback(paths, mgr, lock, logger)

    try:
        import webview
    except ImportError:
        logger.warning("pywebview not installed; falling back to default localhost browser.")
        print(
            "WARNING: pywebview is not installed. Launching in localhost-only browser fallback mode.",
            file=sys.stderr,
        )
        return _run_browser_fallback(paths, mgr, lock, logger)

    splash_html = render_splash_html(paths.logo_svg, STARTUP_STAGES[0])
    window = create_desktop_window(
        html_content=splash_html,
        width=int(prefs.get("window_width", 1280)),
        height=int(prefs.get("window_height", 800)),
        icon_path=paths.app_ico,
    )
    t_window_ms = (time.perf_counter() - t_launch) * 1000.0
    logger.info("Desktop window created in %.1f ms (WebView2 %s)", t_window_ms, wv2_ver)

    def _on_closed() -> None:
        logger.info("Desktop window closed; shutting down owned server.")
        mgr.stop()
        lock.release()

    window.events.closed += _on_closed

    def _startup_worker() -> None:
        try:
            _update_splash(window, 0, STARTUP_STAGES[0])
            if not (paths.resource_root / "app" / "streamlit_app.py").is_file():
                raise FileNotFoundError("Application dashboard script app/streamlit_app.py is missing.")

            _update_splash(window, 1, STARTUP_STAGES[1])
            bundle = _verify_bundle_nonfatal(paths, logger)
            if bundle["status"] == "invalid":
                logger.error("Bundle verification failed: %s", bundle["errors"])

            _update_splash(window, 2, STARTUP_STAGES[2])
            import onnxruntime as ort  # noqa: F401

            _update_splash(window, 3, STARTUP_STAGES[3])
            from src.db.db_helper import initialize as init_db

            init_db(paths.user_data_root)

            _update_splash(window, 4, STARTUP_STAGES[4])
            url = mgr.start(timeout_sec=45.0)
            lock.update(port=mgr.port, server_pid=mgr.pid, mode="webview2")
            total_ms = (time.perf_counter() - t_launch) * 1000.0
            logger.info("Desktop ready in %.1f ms (server=%.1f ms, ram=%s MiB)", total_ms, mgr.startup_ms or 0.0, _get_peak_rss_mib())
            window.load_url(url)
        except Exception as exc:
            logger.exception("Desktop startup failed: %s", exc)
            _show_splash_error(window, f"{exc}\n\nLog file: {paths.log_file}")

    def _on_started() -> None:
        t = threading.Thread(target=_startup_worker, name="convformer-startup", daemon=True)
        t.start()

    try:
        start_kwargs: dict[str, Any] = {"gui": "edgechromium", "debug": False}
        if paths.app_ico.is_file():
            start_kwargs["icon"] = str(paths.app_ico)
        webview.start(_on_started, **start_kwargs)
    except Exception as exc:
        logger.warning("WebView2 launch failed (%s); falling back to browser.", exc)
        mgr.stop()
        return _run_browser_fallback(paths, mgr, lock, logger)
    finally:
        mgr.stop()
        lock.release()
    return 0


def _safe_write_json(payload: dict[str, Any], out_path: Path | None) -> None:
    text = json.dumps(payload, indent=2)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    if sys.stdout is not None:
        try:
            print(text)
        except Exception:
            pass


def _show_fatal_error_dialog(message: str) -> None:
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        try:
            ctypes.windll.user32.MessageBoxW(0, message, f"{PRODUCT_NAME} — Startup Error", 0x10)
        except Exception:
            pass


def main() -> int:
    multiprocessing.freeze_support()
    p = argparse.ArgumentParser(description=f"{PRODUCT_NAME} v{PRODUCT_VERSION} Desktop Launcher")
    p.add_argument("--server-worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--port", type=int, default=8520, help=argparse.SUPPRESS)
    p.add_argument("--app", type=Path, default=_ROOT / "app" / "streamlit_app.py", help=argparse.SUPPRESS)
    p.add_argument("--browser-fallback", action="store_true", help="Open localhost dashboard in default browser.")
    p.add_argument("--dry-run-check", action="store_true", help="Check dependencies, paths, bundle, and WebView2.")
    p.add_argument("--smoke-server-only", action="store_true", help="Start and cleanly stop owned server for smoke verification.")
    p.add_argument("--out", type=Path, default=None, help="Optional JSON output file for diagnostic modes.")
    args = p.parse_args()

    if args.server_worker:
        return _run_server_worker(args.app, args.port)
    if args.dry_run_check:
        try:
            _safe_write_json(run_dry_run_check(resolve_desktop_paths()), args.out)
            return 0
        except Exception as exc:
            _safe_write_json({"error": repr(exc)}, args.out)
            return 1
    if args.smoke_server_only:
        try:
            _safe_write_json(run_smoke_server_only(resolve_desktop_paths()), args.out)
            return 0
        except Exception as exc:
            _safe_write_json({"error": repr(exc)}, args.out)
            return 1
    try:
        return launch_desktop(browser_fallback=args.browser_fallback)
    except Exception as exc:
        _show_fatal_error_dialog(f"{exc}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
