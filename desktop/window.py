"""PyWebView (Edge WebView2) desktop window & safe native fallback helpers."""

from __future__ import annotations

import ctypes
import logging
from pathlib import Path
import re
import sys
import webbrowser

from desktop import APP_USER_MODEL_ID, WINDOW_TITLE

WEBVIEW2_GUID = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
WEBVIEW2_REGISTRY_PATHS = (
    rf"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{WEBVIEW2_GUID}",
    rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{WEBVIEW2_GUID}",
)
ALLOWED_SAVE_EXTENSIONS = frozenset({".pdf", ".png"})


def detect_webview2_version() -> str | None:
    """Return installed Microsoft Edge WebView2 Runtime version, or None if unavailable."""
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except ImportError:
        return None

    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for subkey in WEBVIEW2_REGISTRY_PATHS:
            try:
                with winreg.OpenKey(hive, subkey) as key:
                    val, _ = winreg.QueryValueEx(key, "pv")
                    if val and str(val).strip() and str(val).strip() != "0.0.0.0":
                        return str(val).strip()
            except OSError:
                continue
    return None


def set_windows_app_id(app_id: str = APP_USER_MODEL_ID) -> None:
    """Set Windows AppUserModelID for accurate taskbar grouping and custom icon."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass


def sanitize_export_filename(filename: str, expected_ext: str) -> str:
    ext = expected_ext.lower()
    if not ext.startswith("."):
        ext = "." + ext
    if ext not in ALLOWED_SAVE_EXTENSIONS:
        raise ValueError(f"Unsupported export extension: {ext}")
    base = Path(str(filename)).name
    stem = Path(base).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or "export"
    return f"{stem[:80]}{ext}"


def save_export_via_native_dialog(
    data: bytes,
    *,
    suggested_filename: str,
    extension: str,
    window=None,
) -> Path | None:
    """Prompt the user with a restricted Save As dialog for validated PDF/PNG exports.

    Never writes to an unapproved path and never exposes arbitrary filesystem access.
    """
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise ValueError("Export payload must be non-empty bytes.")
    safe_name = sanitize_export_filename(suggested_filename, extension)
    ext = Path(safe_name).suffix.lower()
    if ext == ".pdf" and not bytes(data).startswith(b"%PDF"):
        raise ValueError("Refusing to save invalid PDF bytes.")
    if ext == ".png" and not bytes(data).startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Refusing to save invalid PNG bytes.")

    file_type_label = "PDF Document (*.pdf)" if ext == ".pdf" else "PNG Image (*.png)"
    selected_path: str | None = None

    if window is not None:
        try:
            import webview

            res = window.create_file_dialog(
                webview.FileDialog.SAVE,
                save_filename=safe_name,
                file_types=(file_type_label,),
            )
            if res:
                selected_path = res if isinstance(res, str) else res[0]
        except Exception:
            selected_path = None

    if selected_path is None:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
            selected_path = filedialog.asksaveasfilename(
                defaultextension=ext,
                initialfile=safe_name,
                filetypes=[(file_type_label, f"*{ext}")],
            )
        finally:
            root.destroy()

    if not selected_path:
        return None
    target = Path(selected_path)
    if target.suffix.lower() != ext:
        target = target.with_suffix(ext)
    target.write_bytes(bytes(data))
    return target


def open_localhost_browser_fallback(url: str, logger: logging.Logger | None = None) -> bool:
    """Open strictly a 127.0.0.1 URL in the default system browser."""
    if not (url.startswith("http://127.0.0.1:") or url.startswith("http://localhost:")):
        raise ValueError(f"Browser fallback refuses non-localhost URL: {url!r}")
    if logger:
        logger.info("Opening localhost browser fallback: %s", url)
    return bool(webbrowser.open(url, new=1))


def create_desktop_window(
    *,
    html_content: str,
    width: int = 1280,
    height: int = 800,
    icon_path: Path | None = None,
    min_size: tuple[int, int] = (960, 640),
):
    """Create the dedicated ConvFormer-Nano PyWebView window."""
    import webview

    # Enable native WebView2 downloads so <a download> and st.download_button trigger Save As.
    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.settings["OPEN_DEVTOOLS_IN_DEBUG"] = False

    kwargs = {
        "title": WINDOW_TITLE,
        "html": html_content,
        "width": int(width),
        "height": int(height),
        "min_size": min_size,
        "resizable": True,
        "text_select": True,
        "confirm_close": False,
    }
    if icon_path is not None and icon_path.is_file():
        # Passed to webview.start(icon=...) on platforms that accept it
        pass
    window = webview.create_window(**kwargs)
    return window
