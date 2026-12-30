"""Pytest session configuration for clean Windows teardown and marker registration.

pyreadline3 5.0.5 (pulled in by humanfriendly inside research/dev virtual environments
and triggered by pytest's capture `_readline_workaround()`) unconditionally calls
SetConsoleTextAttribute / SetConsoleMode / FreeConsole in Console.__del__ without
checking for invalid redirected console handles, printing:
    OSError: [WinError -1073741816] Windows Error 0xc0000008

This narrow guard handles ONLY that specific STATUS_INVALID_HANDLE WinError during
Console.__del__ finalization and re-raises every other exception so genuine test or
runtime failures are never suppressed.
"""

from __future__ import annotations

import sys


def _install_pyreadline3_cleanup_guard() -> None:
    if sys.platform != "win32":
        return
    try:
        from pyreadline3.console import console as _pr_console
    except Exception:
        return

    orig_del = getattr(_pr_console.Console, "__del__", None)
    if orig_del is None or getattr(orig_del, "_mevit_guarded", False):
        return

    def _safe_del(self) -> None:
        try:
            orig_del(self)
        except OSError as exc:
            # STATUS_INVALID_HANDLE (0xc0000008) on already-closed/redirected console handle
            if getattr(exc, "winerror", None) != -1073741816:
                raise

    _safe_del._mevit_guarded = True  # type: ignore[attr-defined]
    _pr_console.Console.__del__ = _safe_del


_install_pyreadline3_cleanup_guard()


def pytest_configure(config) -> None:
    config.addinivalue_line("markers", "post_build: tests verifying built Phase 11B/11C distribution artifacts")
    config.addinivalue_line("markers", "real_install: isolated disposable Windows install/uninstall smoke tests (Phase 11D)")
