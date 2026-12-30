"""Established version parsing and comparison engine (packaging.version).

Handles SemVer examples such as 1.0.0, 1.0.1, 1.1.0, 1.10.0, 2.0.0,
2.0.0-beta.1, and 2.0.0-rc.1 without string-based comparisons.
"""

from __future__ import annotations

import re
from typing import Literal

from packaging.version import InvalidVersion, Version

ComparisonStatus = Literal[
    "equal",
    "newer_stable",
    "older",
    "prerelease_excluded",
    "newer_prerelease",
    "invalid",
]

_SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-((?:alpha|beta|rc)\.?(?:0|[1-9]\d*)))?$",
    re.IGNORECASE,
)


def parse_semver(raw: str) -> Version:
    """Strictly parse a SemVer version string into packaging.version.Version."""
    if not isinstance(raw, str):
        raise ValueError(f"Version must be a string, got {type(raw).__name__}")
    text = raw.strip()
    m = _SEMVER_RE.fullmatch(text)
    if not m:
        raise ValueError(f"Invalid version format: {raw!r}")
    major, minor, patch, pre = m.groups()
    if pre:
        norm_pre = pre.lower().replace("alpha", "a").replace("beta", "b").replace(".", "")
        pep440 = f"{major}.{minor}.{patch}{norm_pre}"
    else:
        pep440 = f"{major}.{minor}.{patch}"
    try:
        return Version(pep440)
    except InvalidVersion as exc:
        raise ValueError(f"Invalid version: {raw!r}") from exc


def compare_versions(
    current: str,
    candidate: str,
    *,
    channel: str = "stable",
) -> ComparisonStatus:
    """Compare candidate against current installed version for the chosen channel."""
    try:
        cur = parse_semver(current)
        cand = parse_semver(candidate)
    except ValueError:
        return "invalid"

    if cand < cur:
        return "older"
    if cand == cur:
        return "equal"
    if cand.is_prerelease:
        if channel.lower() == "stable":
            return "prerelease_excluded"
        return "newer_prerelease"
    return "newer_stable"


def is_version_supported(current: str, minimum_supported: str | None) -> bool:
    """Return True if current meets minimum_supported (or if no minimum is set)."""
    if minimum_supported is None:
        return True
    try:
        return parse_semver(current) >= parse_semver(minimum_supported)
    except ValueError:
        return False
