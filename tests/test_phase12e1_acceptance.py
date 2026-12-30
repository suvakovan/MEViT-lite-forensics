"""Phase 12E.1 automated tests for the desktop acceptance framework."""

from __future__ import annotations

import ast
from pathlib import Path
import socket
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.desktop_acceptance as da
import src.export.onnx_inference as inf


def test_safe_cosine_handles_zero_and_nonfinite():
    z = da.safe_cosine_similarity(np.zeros((4,)), np.zeros((4,)))
    assert z["both_zero"] is True and z["cosine"] == 1.0
    o = da.safe_cosine_similarity(np.zeros((4,)), np.ones((4,)))
    assert o["one_zero"] is True and o["cosine"] == 0.0
    nf = da.safe_cosine_similarity(np.array([np.nan]), np.array([1.0]))
    assert nf["nonfinite"] is True and nf["cosine"] is None


def test_block_external_network_blocks_non_loopback():
    with da.block_external_network() as attempts:
        with pytest.raises(OSError, match="External network blocked"):
            socket.create_connection(("example.com", 443), timeout=1)
    assert len(attempts) == 1
    assert "example.com" in attempts[0]


def test_discover_media_missing_dir_returns_empty(tmp_path):
    assert da._discover_authorized_media(None) == []
    assert da._discover_authorized_media(tmp_path / "missing") == []


def test_media_acceptance_marks_pending_when_no_authorized_media(tmp_path):
    rows, status = da.evaluate_media_acceptance(None, "m.onnx", "meta.json", "0" * 64, tmp_root=tmp_path)
    assert status == "PENDING"
    assert len(rows) == 4  # synthetic invalid edge cases always run
    assert all(r["pipeline_status"] == "PASS" for r in rows)


def test_acceptance_script_zero_forbidden_imports():
    forbidden = {"torch", "torchvision", "timm", "albumentations", "tensorflow", "transformers"}
    tree = ast.parse((REPO_ROOT / "scripts" / "desktop_acceptance.py").read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(forbidden)


def test_real_onnx_profile_parity_smoke():
    bundle = inf.load_and_verify_deployment_bundle(inf.resolve_bundle_dir(REPO_ROOT), project_root=REPO_ROOT, verify_session=False)
    if not bundle["ready"]:
        pytest.skip("Verified deployment bundle not present locally")
    parity = da.evaluate_profile_parity(bundle["model_path"], bundle["meta_path"], logical_cpus=16)
    assert parity["status"] == "PASS"
    assert len(parity["profiles"]) == 5
    for p in parity["profiles"]:
        assert p["status"] == "PASS"
        assert p["verdict_disagreements"] == 0
        assert p["representative_frame_changes"] == 0
        assert p["threshold_changes"] == 0
        assert p["nonfinite_predictions"] == 0
