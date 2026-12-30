"""Phase 12G automated tests — v1.1.0 version consistency, video detection routing & packaging."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from desktop import PRODUCT_VERSION, WINDOW_TITLE
import app.streamlit_app as app_mod


def test_authoritative_v110_version():
    assert PRODUCT_VERSION == "1.1.0"
    assert "1.1.0" in WINDOW_TITLE


def test_video_detection_mode_routing_uses_frozen_metadata():
    bundle = {
        "calibrated_thresholds": {
            "single_pass": {"image": 0.88, "video": 0.48},
            "flip_tta": {"image": 0.74, "video": 0.58, "low_fpr_video": 0.79},
        }
    }
    tta_f, thr_f, lbl_f = app_mod._resolve_video_detection_config(bundle, "fast")
    assert tta_f is False and thr_f == pytest.approx(0.48) and "Fast" in lbl_f

    tta_b, thr_b, lbl_b = app_mod._resolve_video_detection_config(bundle, "balanced")
    assert tta_b is True and thr_b == pytest.approx(0.58) and "Balanced" in lbl_b

    tta_c, thr_c, lbl_c = app_mod._resolve_video_detection_config(bundle, "conservative")
    assert tta_c is True and thr_c == pytest.approx(0.79) and "Conservative" in lbl_c


def test_spec_includes_runtime_and_excludes_training():
    spec = (REPO_ROOT / "packaging" / "windows" / "ConvFormer-Nano.spec").read_text(encoding="utf-8")
    assert "src/runtime" in spec
    assert "src.runtime.cpu_profiles" in spec
    assert '"torch"' in spec  # in excludes


def test_v110_version_info_file():
    txt = (REPO_ROOT / "packaging" / "windows" / "version_info_v1_1_0.txt").read_text(encoding="utf-8")
    assert "'FileVersion', '1.1.0.0'" in txt
    assert "'ProductVersion', '1.1.0.0'" in txt


def test_v110_build_and_installer_reports_if_built():
    b_rep = REPO_ROOT / "dist" / "v1.1.0" / "phase12g_build_report.json"
    i_rep = REPO_ROOT / "dist" / "v1.1.0" / "installer" / "installer_build_report.json"
    if not b_rep.is_file():
        pytest.skip("v1.1.0 executable not built yet")
    bd = json.loads(b_rep.read_text(encoding="utf-8"))
    assert bd["passed"] is True and bd["version"] == "1.1.0" and bd["signed"] is False
    assert bd["model_checks"]["mevit_int8.onnx"]["sha256"] == "49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240"
    if not i_rep.is_file():
        pytest.skip("v1.1.0 installer not built yet")
    id_ = json.loads(i_rep.read_text(encoding="utf-8"))
    assert id_["passed"] is True and id_["version"] == "1.1.0" and id_["signed"] is False
    assert id_["previous_v100_installer_intact"] is True
