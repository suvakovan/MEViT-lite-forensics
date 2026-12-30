"""Phase 12E.3 automated tests — metrics provenance, CM math, thresholds & zero-fabrication."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_phase12_reports import verify_confusion_matrix_math

METRICS = json.loads((REPO_ROOT / "docs" / "PHASE12_METRICS.json").read_text(encoding="utf-8"))


def test_protected_hashes_and_approval_flags():
    assert METRICS["protected_artifacts"]["mevit_int8.onnx"] == "49ec8c908866813741263b62126cb49e2aea19abc841be2c6c0b2ece9d08f240"
    assert METRICS["protected_artifacts"]["calibrated_threshold.json"] == "f4c88b7c3b3e020031f8e50ba9b66e3c759aaf6a937e380abde9330122d60aff"
    assert METRICS["production_approved"] is False
    assert METRICS["public_distribution_approved"] is False
    assert METRICS["target_laptop_benchmark_passed"] is False


def test_frozen_thresholds_exact():
    t = METRICS["frozen_thresholds"]
    assert t["single_pass_image"] == pytest.approx(0.88)
    assert t["single_pass_video"] == pytest.approx(0.48)
    assert t["flip_tta_image"] == pytest.approx(0.74)
    assert t["flip_tta_video"] == pytest.approx(0.58)
    assert t["low_fpr_flip_tta_video"] == pytest.approx(0.79)


@pytest.mark.parametrize(
    "section,key",
    [
        ("image_metrics_pct", "single_pass_overall"),
        ("image_metrics_pct", "flip_tta_overall"),
        ("video_metrics_pct", "single_pass_overall"),
        ("video_metrics_pct", "flip_tta_overall"),
        ("video_metrics_pct", "low_fpr_flip_tta_overall"),
    ],
)
def test_confusion_matrix_arithmetic_exact(section, key):
    blk = METRICS[section][key]
    calc = verify_confusion_matrix_math(blk)
    assert calc["accuracy"] == pytest.approx(blk["accuracy"], abs=0.01)
    assert calc["balanced_accuracy"] == pytest.approx(blk["balanced_accuracy"], abs=0.01)
    assert calc["precision"] == pytest.approx(blk["precision"], abs=0.01)
    assert calc["recall"] == pytest.approx(blk["recall"], abs=0.01)
    assert calc["f1"] == pytest.approx(blk["f1"], abs=0.01)
    assert calc["specificity"] == pytest.approx(blk["specificity"], abs=0.01)


def test_ai_subset_positive_only_no_fake_roc_auc():
    ai = METRICS["ai_generated_validation"]
    assert ai["positive_only_subset"] is True
    assert ai["combined_detected"] == 177 and ai["combined_total"] == 177
    assert "roc_auc" not in ai and "specificity" not in ai


def test_historical_drift_preserved_as_review_required():
    hd = METRICS["historical_drift_review"]
    assert hd["status"] == "REVIEW_REQUIRED"
    assert hd["root_cause"] == "UNCONFIRMED"
    assert hd["historical_per_sample_int8_parity"] == "NOT_ESTABLISHED"
    assert hd["max_image_metric_drift_pp"] == pytest.approx(0.2840909091, abs=1e-8)


def test_required_phase12_docs_exist():
    for name in (
        "PHASE12_FINAL_REPORT.md",
        "CPU_OPTIMIZATION_REPORT.md",
        "NUMERICAL_PARITY_REPORT.md",
        "CLASSIFICATION_PERFORMANCE.md",
        "VIDEO_PERFORMANCE.md",
        "HISTORICAL_REPRODUCIBILITY.md",
        "PHASE12_LIMITATIONS.md",
        "V1_1_RELEASE_NOTES.md",
        "PHASE12_METRICS.json",
    ):
        assert (REPO_ROOT / "docs" / name).is_file()
