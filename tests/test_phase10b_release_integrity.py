"""Phase 10B regression tests: packaging integrity, evidence-based release gates,
real-image target certification separation, privacy checks, and NO_FACE independence."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_offline_package as pkg
from scripts import release_check as rc
from scripts import run_final_benchmark as bench
from scripts import verify_offline as vo


def _write_min_bundle(bundle_dir: Path) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    m = b"model"
    t = b"tail"
    (bundle_dir / "mevit_int8.onnx").write_bytes(m)
    (bundle_dir / "gradcam_tail.pt.gz").write_bytes(t)
    m_sha, t_sha = sha256(m).hexdigest(), sha256(t).hexdigest()
    cal = {
        "schema_version": 1,
        "single_pass": {"image": {"optimal_threshold": 0.88}, "video": {"optimal_threshold": 0.48}},
        "flip_tta": {"image": {"optimal_threshold": 0.74, "low_fpr_threshold": None}, "video": {"optimal_threshold": 0.58, "low_fpr_threshold": 0.79}},
        "deployment": {"tta_enabled": True},
    }
    cal_b = json.dumps(cal).encode("utf-8")
    (bundle_dir / "calibrated_threshold.json").write_bytes(cal_b)
    cal_sha = sha256(cal_b).hexdigest()
    meta = {
        "schema_version": 1,
        "model_version": "efficientnet_b4-srm-dynamic_linear",
        "artifacts": {"int8_onnx_sha256": m_sha, "gradcam_tail_sha256": t_sha, "calibration_sha256": cal_sha},
        "thresholds": {"tta_enabled": True, "single_pass": cal["single_pass"], "flip_tta": cal["flip_tta"]},
        "status": {"production_approved": False, "numerical_validation_approved": True},
    }
    receipt = {
        "n": 3518,
        "sha256": m_sha,
        "tail_sha256": t_sha,
        "calibration_sha256": cal_sha,
        "fp32_auc": 0.7978,
        "int8_auc": 0.79777,
        "flip_fp32_auc": 0.8074,
        "flip_int8_auc": 0.807405,
        "fp32_parity_policy_version": "phase8b_v1",
        "fp32_phase8b_parity_passed": True,
        "fp32_active_policy_passed": True,
        "fp32_full_fidelity_completed": True,
        "fp32_full_fidelity_passed": True,
        "diagnostic": False,
        "numerical_validation_approved": True,
        "production_approved": False,
        "target_laptop_latency_approved": False,
    }
    (bundle_dir / "model_bundle_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (bundle_dir / "validated.json").write_text(json.dumps(receipt), encoding="utf-8")
    return bundle_dir


def _make_valid_zip(zip_path: Path, sha_path: Path, prefix: str = "MEViT-Offline-App", extra: dict[str, bytes] | None = None) -> None:
    files = {"start_windows.bat": b"@echo off\n", "app/streamlit_app.py": b"# app\n"}
    if extra:
        files.update(extra)
    manifest = []
    with zipfile.ZipFile(zip_path, "w") as zf:
        for rel, data in files.items():
            zf.writestr(f"{prefix}/{rel}", data)
            manifest.append(f"{sha256(data).hexdigest()}  {rel}")
        zf.writestr(f"{prefix}/SHA256_MANIFEST.txt", ("\n".join(manifest) + "\n").encode("utf-8"))
    sha_path.write_text(f"{sha256(zip_path.read_bytes()).hexdigest()}  {zip_path.name}\n", encoding="utf-8")


# 1. Missing packaged launcher dependencies
def test_missing_packaged_launcher_dependency_detected(tmp_path):
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    (pkg_dir / "benchmark_windows.bat").write_text('@echo off\npython scripts\\run_final_benchmark.py\n', encoding="utf-8")
    (pkg_dir / "run_tests_windows.bat").write_text('@echo off\npython -m pytest tests/test_phase10_acceptance.py\n', encoding="utf-8")
    errs = pkg.check_launcher_references(pkg_dir)
    assert any("scripts/run_final_benchmark.py" in e for e in errs)
    assert any("tests/test_phase10_acceptance.py" in e for e in errs)


# 2. Extraction outside the repository + privacy scan
def test_validate_package_extracts_outside_repo_and_catches_privacy_leaks(tmp_path):
    z = tmp_path / "bad.zip"
    s = tmp_path / "bad_SHA256.txt"
    _make_valid_zip(z, s, extra={"data/local_outputs.db": b"sqlite", "app/leak.py": b'TOKEN = "ghp_' + b"a" * 24 + b'"'})
    res = pkg.validate_package_archive(z, "MEViT-Offline-App", repo_root=REPO_ROOT, sha256_file=s)
    assert res["valid"] is False
    assert any("Forbidden file suffix" in e for e in res["errors"])
    assert any("github_token" in e for e in res["errors"])

    z_ok = tmp_path / "ok.zip"
    s_ok = tmp_path / "ok_SHA256.txt"
    _make_valid_zip(z_ok, s_ok)
    ok_res = pkg.validate_package_archive(z_ok, "MEViT-Offline-App", repo_root=REPO_ROOT, sha256_file=s_ok)
    assert ok_res["valid"] is True, ok_res["errors"]


# 3. Missing, stale, incomplete, and valid browser evidence
def test_browser_evidence_states(tmp_path):
    missing = rc._check_browser_evidence(tmp_path / "nope.json", "abc123")
    assert missing["status"] == "PENDING"

    ev = tmp_path / "browser.json"
    ev.write_text(json.dumps({
        "commit_sha": "old_sha",
        "verification_date": "2026-12-29",
        "result": "PASS",
        "evidence_complete": True,
        "environment": "Win11 Chrome",
        "app_version": "1.0",
    }), encoding="utf-8")
    stale = rc._check_browser_evidence(ev, "new_sha")
    assert stale["status"] == "PENDING" and stale.get("reason") == "stale_commit_sha"

    ev.write_text(json.dumps({
        "commit_sha": "new_sha",
        "verification_date": "2026-12-29",
        "result": "PASS",
        "evidence_complete": False,
        "environment": "Win11 Chrome",
        "app_version": "1.0",
    }), encoding="utf-8")
    assert rc._check_browser_evidence(ev, "new_sha")["status"] == "PENDING"

    ev.write_text(json.dumps({
        "commit_sha": "new_sha",
        "verification_date": "2026-12-29",
        "result": "PASS",
        "evidence_complete": True,
        "environment": "Win11 Chrome",
        "app_version": "1.0",
    }), encoding="utf-8")
    assert rc._check_browser_evidence(ev, "new_sha")["status"] == "PASS"


# 4. Missing / unconfirmed / manual physical Wi-Fi-off evidence
def test_physical_offline_evidence_requires_explicit_confirmation(tmp_path):
    ev = tmp_path / "phys.json"
    assert rc._check_physical_offline_evidence(ev, "sha1")["status"] == "PENDING"

    with pytest.raises(ValueError):
        vo.record_physical_offline_evidence(evidence_path=ev, confirmed=False, result="PASS", checklist_completed=True)
    with pytest.raises(ValueError):
        vo.record_physical_offline_evidence(evidence_path=ev, confirmed=True, result="PASS", checklist_completed=False)

    rec = vo.record_physical_offline_evidence(
        evidence_path=ev,
        confirmed=True,
        result="PASS",
        environment="i5-1135G7 Win11 Airplane Mode",
        checklist_completed=True,
    )
    assert rc._check_physical_offline_evidence(ev, rec["commit_sha"])["status"] == "PASS"
    assert rc._check_physical_offline_evidence(ev, "different_sha")["status"] == "PENDING"


# 5. Incorrect deployment ZIP checksum fails verification
def test_wrong_zip_checksum_fails_release_check(tmp_path):
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    app_z = dist_dir / "MEViT_Offline_App_v1.0.zip"
    app_s = dist_dir / "MEViT_Offline_App_v1.0_SHA256.txt"
    acc_z = dist_dir / "MEViT_Offline_Acceptance_v1.0.zip"
    acc_s = dist_dir / "MEViT_Offline_Acceptance_v1.0_SHA256.txt"
    _make_valid_zip(app_z, app_s)
    _make_valid_zip(acc_z, acc_s, prefix="MEViT-Offline-Acceptance")
    app_s.write_text("0" * 64 + "  MEViT_Offline_App_v1.0.zip\n", encoding="utf-8")
    res = rc._check_packaging_integrity(dist_dir)
    assert res["status"] == "FAIL"
    assert res["app_package"]["status"] == "FAIL"
    assert res["acceptance_package"]["status"] == "PASS"


# 6. Synthetic benchmark cannot certify real-image target latency
def test_synthetic_benchmark_cannot_certify_target_cpu():
    f1 = bench.evaluate_certification_flags(is_target_cpu=True, synthetic_pipeline_passed=True, real_image_benchmark_passed=False)
    assert f1["synthetic_pipeline_passed"] is True
    assert f1["real_image_benchmark_passed"] is False
    assert f1["target_hardware_verified"] is False
    assert f1["target_i5_1135g7_certified"] is False

    f2 = bench.evaluate_certification_flags(is_target_cpu=False, synthetic_pipeline_passed=True, real_image_benchmark_passed=True)
    assert f2["target_hardware_verified"] is False

    f3 = bench.evaluate_certification_flags(is_target_cpu=True, synthetic_pipeline_passed=True, real_image_benchmark_passed=True)
    assert f3["target_hardware_verified"] is True


# 7. Missing real-image samples produce PENDING
def test_real_image_benchmark_missing_samples_is_pending(tmp_path):
    empty_dir = tmp_path / "real"
    empty_dir.mkdir()
    res = bench.run_real_image_benchmark(
        eng=None,  # type: ignore[arg-type]
        cropper=None,  # type: ignore[arg-type]
        images_dir=empty_dir,
        min_images=20,
        use_tta=True,
        detector_backend="haar",
        int8_sha256="a" * 64,
        cpu_model="Intel Core i5-1135G7",
    )
    assert res["status"] == "PENDING"
    assert res["actual_inputs"] == 0
    assert res["passed"] is False


# 8. Invalid metric references fail validation
def test_invalid_metrics_reference_fails(tmp_path):
    good = json.loads((REPO_ROOT / "docs" / "METRICS_REFERENCE.json").read_text(encoding="utf-8"))
    good_p = tmp_path / "good.json"
    good_p.write_text(json.dumps(good), encoding="utf-8")
    assert rc.validate_metrics_reference(good_p)["status"] == "PASS"

    bad = json.loads(json.dumps(good))
    bad["dataset"]["real"] += 1  # breaks real + fake == total
    bad["phase8b_onnx_validation"]["int8_vs_fp32_validation"]["flip_tta_auc_delta_pp"] = 0.5
    bad_p = tmp_path / "bad.json"
    bad_p.write_text(json.dumps(bad), encoding="utf-8")
    res = rc.validate_metrics_reference(bad_p)
    assert res["status"] == "FAIL"
    assert len(res["errors"]) >= 2


# 9. NO_FACE acceptance independence from SQLite access
def test_no_face_status_independent_from_sqlite_status(tmp_path):
    bdir = _write_min_bundle(tmp_path / "bundle")
    off = tmp_path / "offline.json"
    off.write_text(json.dumps({
        "automated_network_blocked_status": "PASS",
        "checks": {
            "sqlite_access": {"status": "PASS"},
            "no_face_handling": {"status": "FAIL"},
            "torch_free_after_run": {"status": "PASS"},
            "image_inference": {"status": "PASS"},
            "video_sampling": {"status": "PASS"},
            "explanations": {"status": "PASS"},
            "pdf_generation": {"status": "PASS"},
        },
    }), encoding="utf-8")
    rep = rc.evaluate_release_readiness(
        repo_root=REPO_ROOT,
        bundle_dir=bdir,
        offline_report_path=off,
        browser_evidence_path=tmp_path / "no_browser.json",
        physical_offline_path=tmp_path / "no_phys.json",
        local_eval_path=tmp_path / "no_eval.json",
        benchmark_path=tmp_path / "no_bench.json",
        dist_dir=tmp_path / "empty_dist",
        expected_commit_sha="deadbeef",
        write_outputs=False,
    )
    assert rep["checks"]["sqlite_workflow"]["status"] == "PASS"
    assert rep["checks"]["no_face_handling"]["status"] == "FAIL"
    assert rep["checks"]["browser_acceptance"]["status"] == "PENDING"
    assert rep["checks"]["physical_wifi_off_test"]["status"] == "PENDING"
    assert rep["flags"]["engineering_checks_passed"] is False


# 10. Separate App vs Acceptance package allowlists
def test_app_package_excludes_broken_test_and_benchmark_launchers():
    assert "benchmark_windows.bat" not in pkg.APP_FILES
    assert "run_tests_windows.bat" not in pkg.APP_FILES
    assert "benchmark_windows.bat" in pkg.ACCEPTANCE_EXTRA_FILES
    assert "run_tests_windows.bat" in pkg.ACCEPTANCE_EXTRA_FILES
    assert "scripts/run_final_benchmark.py" in pkg.ACCEPTANCE_EXTRA_FILES
    assert "scripts/verify_offline.py" in pkg.ACCEPTANCE_EXTRA_FILES
