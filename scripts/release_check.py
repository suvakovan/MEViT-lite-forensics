"""Independent Phase 10B evidence-based release readiness checker.

Status values: PASS, FAIL, PENDING.
Rules:
- Never hardcode browser_acceptance or physical_wifi_off_test as PASS.
- Missing, incomplete, unconfirmed, or stale evidence produces PENDING.
- Verify actual ZIP SHA-256 checksums against sidecar *_SHA256.txt files and archive CRC.
- Validate docs/METRICS_REFERENCE.json required keys and arithmetic consistency.
- Check no_face_handling independently from sqlite_access.
- Require real-image benchmark (>= 20 authorized face images) on target Intel Core i5-1135G7
  before setting target_hardware_verified=True; synthetic benchmarks never certify target latency.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from typing import Any
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.export.onnx_inference import load_and_verify_deployment_bundle, resolve_bundle_dir

REQUIRED_METRIC_SECTIONS = (
    "architecture",
    "dataset",
    "training",
    "phase7_independent_test_ffpp",
    "calibration_phase7_ffpp_val_only",
    "phase8b_onnx_validation",
)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None
    return None


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _current_git_sha(repo_root: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True).strip()
    except Exception:
        return None


def _git_clean_safety(repo_root: Path) -> dict[str, Any]:
    try:
        tracked = subprocess.check_output(["git", "ls-files"], cwd=str(repo_root), text=True).splitlines()
        bad = [
            f
            for f in tracked
            if not f.endswith("/.gitkeep")
            and (
                f.endswith((".onnx", ".pt", ".pt.gz", ".pth", ".db", ".sqlite", ".zip", ".pem", ".key"))
                or f.startswith(("checkpoints/onnx/", "outputs/", "dist/", "wheelhouse/", "local_acceptance/"))
            )
        ]
        return {"status": "PASS" if not bad else "FAIL", "forbidden_tracked_files": bad}
    except Exception as exc:
        return {"status": "PENDING", "reason": str(exc)}


def _check_browser_evidence(path: Path, expected_sha: str | None) -> dict[str, Any]:
    data = _read_json_if_exists(path)
    if data is None:
        return {"status": "PENDING", "note": f"Missing browser verification evidence: {path.name}"}

    required_keys = ("commit_sha", "verification_date", "result", "evidence_complete", "environment", "app_version")
    missing = [k for k in required_keys if k not in data or data[k] in (None, "")]
    if missing:
        return {"status": "PENDING", "note": f"Incomplete browser evidence; missing={missing}"}
    if data.get("evidence_complete") is not True:
        return {"status": "PENDING", "note": "Browser evidence marked incomplete (evidence_complete != true)."}
    if data.get("result") == "FAIL":
        return {"status": "FAIL", "commit_sha": data["commit_sha"], "verification_date": data["verification_date"]}
    if data.get("result") != "PASS":
        return {"status": "PENDING", "note": f"Unexpected browser evidence result: {data.get('result')!r}"}
    if expected_sha and str(data["commit_sha"]).strip() != expected_sha:
        return {
            "status": "PENDING",
            "reason": "stale_commit_sha",
            "evidence_commit_sha": data["commit_sha"],
            "current_commit_sha": expected_sha,
            "note": "Browser evidence was recorded for an older commit SHA; re-run verification on current HEAD.",
        }
    return {
        "status": "PASS",
        "commit_sha": data["commit_sha"],
        "verification_date": data["verification_date"],
        "environment": data["environment"],
        "app_version": data["app_version"],
    }


def _check_physical_offline_evidence(path: Path, expected_sha: str | None) -> dict[str, Any]:
    data = _read_json_if_exists(path)
    if data is None:
        return {
            "status": "PENDING",
            "note": (
                "No manual physical Wi-Fi-off evidence recorded. After completing docs/OFFLINE_OPERATION.md "
                "checklist, run: python scripts/verify_offline.py --record-physical-offline "
                "--confirm-manual-wifi-off --checklist-completed"
            ),
        }

    required_keys = ("manual_confirmation", "verification_date", "commit_sha", "result", "environment", "checklist_completed")
    missing = [k for k in required_keys if k not in data or data[k] in (None, "")]
    if missing:
        return {"status": "PENDING", "note": f"Incomplete physical offline evidence; missing={missing}"}
    if data.get("manual_confirmation") is not True:
        return {"status": "PENDING", "note": "Explicit manual confirmation is false/missing."}
    if data.get("result") == "FAIL":
        return {"status": "FAIL", "commit_sha": data["commit_sha"], "verification_date": data["verification_date"]}
    if data.get("result") != "PASS":
        return {"status": "PENDING", "note": f"Unexpected physical offline result: {data.get('result')!r}"}
    if data.get("checklist_completed") is not True:
        return {"status": "PENDING", "note": "Manual Wi-Fi-off checklist not marked completed."}
    if expected_sha and str(data["commit_sha"]).strip() != expected_sha:
        return {
            "status": "PENDING",
            "reason": "stale_commit_sha",
            "evidence_commit_sha": data["commit_sha"],
            "current_commit_sha": expected_sha,
            "note": "Physical Wi-Fi-off evidence is stale for current commit SHA.",
        }
    return {
        "status": "PASS",
        "commit_sha": data["commit_sha"],
        "verification_date": data["verification_date"],
        "environment": data["environment"],
    }


def _verify_single_archive(zip_path: Path, sha_path: Path) -> dict[str, Any]:
    if not zip_path.is_file():
        return {"status": "PENDING", "note": f"Archive missing: {zip_path.name}"}
    if not sha_path.is_file():
        return {"status": "FAIL", "note": f"Sidecar checksum missing: {sha_path.name}"}
    parts = sha_path.read_text(encoding="utf-8").strip().split(None, 1)
    if not parts or len(parts[0]) != 64 or not all(c in "0123456789abcdefABCDEF" for c in parts[0]):
        return {"status": "FAIL", "note": f"Malformed checksum file: {sha_path.name}"}
    expected_sha = parts[0].lower()
    actual_sha = _sha256_file(zip_path).lower()
    if actual_sha != expected_sha:
        return {"status": "FAIL", "expected_sha256": expected_sha, "actual_sha256": actual_sha, "note": "ZIP SHA-256 mismatch"}
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                return {"status": "FAIL", "note": f"Corrupt member in archive: {bad}"}
            has_manifest = any(n.endswith("/SHA256_MANIFEST.txt") or n == "SHA256_MANIFEST.txt" for n in zf.namelist())
            if not has_manifest:
                return {"status": "FAIL", "note": "Archive missing SHA256_MANIFEST.txt"}
    except Exception as exc:
        return {"status": "FAIL", "note": f"Invalid ZIP archive: {exc}"}
    return {"status": "PASS", "sha256": actual_sha, "bytes": zip_path.stat().st_size}


def _check_packaging_integrity(dist_dir: Path) -> dict[str, Any]:
    app = _verify_single_archive(dist_dir / "MEViT_Offline_App_v1.0.zip", dist_dir / "MEViT_Offline_App_v1.0_SHA256.txt")
    acc = _verify_single_archive(dist_dir / "MEViT_Offline_Acceptance_v1.0.zip", dist_dir / "MEViT_Offline_Acceptance_v1.0_SHA256.txt")
    statuses = [app["status"], acc["status"]]
    overall = "FAIL" if "FAIL" in statuses else ("PENDING" if "PENDING" in statuses else "PASS")
    return {"status": overall, "app_package": app, "acceptance_package": acc}


def validate_metrics_reference(metrics_path: Path, calibration: dict[str, Any] | None = None) -> dict[str, Any]:
    data = _read_json_if_exists(metrics_path)
    if data is None:
        return {"status": "FAIL", "errors": [f"Missing or invalid JSON: {metrics_path.name}"]}

    errors: list[str] = []
    for sec in REQUIRED_METRIC_SECTIONS:
        if sec not in data or not isinstance(data[sec], dict):
            errors.append(f"Missing required section: {sec}")
    if errors:
        return {"status": "FAIL", "errors": errors}

    ds = data["dataset"]
    splits = ds.get("splits", {})
    gens = ds.get("ai_generators", {})
    try:
        total = int(ds["total_images"])
        real = int(ds["real"])
        fake = int(ds["fake"])
        ffpp = int(ds["ffpp_crops"])
        ai = int(ds["ai_generated_crops"])
        if real + fake != total:
            errors.append(f"dataset.real ({real}) + dataset.fake ({fake}) != total_images ({total})")
        if ffpp + ai != total:
            errors.append(f"dataset.ffpp_crops ({ffpp}) + ai_generated_crops ({ai}) != total_images ({total})")
        if int(splits["train_total"]) + int(splits["val_total"]) + int(splits["test_total"]) != total:
            errors.append("dataset.splits train+val+test != total_images")
        if int(splits["ffpp_val"]) + int(splits["ai_val"]) != int(splits["val_total"]):
            errors.append("dataset.splits ffpp_val + ai_val != val_total")
        if int(splits["ffpp_test"]) + int(splits["ai_test"]) != int(splits["test_total"]):
            errors.append("dataset.splits ffpp_test + ai_test != test_total")
        if int(splits["ai_train"]) + int(splits["ai_val"]) + int(splits["ai_test"]) != ai:
            errors.append("dataset.splits ai_train+ai_val+ai_test != ai_generated_crops")
        if sum(int(v) for v in gens.values()) != ai:
            errors.append("dataset.ai_generators sum != ai_generated_crops")
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"Invalid dataset metric fields: {exc}")

    p8 = data["phase8b_onnx_validation"]
    iv = p8.get("int8_vs_fp32_validation", {})
    try:
        sp_diff = abs(float(iv["single_pass_fp32_auc_pct"]) - float(iv["single_pass_int8_auc_pct"]))
        if abs(sp_diff - float(iv["single_pass_auc_delta_pp"])) > 0.001:
            errors.append("single_pass_auc_delta_pp inconsistent with FP32/INT8 AUCs")
        tta_diff = abs(float(iv["flip_tta_fp32_auc_pct"]) - float(iv["flip_tta_int8_auc_pct"]))
        if abs(tta_diff - float(iv["flip_tta_auc_delta_pp"])) > 0.001:
            errors.append("flip_tta_auc_delta_pp inconsistent with FP32/INT8 AUCs")
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"Invalid Phase 8B AUC comparison fields: {exc}")

    cal_ref = data["calibration_phase7_ffpp_val_only"]
    for k in ("single_pass_image", "single_pass_video", "flip_tta_image", "flip_tta_video"):
        val = cal_ref.get(k)
        if not isinstance(val, (int, float)) or not (0.0 < float(val) < 1.0):
            errors.append(f"Invalid calibration threshold {k}={val!r}")
    if calibration:
        mapping = {
            "single_pass_image": calibration.get("single_pass", {}).get("image"),
            "single_pass_video": calibration.get("single_pass", {}).get("video"),
            "flip_tta_image": calibration.get("flip_tta", {}).get("image"),
            "flip_tta_video": calibration.get("flip_tta", {}).get("video"),
        }
        for k, actual in mapping.items():
            if actual is not None and abs(float(actual) - float(cal_ref[k])) > 1e-9:
                errors.append(f"Calibration mismatch for {k}: metrics={cal_ref[k]} vs bundle={actual}")

    return {"status": "PASS" if not errors else "FAIL", "errors": errors}


def evaluate_release_readiness(
    *,
    repo_root: Path = ROOT,
    bundle_dir: Path | None = None,
    offline_report_path: Path | None = None,
    browser_evidence_path: Path | None = None,
    physical_offline_path: Path | None = None,
    local_eval_path: Path | None = None,
    benchmark_path: Path | None = None,
    dist_dir: Path | None = None,
    metrics_path: Path | None = None,
    expected_commit_sha: str | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    bdir = bundle_dir or resolve_bundle_dir(repo_root)
    bundle = load_and_verify_deployment_bundle(bdir, project_root=repo_root)
    offline_rep = _read_json_if_exists(offline_report_path or (repo_root / "acceptance_outputs" / "offline_verification.json"))
    local_eval = _read_json_if_exists(local_eval_path or (repo_root / "acceptance_outputs" / "local_sample_metrics.json"))
    bench_rep = _read_json_if_exists(benchmark_path or (repo_root / "benchmark_outputs" / "cpu_benchmark.json"))
    commit_sha = expected_commit_sha if expected_commit_sha is not None else _current_git_sha(repo_root)

    required_docs = (
        "README.md",
        "CHANGELOG.md",
        "docs/RESEARCH_RESULTS.md",
        "docs/METRICS_REFERENCE.json",
        "docs/EVALUATION_PROTOCOL.md",
        "docs/LIMITATIONS.md",
        "docs/ARCHITECTURE.md",
        "docs/APPLICATION_FLOW.md",
        "docs/INSTALLATION_WINDOWS.md",
        "docs/OFFLINE_OPERATION.md",
        "docs/TESTING.md",
        "docs/REPRODUCIBILITY.md",
        "docs/PRIVACY.md",
        "docs/TROUBLESHOOTING.md",
        "docs/RELEASE_CHECKLIST.md",
        "docs/PHASE10_COMPLETION_REPORT.md",
    )
    missing_docs = [d for d in required_docs if not (repo_root / d).is_file()]

    receipt = bundle.get("validated_receipt") or {}
    off_checks = (offline_rep or {}).get("checks") or {}

    synth_passed = bool(bench_rep and bench_rep.get("synthetic_pipeline_passed") is True)
    real_bench = (bench_rep or {}).get("real_image_benchmark") if bench_rep else None
    real_bench_status = (
        "PASS"
        if (bench_rep and bench_rep.get("real_image_benchmark_passed") is True)
        else (
            "FAIL"
            if (isinstance(real_bench, dict) and real_bench.get("status") == "FAIL")
            else "PENDING"
        )
    )
    target_hw_ok = bool(
        bench_rep
        and bench_rep.get("hardware", {}).get("is_target_i5_1135g7") is True
        and bench_rep.get("real_image_benchmark_passed") is True
        and bench_rep.get("target_hardware_verified") is True
    )

    checks: dict[str, dict[str, Any]] = {
        "model_integrity": {
            "status": "PASS" if bundle["ready"] else ("PENDING" if bundle["status"] == "missing" else "FAIL"),
            "detail": bundle["status"],
        },
        "calibration_consistency": {"status": "PASS" if (bundle.get("calibrated_thresholds") and bundle["ready"]) else "FAIL"},
        "numerical_validation_phase8b": {
            "status": "PASS" if receipt.get("fp32_phase8b_parity_passed") is True and receipt.get("fp32_full_fidelity_passed") is True else "FAIL"
        },
        "int8_auc_preservation": {"status": "PASS" if bundle["ready"] else "FAIL"},
        "torch_free_runtime": {"status": off_checks.get("torch_free_after_run", {}).get("status", "PENDING")},
        "image_inference": {"status": off_checks.get("image_inference", {}).get("status", "PENDING")},
        "video_sampling": {"status": off_checks.get("video_sampling", {}).get("status", "PENDING")},
        "no_face_handling": {"status": off_checks.get("no_face_handling", {}).get("status", "PENDING")},
        "heatmap_and_ela_rendering": {"status": off_checks.get("explanations", {}).get("status", "PENDING")},
        "sqlite_workflow": {"status": off_checks.get("sqlite_access", {}).get("status", "PENDING")},
        "pdf_generation": {"status": off_checks.get("pdf_generation", {}).get("status", "PENDING")},
        "offline_simulated_test": {"status": (offline_rep or {}).get("automated_network_blocked_status", "PENDING")},
        "physical_wifi_off_test": _check_physical_offline_evidence(
            physical_offline_path or (repo_root / "acceptance_outputs" / "physical_offline_verification.json"),
            commit_sha,
        ),
        "browser_acceptance": _check_browser_evidence(
            browser_evidence_path or (repo_root / "acceptance_outputs" / "browser_verification.json"),
            commit_sha,
        ),
        "synthetic_pipeline_benchmark": {
            "status": "PASS" if synth_passed else ("PENDING" if bench_rep is None else "FAIL"),
            "host_cpu": (bench_rep or {}).get("hardware", {}).get("cpu_model"),
            "note": "Synthetic probe only; never certifies target Intel Core i5-1135G7 latency.",
        },
        "real_image_benchmark": {
            "status": real_bench_status,
            "actual_inputs": real_bench.get("actual_inputs") if isinstance(real_bench, dict) else 0,
            "faces_detected": real_bench.get("faces_detected") if isinstance(real_bench, dict) else 0,
            "note": (
                real_bench.get("note")
                if isinstance(real_bench, dict) and real_bench.get("note")
                else "Requires >= 20 authorized real face images for target E2E latency certification."
            ),
        },
        "target_intel_i5_1135g7_benchmark": {
            "status": "PASS" if target_hw_ok else "PENDING",
            "note": "Requires real-image benchmark (>= 20 faces, P95 < 1000 ms) on Intel Core i5-1135G7.",
        },
        "real_world_sample_evaluation": {
            "status": (local_eval or {}).get("status", "PENDING"),
            "note": "No user-authorized local_acceptance/ dataset supplied yet."
            if (not local_eval or local_eval.get("status") == "PENDING")
            else "Completed.",
        },
        "packaging_integrity": _check_packaging_integrity(dist_dir or (repo_root / "dist")),
        "documentation_completeness": {"status": "PASS" if not missing_docs else "FAIL", "missing": missing_docs},
        "git_safety_and_secret_exclusion": _git_clean_safety(repo_root),
        "research_metric_consistency": validate_metrics_reference(
            metrics_path or (repo_root / "docs" / "METRICS_REFERENCE.json"),
            calibration=bundle.get("calibrated_thresholds"),
        ),
    }

    physical_ok = checks["physical_wifi_off_test"]["status"] == "PASS"
    prod_approved = bool(bundle.get("production_approved", False))
    eng_ok = all(
        checks[k]["status"] == "PASS"
        for k in (
            "model_integrity",
            "calibration_consistency",
            "numerical_validation_phase8b",
            "int8_auc_preservation",
            "torch_free_runtime",
            "image_inference",
            "video_sampling",
            "no_face_handling",
            "heatmap_and_ela_rendering",
            "sqlite_workflow",
            "pdf_generation",
            "offline_simulated_test",
            "packaging_integrity",
            "documentation_completeness",
            "git_safety_and_secret_exclusion",
            "research_metric_consistency",
        )
    )

    summary = {
        "schema_version": 2,
        "commit_sha": commit_sha,
        "flags": {
            "academic_demo_ready": bool(bundle["ready"] and eng_ok),
            "engineering_checks_passed": eng_ok,
            "synthetic_pipeline_passed": synth_passed,
            "real_image_benchmark_passed": real_bench_status == "PASS",
            "target_hardware_verified": target_hw_ok,
            "physical_offline_verified": physical_ok,
            "browser_acceptance_verified": checks["browser_acceptance"]["status"] == "PASS",
            "production_approved": prod_approved,
            "release_ready": bool(eng_ok and target_hw_ok and physical_ok and checks["browser_acceptance"]["status"] == "PASS" and prod_approved),
        },
        "checks": checks,
    }

    if write_outputs:
        out_dir = repo_root / "release_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "release_readiness.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        lines = [
            "# MEViT Release Readiness Matrix",
            "",
            f"- **Commit SHA:** `{commit_sha}`",
            "",
            "## Summary Flags",
            "",
            "| Flag | Value |",
            "| --- | --- |",
        ]
        for k, v in summary["flags"].items():
            lines.append(f"| `{k}` | `{v}` |")
        lines += ["", "## Individual Checks", "", "| Check | Status | Notes |", "| --- | --- | --- |"]
        for k, v in checks.items():
            note = v.get("note") or v.get("detail") or (f"missing={v['missing']}" if v.get("missing") else "")
            if not note and v.get("errors"):
                note = "; ".join(v["errors"])
            lines.append(f"| `{k}` | **{v['status']}** | {note} |")
        (out_dir / "release_readiness.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--no-write", action="store_true")
    args = p.parse_args()
    res = evaluate_release_readiness(write_outputs=not args.no_write)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
