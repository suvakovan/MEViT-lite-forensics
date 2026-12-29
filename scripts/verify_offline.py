"""Automated offline verification suite (simulated external-network block).

Distinguishes clearly between:
1. Automated network-blocked verification inside this Python process (allows 127.0.0.1/::1).
2. Physical Wi-Fi-disconnected verification on the target Windows laptop (manual PENDING check).

Never modifies Windows networking, firewall, or proxy settings.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FORBIDDEN_IMPORTS = ("torch", "torchvision", "timm", "albumentations", "transformers", "tensorflow")
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_localhost(addr: Any) -> bool:
    if isinstance(addr, tuple) and addr:
        return str(addr[0]).lower() in LOCAL_HOSTS
    return False


def run_offline_verification(out_path: Path | None = None) -> dict[str, Any]:
    blocked_attempts: list[str] = []
    real_create_connection = socket.create_connection
    real_getaddrinfo = socket.getaddrinfo

    def _guarded_create_connection(address, *args, **kwargs):
        if not _is_localhost(address):
            blocked_attempts.append(f"create_connection:{address!r}")
            raise OSError(f"External network blocked by verify_offline: {address!r}")
        return real_create_connection(address, *args, **kwargs)

    def _guarded_getaddrinfo(host, *args, **kwargs):
        if host is not None and str(host).lower() not in LOCAL_HOSTS:
            blocked_attempts.append(f"getaddrinfo:{host!r}")
            raise socket.gaierror(f"External DNS blocked by verify_offline: {host!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    checks: dict[str, dict[str, Any]] = {}
    t_start = time.perf_counter()

    socket.create_connection = _guarded_create_connection
    socket.getaddrinfo = _guarded_getaddrinfo
    try:
        # 1. Runtime imports + zero forbidden packages
        import src.data.face_crop as fc_mod
        import src.data.media as media_mod
        import src.db.db_helper as db_mod
        import src.explain.gradcam_ela as cam_mod
        import src.explain.integrity as int_mod
        import src.explain.verdict as verdict_mod
        import src.export.onnx_inference as inf_mod
        import src.report.pdf_generator as pdf_mod

        loaded_forbidden = [
            m for m in FORBIDDEN_IMPORTS if m in sys.modules or any(k.startswith(m + ".") for k in sys.modules)
        ]
        checks["torch_free_imports"] = {
            "status": "PASS" if not loaded_forbidden else "FAIL",
            "forbidden_loaded": loaded_forbidden,
        }

        # 2. Bundle verification & model loading
        bdir = inf_mod.resolve_bundle_dir(ROOT)
        bundle = inf_mod.load_and_verify_deployment_bundle(bdir, project_root=ROOT)
        checks["bundle_verification"] = {
            "status": "PASS" if bundle["ready"] else ("PENDING" if bundle["status"] == "missing" else "FAIL"),
            "bundle_status": bundle["status"],
            "production_approved": bundle["production_approved"],
            "errors": bundle["errors"],
        }

        # 3. Synthetic image inference, activation heatmap, ELA, PDF, SQLite
        rng = np.random.default_rng(7)
        crop = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
        raw_buf = BytesIO()
        Image.fromarray(crop).save(raw_buf, format="PNG")
        raw_bytes = raw_buf.getvalue()
        digest = int_mod.compute_sha256_bytes(raw_bytes)
        meta = int_mod.inspect_metadata(raw_bytes, "offline_probe.png")

        if bundle["ready"]:
            with inf_mod.ONNXDeepfakeEngine(bundle["model_path"], meta_path=bundle["meta_path"], intra_threads=4) as engine:
                pred = engine.predict_crop(crop, use_tta=True)
                providers = engine.session.get_providers()
            act = cam_mod.generate_activation_cam_overlay(crop, pred["feature_maps"])
            ela_img = cam_mod.generate_ela_map(crop, jpeg_quality=90, out_size=224)
            imgs = [cam_mod.png(crop), cam_mod.png(act), cam_mod.png(ela_img)]
            checks["image_inference"] = {
                "status": "PASS" if providers == ["CPUExecutionProvider"] and pred["verdict"] in ("REAL", "FAKE") else "FAIL",
                "providers": providers,
                "verdict": pred["verdict"],
                "latency_ms": round(pred["latency_ms"], 2),
            }
            checks["explanations"] = {
                "status": "PASS" if act.shape == (224, 224, 3) and ela_img.shape == (224, 224, 3) else "FAIL",
                "activation_shape": list(act.shape),
                "ela_shape": list(ela_img.shape),
            }
            pres = verdict_mod.evaluate_score_presentation(pred["fake_probability"], pred["threshold_used"])
            pdf_bytes = pdf_mod.generate_forensic_pdf(
                filename="offline_probe.png",
                sha256=digest,
                metadata=meta,
                verdict=pred["verdict"],
                fake_probability=pred["fake_probability"],
                threshold_used=pred["threshold_used"],
                model_version=pred["model_version"],
                record_id=1,
                media_type="PNG Image",
                tta_enabled=True,
                frames_analyzed=1,
                frames_sampled=1,
                inference_latency_ms=pred["latency_ms"],
                total_latency_ms=pred["latency_ms"],
                detector_backend="haar",
                images=imgs,
            )
            checks["pdf_generation"] = {
                "status": "PASS" if pdf_bytes.startswith(b"%PDF") else "FAIL",
                "size_bytes": len(pdf_bytes),
                "display_status": pres["display_status"],
            }
        else:
            checks["image_inference"] = {"status": "PENDING", "reason": "Bundle missing"}
            checks["explanations"] = {"status": "PENDING", "reason": "Bundle missing"}
            checks["pdf_generation"] = {"status": "PENDING", "reason": "Bundle missing"}

        # 4. Face detector initialization (Haar offline) + independent NO_FACE handling
        with fc_mod.FaceCropper(backend="haar") as cropper:
            det = cropper.crop_face(crop, scale=1.3, out_size=224)
            blank_img = np.zeros((224, 224, 3), dtype=np.uint8)
            blank_det = cropper.crop_face(blank_img, scale=1.3, out_size=224)
        checks["face_detector_offline"] = {
            "status": "PASS" if "face_detected" in det else "FAIL",
            "backend": "haar",
        }
        with tempfile.TemporaryDirectory() as td_nf:
            tp_nf = Path(td_nf)
            nf_rid = db_mod.save_maps("blank_no_face.png", int_mod.compute_sha256_bytes(b"blank"), "NO_FACE", None, None, None, root=tp_nf)
            nf_rows = db_mod.list_recent_outputs(limit=1, db_path=tp_nf / "data/local_outputs.db")
            nf_ok = (
                blank_det.get("face_detected") is False
                and blank_det.get("crop_rgb") is None
                and float(blank_det.get("confidence", -1.0)) == 0.0
                and len(nf_rows) == 1
                and nf_rows[0]["id"] == nf_rid
                and nf_rows[0]["verdict"] == "NO_FACE"
                and nf_rows[0]["fake_probability"] is None
            )
            checks["no_face_handling"] = {
                "status": "PASS" if nf_ok else "FAIL",
                "face_detected": blank_det.get("face_detected"),
                "crop_is_none": blank_det.get("crop_rgb") is None,
                "stored_probability_is_none": (nf_rows[0]["fake_probability"] is None) if nf_rows else None,
            }

        # 5. Video sampling offline (synthetic in-memory MP4 via PyAV)
        try:
            import av

            vbuf = BytesIO()
            with av.open(vbuf, "w", format="mp4") as container:
                stream = container.add_stream("mpeg4", rate=10)
                stream.width = stream.height = 64
                stream.pix_fmt = "yuv420p"
                for i in range(6):
                    container.mux(stream.encode(av.VideoFrame.from_ndarray(np.full((64, 64, 3), i * 30, np.uint8), format="rgb24")))
                container.mux(stream.encode())
            vsamp = media_mod.sample_video_bytes(vbuf.getvalue(), num_frames=8)
            checks["video_sampling"] = {
                "status": "PASS" if len(vsamp["frames"]) == 6 else "FAIL",
                "sampled_frames": len(vsamp["frames"]),
                "decoder": vsamp["decoder"],
            }
        except Exception as exc:
            checks["video_sampling"] = {"status": "FAIL", "error": str(exc)}

        # 6. Isolated SQLite workflow
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            rid = db_mod.save_maps("offline_probe.png", digest, "NO_FACE", None, None, None, root=tp)
            rows = db_mod.list_recent_outputs(limit=5, db_path=tp / "data/local_outputs.db")
            checks["sqlite_access"] = {
                "status": "PASS" if len(rows) == 1 and rows[0]["id"] == rid and rows[0]["fake_probability"] is None else "FAIL",
            }

        # 7. Streamlit AppTest startup with external network blocked
        try:
            from streamlit.testing.v1 import AppTest

            at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"))
            at.run(timeout=45)
            checks["streamlit_startup"] = {
                "status": "PASS" if not at.exception else "FAIL",
                "exception": str(at.exception) if at.exception else None,
            }
        except Exception as exc:
            checks["streamlit_startup"] = {"status": "FAIL", "error": str(exc)}

        # Re-check forbidden imports after full pipeline + Streamlit startup
        loaded_after = [
            m for m in FORBIDDEN_IMPORTS if m in sys.modules or any(k.startswith(m + ".") for k in sys.modules)
        ]
        checks["torch_free_after_run"] = {
            "status": "PASS" if not loaded_after else "FAIL",
            "forbidden_loaded": loaded_after,
        }
    finally:
        socket.create_connection = real_create_connection
        socket.getaddrinfo = real_getaddrinfo

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    any_fail = any(c["status"] == "FAIL" for c in checks.values())
    all_pass = all(c["status"] == "PASS" for c in checks.values()) and not blocked_attempts

    report = {
        "schema_version": 1,
        "verification_type": "automated_network_blocked_simulation",
        "automated_network_blocked_status": "PASS" if all_pass else ("FAIL" if any_fail or blocked_attempts else "PENDING"),
        "physical_wifi_off_status": "PENDING",
        "physical_wifi_off_note": (
            "Physical Wi-Fi-disconnected testing on the target Windows laptop must be performed manually "
            "and is never certified by a simulated socket guard."
        ),
        "external_network_attempts": blocked_attempts,
        "elapsed_ms": round(elapsed_ms, 1),
        "checks": checks,
        "manual_wifi_off_checklist": [
            "Disconnect Wi-Fi and Ethernet (enable Airplane Mode) on the Windows laptop.",
            "Run start_windows.bat (or the clean CPU venv launch command) and open http://127.0.0.1:8501.",
            "Confirm sidebar shows Model Ready, Offline CPU, INT8, Academic Demonstration Mode.",
            "Upload a local authorized portrait image, click Analyze Media, confirm all 3 evidence images render.",
            "Click Generate Report, confirm PDF saves under outputs/pdf/, then click Download PDF.",
            "Upload a local short MP4 video, confirm per-frame scores chart and highest-scoring evidence frame render.",
            "Upload a no-face image, confirm NO_FACE verdict with NULL probability and no errors.",
            "Confirm Scan History preserves records across browser refresh.",
        ],
    }

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _current_git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        return "unknown"


def record_physical_offline_evidence(
    *,
    evidence_path: Path,
    confirmed: bool,
    result: str = "PASS",
    environment: str = "",
    tester_note: str = "",
    checklist_completed: bool = False,
) -> dict[str, Any]:
    """Record explicit manual physical Wi-Fi-off verification evidence.

    Never manufactures evidence: requires confirmed=True and checklist_completed=True
    for PASS.
    """
    if not confirmed:
        raise ValueError("Manual confirmation (--confirm-manual-wifi-off) is required to record physical offline evidence.")
    if result not in ("PASS", "FAIL"):
        raise ValueError(f"Result must be PASS or FAIL, got {result!r}")
    if result == "PASS" and not checklist_completed:
        raise ValueError("PASS requires --checklist-completed confirming all manual checklist items passed.")

    payload = {
        "schema_version": 1,
        "evidence_type": "manual_physical_wifi_off",
        "manual_confirmation": True,
        "checklist_completed": bool(checklist_completed),
        "result": result,
        "commit_sha": _current_git_sha(),
        "verification_date": datetime.now(timezone.utc).isoformat(),
        "environment": environment or f"Python {sys.version.split()[0]} ({sys.platform})",
        "tester_note": tester_note,
    }
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "acceptance_outputs" / "offline_verification.json")
    p.add_argument("--record-physical-offline", action="store_true", help="Record explicit manual Wi-Fi-off evidence.")
    p.add_argument("--confirm-manual-wifi-off", action="store_true", help="Explicit confirmation that Wi-Fi/Ethernet were physically disconnected.")
    p.add_argument("--checklist-completed", action="store_true", help="Confirm all manual checklist steps were completed.")
    p.add_argument("--result", choices=["PASS", "FAIL"], default="PASS")
    p.add_argument("--environment", default="")
    p.add_argument("--tester-note", default="")
    p.add_argument("--evidence-file", type=Path, default=ROOT / "acceptance_outputs" / "physical_offline_verification.json")
    args = p.parse_args()

    if args.record_physical_offline:
        if not args.confirm_manual_wifi_off:
            print("ERROR: Refusing to record physical offline evidence without --confirm-manual-wifi-off.", file=sys.stderr)
            return 2
        if args.result == "PASS" and not args.checklist_completed:
            print("ERROR: Refusing to record PASS without --checklist-completed.", file=sys.stderr)
            return 2
        rec = record_physical_offline_evidence(
            evidence_path=args.evidence_file,
            confirmed=args.confirm_manual_wifi_off,
            result=args.result,
            environment=args.environment,
            tester_note=args.tester_note,
            checklist_completed=args.checklist_completed,
        )
        print(json.dumps(rec, indent=2))
        return 0

    rep = run_offline_verification(out_path=args.out)
    print(json.dumps(rep, indent=2))
    return 0 if rep["automated_network_blocked_status"] != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
