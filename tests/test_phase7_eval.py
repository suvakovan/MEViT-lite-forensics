"""Offline synthetic tests for Phase 7 comprehensive evaluation (src/training/evaluate.py)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import shutil
import socket
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from src.data.augmentations import get_jpeg_stress_transform
from src.models.compact_mevit import CompactMEViT
from src.training import evaluate as ev


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Unexpected network or pretrained download attempt in Phase 7 tests")

    monkeypatch.setattr(socket.socket, "connect", fail)
    monkeypatch.setattr(socket, "getaddrinfo", fail)
    monkeypatch.setattr(torch.hub, "download_url_to_file", fail)


def _save_rgb_image(path: Path, color: tuple[int, int, int], size=(224, 224)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(sum(color) % 997)
    arr = np.clip(
        np.full((*size, 3), color, dtype=np.int16) + rng.integers(-12, 13, (*size, 3)),
        0,
        255,
    ).astype(np.uint8)
    Image.fromarray(arr).save(path, format="JPEG", quality=95)


def _write_combined_manifest(
    root: Path,
    *,
    include_methods=("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"),
    include_ai=True,
    leak_source=False,
    flux_in_val=False,
    mismatch_pair=False,
) -> Path:
    """Create a portable combined FF++ + AI manifest with 000/003 train, 100/101 val, 200/201 test."""
    rows: list[dict[str, str]] = []
    splits_cfg = [
        ("train", "000", "003", "000_003"),
        ("val", "100", "101", "100_101"),
        ("test", "200", "201", "200_201"),
    ]
    for split, v_real_a, v_real_b, v_fake in splits_cfg:
        for orig_id in (v_real_a, v_real_b):
            for frame_idx in (0, 1):
                for dom, comp in ((0, "c23"), (1, "c40")):
                    rel = f"{split}/{comp}/original/{orig_id}/frame_{frame_idx:06d}.jpg"
                    _save_rgb_image(root / rel, (40 + frame_idx * 10, 180, 70 + dom * 20))
                    rows.append(
                        dict(
                            image_path=rel,
                            label="0",
                            domain_id=str(dom),
                            split=split,
                            video_id=orig_id,
                            source_video_id=orig_id,
                            frame_index=str(frame_idx),
                            pair_id=f"original_{orig_id}_f{frame_idx:06d}",
                            compression=comp,
                            manipulation_method="original",
                            source="ffpp",
                            generator="original",
                        )
                    )
        for method in include_methods:
            for frame_idx in (0, 1):
                for dom, comp in ((0, "c23"), (1, "c40")):
                    rel = f"{split}/{comp}/{method}/{v_fake}/frame_{frame_idx:06d}.jpg"
                    _save_rgb_image(root / rel, (210 - frame_idx * 10, 50, 50 + dom * 20))
                    lbl = "0" if (mismatch_pair and split == "val" and method == include_methods[0] and frame_idx == 0 and dom == 1) else "1"
                    rows.append(
                        dict(
                            image_path=rel,
                            label=lbl,
                            domain_id=str(dom),
                            split=split,
                            video_id=v_fake,
                            source_video_id=v_fake.split("_")[0],
                            frame_index=str(frame_idx),
                            pair_id=f"{method}_{v_fake}_f{frame_idx:06d}",
                            compression=comp,
                            manipulation_method=method,
                            source="ffpp",
                            generator=method,
                        )
                    )

    if leak_source:
        rel = "test/c23/original/003/leak.jpg"
        _save_rgb_image(root / rel, (100, 100, 100))
        rows.append(
            dict(
                image_path=rel,
                label="0",
                domain_id="0",
                split="test",
                video_id="003",
                source_video_id="003",
                frame_index="9",
                pair_id="leak_003_f9",
                compression="c23",
                manipulation_method="original",
                source="ffpp",
                generator="original",
            )
        )

    if include_ai:
        ai_specs = [
            ("train", "FLUX1_dev", "ai_flux_dev_0.jpg"),
            ("val", "FLUX1_dev", "ai_flux_dev_val_0.jpg"),
            ("val", "SDXL", "ai_sdxl_val_0.jpg"),
            ("test", "FLUX1_pro", "ai_flux_pro_0.jpg"),
            ("test", "FLUX1_pro", "ai_flux_pro_1.jpg"),
        ]
        if flux_in_val:
            ai_specs.append(("val", "FLUX1_pro", "ai_flux_pro_illegal_val.jpg"))
        for idx, (split, gen, fname) in enumerate(ai_specs):
            rel = f"{split}/ai_generated/{fname}"
            _save_rgb_image(root / rel, (220, 30 + idx * 10, 40))
            rows.append(
                dict(
                    image_path=rel,
                    label="1",
                    domain_id="0",
                    split=split,
                    video_id=Path(fname).stem,
                    source_video_id=Path(fname).stem,
                    frame_index="0",
                    pair_id=f"{Path(fname).stem}_f000000",
                    compression="",
                    manipulation_method="ai_generated",
                    source="ai_generated",
                    generator=gen,
                )
            )

    csv_path = root / "mevit_combined_splits.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


@pytest.fixture(scope="module")
def b2_model_artifacts(tmp_path_factory):
    """Build a small offline CompactMEViT(efficientnet_b2) fixture once per module."""
    folder = tmp_path_factory.mktemp("b2_ckpt")
    torch.manual_seed(7)
    model = CompactMEViT("efficientnet_b2", pretrained=False, use_srm=True).eval()
    raw_ckpt = folder / "best_auc.pt"
    torch.save(model.state_dict(), raw_ckpt)
    meta_path = folder / "best_auc_metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "model_config": {"backbone": "efficientnet_b2", "use_srm": True, "image_size": 224},
                "best_epoch": 2,
                "best_auc": 0.75,
                "validation_metrics": {
                    "val_roc_auc": 0.75,
                    "val_accuracy": 0.70,
                    "c23_auc": 0.80,
                    "c40_auc": 0.70,
                    "mean_val_auc": 0.75,
                    "c23_video": {"roc_auc": 0.85},
                    "c40_video": {"roc_auc": 0.75},
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    history_path = folder / "training_history.json"
    history_path.write_text(
        json.dumps(
            [
                {
                    "epoch": 1,
                    "train_loss": 1.1,
                    "val_loss": 0.7,
                    "train_accuracy": 0.60,
                    "val_accuracy": 0.62,
                    "c23_auc": 0.72,
                    "c40_auc": 0.64,
                    "mean_val_auc": 0.68,
                    "best_epoch": 1,
                },
                {
                    "epoch": 2,
                    "train_loss": 0.8,
                    "val_loss": 0.5,
                    "train_accuracy": 0.74,
                    "val_accuracy": 0.70,
                    "c23_auc": 0.80,
                    "c40_auc": 0.70,
                    "mean_val_auc": 0.75,
                    "best_epoch": 2,
                },
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    return folder, raw_ckpt, meta_path, model.state_dict()


# 1. Evaluation module import without side effects.
def test_01_import_has_no_side_effects():
    code = (
        "import socket; "
        "socket.socket.connect = lambda *a, **k: (_ for _ in ()).throw(AssertionError('net')); "
        "import src.training.evaluate as m; "
        "assert hasattr(m, 'parse_args') and hasattr(m, 'run_evaluation')"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=Path.cwd(), capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


# 2-3. CLI parsing, defaults, and invalid CLI combinations.
def test_02_and_03_cli_defaults_and_invalid_combinations(tmp_path):
    ckpt = tmp_path / "ckpt.pt"
    csv_f = tmp_path / "manifest.csv"
    cal_f = tmp_path / "cal.json"
    ckpt.write_bytes(b"0")
    csv_f.write_text("image_path,label,domain_id,split,video_id,frame_index\n", encoding="utf-8")
    cal_f.write_text("{}", encoding="utf-8")

    args = ev.parse_args(["--checkpoint", str(ckpt), "--csv_path", str(csv_f)])
    assert args.batch_size == 32
    assert args.num_workers == 0
    assert args.device == "auto"
    assert args.seed == 42
    assert args.output_dir == Path("eval_outputs")
    assert args.exp_name == "mevit_b4_srm"
    assert args.low_fpr_target == pytest.approx(0.15)
    assert args.max_samples == 0
    assert args.backbone is None
    assert args.use_srm is None
    assert args.amp is False
    assert args.allow_unsafe_checkpoint is False

    help_res = subprocess.run(
        [sys.executable, "-m", "src.training.evaluate", "--help"],
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
    )
    assert help_res.returncode == 0 and "--checkpoint" in help_res.stdout

    bad_combos = [
        ["--val_only", "--test_only", "--calibration_path", str(cal_f)],
        ["--val_only", "--run_jpeg_sweep"],
        ["--val_only", "--calibration_path", str(cal_f)],
        ["--val_only", "--celebdf_csv", str(csv_f)],
        ["--test_only"],
        ["--calibration_path", str(cal_f)],
        ["--batch_size", "0"],
        ["--num_workers", "-1"],
        ["--low_fpr_target", "1.0"],
        ["--low_fpr_target", "0.0"],
        ["--max_samples", "-2"],
        ["--exp_name", "../escape"],
        ["--use_srm", "--no_srm"],
    ]
    for extra in bad_combos:
        with pytest.raises(SystemExit):
            ev.parse_args(["--checkpoint", str(ckpt), "--csv_path", str(csv_f), *extra])


# 4-8. Checkpoint formats (raw, wrapped, legacy, DataParallel, unsafe opt-in, metadata conflicts, strict mismatch).
def test_04_to_08_checkpoint_loading_and_architecture_validation(tmp_path, b2_model_artifacts):
    _, raw_ckpt, _, state_dict = b2_model_artifacts
    device = torch.device("cpu")

    # 4 & 7. Raw state_dict + auto-discovered adjacent best_auc_metadata.json.
    m_raw, info_raw, ref_meta, history = ev.load_checkpoint_and_model(raw_ckpt, device)
    assert info_raw["backbone"] == "efficientnet_b2"
    assert info_raw["use_srm"] is True
    assert info_raw["total_parameters"] == 30_670_242
    assert ref_meta is not None and history is not None
    assert not m_raw.tail.noise[0].filters.requires_grad

    # 5. Wrapped train_runner format.
    wrapped_ckpt = tmp_path / "wrapped.pt"
    torch.save(
        {
            "model_state_dict": state_dict,
            "model_config": {"backbone": "efficientnet_b2", "use_srm": True, "image_size": 224},
        },
        wrapped_ckpt,
    )
    _, info_wrapped, _, _ = ev.load_checkpoint_and_model(wrapped_ckpt, device)
    assert info_wrapped["backbone"] == "efficientnet_b2"

    # Legacy checkpoint + DataParallel module. prefixes (6).
    dp_ckpt = tmp_path / "dp_legacy.pt"
    dp_state = {f"module.{k}": v for k, v in state_dict.items()}
    torch.save({"state_dict": dp_state, "config": {"backbone": "efficientnet_b2", "use_srm": True}}, dp_ckpt)
    _, info_dp, _, _ = ev.load_checkpoint_and_model(dp_ckpt, device)
    assert info_dp["backbone"] == "efficientnet_b2"

    # 5b. Untrusted/non-tensor pickle object requires explicit --allow_unsafe_checkpoint.
    unsafe_ckpt = tmp_path / "unsafe.pt"
    torch.save({"model_state_dict": state_dict, "model_config": {"backbone": "efficientnet_b2", "use_srm": True}, "custom": Path("x")}, unsafe_ckpt)
    with pytest.raises(RuntimeError, match="weights_only=True"):
        ev.load_checkpoint_and_model(unsafe_ckpt, device, allow_unsafe_checkpoint=False)
    _, info_safe, _, _ = ev.load_checkpoint_and_model(unsafe_ckpt, device, allow_unsafe_checkpoint=True)
    assert info_safe["backbone"] == "efficientnet_b2"

    # 8. Conflicting CLI override vs metadata rejected; wrong architecture key shapes rejected strictly.
    with pytest.raises(ValueError, match="Conflicting architecture"):
        ev.load_checkpoint_and_model(raw_ckpt, device, backbone_override="efficientnet_b4")
    with pytest.raises(ValueError, match="Conflicting architecture"):
        ev.load_checkpoint_and_model(raw_ckpt, device, use_srm_override=False)

    isolated_raw = tmp_path / "isolated_b2.pt"
    torch.save(state_dict, isolated_raw)
    with pytest.raises(RuntimeError):
        # Defaults to B4 when metadata absent -> strict load_state_dict fails shape/key check.
        ev.load_checkpoint_and_model(isolated_raw, device)


# 9-12. Binary labels, relative paths, leading zeros, leakage detection, FLUX1_pro protection, paired label checks.
def test_09_to_12_manifest_loading_and_leakage_detection(tmp_path):
    ok_dir = tmp_path / "ok"
    csv_ok = _write_combined_manifest(ok_dir, include_methods=("Deepfakes",), include_ai=True)
    manifest = ev.load_evaluation_manifest(csv_ok, splits_to_verify_files={"val", "test"})
    val_ffpp = [r for r in manifest["splits"]["val"] if r.source == "ffpp"]
    assert any(r.video_id == "100" for r in val_ffpp)
    assert {r.label for r in val_ffpp if r.manipulation_method == "original"} == {0}
    assert {r.label for r in val_ffpp if r.manipulation_method == "Deepfakes"} == {1}

    # Leading-zero preservation on 000 and 003 in train.
    train_vids = {r.video_id for r in manifest["splits"]["train"] if r.source == "ffpp"}
    assert "000" in train_vids and "003" in train_vids and "000_003" in train_vids

    # AI images never labeled as c23 even though domain_id == 0.
    val_ai = [r for r in manifest["splits"]["val"] if r.source == "ai_generated"]
    assert all(r.domain_id == 0 and r.compression == "" for r in val_ai)

    # Portable directory rename keeps relative paths resolving cleanly.
    moved = tmp_path / "moved_ok"
    ok_dir.rename(moved)
    moved_manifest = ev.load_evaluation_manifest(moved / "mevit_combined_splits.csv", splits_to_verify_files={"val", "test"})
    assert len(moved_manifest["splits"]["test"]) == len(manifest["splits"]["test"])

    # Leakage across source IDs (000_003 in train, 003 in test) fails.
    csv_leak = _write_combined_manifest(tmp_path / "leak", include_methods=("Deepfakes",), leak_source=True)
    with pytest.raises(ValueError, match="overlaps"):
        ev.load_evaluation_manifest(csv_leak, splits_to_verify_files={"val", "test"})

    # FLUX1_pro illegally in val fails.
    csv_flux = _write_combined_manifest(tmp_path / "flux_val", include_methods=("Deepfakes",), flux_in_val=True)
    with pytest.raises(ValueError, match="FLUX1_pro"):
        ev.load_evaluation_manifest(csv_flux, splits_to_verify_files={"val"})

    # Mismatched c23/c40 labels fail.
    csv_mismatch = _write_combined_manifest(tmp_path / "mismatch", include_methods=("Deepfakes",), mismatch_pair=True)
    with pytest.raises(ValueError, match="Mismatched paired"):
        ev.load_evaluation_manifest(csv_mismatch, splits_to_verify_files={"val"})


# 13-17. Metadata-based video grouping, legacy stem fallback, compression separation, method separation, mean prob.
def test_13_to_17_video_aggregation_and_legacy_fallback():
    assert ev.infer_video_group_fallback("crops/183_253_f04.jpg") == "183_253"
    assert ev.infer_video_group_fallback("test/c23/Deepfakes/013_883/frame_000000.jpg") == "013_883"

    # Same video_id across c23/c40 and across Deepfakes/FaceSwap must stay separate.
    recs = [
        ev.EvalRecord(0, "test/c23/Deepfakes/013_883/frame_000000.jpg", Path("a"), 1, 0, "test", "013_883", "013", 0, "p1", "c23", "Deepfakes", "ffpp", "Deepfakes"),
        ev.EvalRecord(1, "test/c23/Deepfakes/013_883/frame_000001.jpg", Path("b"), 1, 0, "test", "013_883", "013", 1, "p2", "c23", "Deepfakes", "ffpp", "Deepfakes"),
        ev.EvalRecord(2, "test/c40/Deepfakes/013_883/frame_000000.jpg", Path("c"), 1, 1, "test", "013_883", "013", 0, "p1", "c40", "Deepfakes", "ffpp", "Deepfakes"),
        ev.EvalRecord(3, "test/c23/FaceSwap/013_883/frame_000000.jpg", Path("d"), 1, 0, "test", "013_883", "013", 0, "p3", "c23", "FaceSwap", "ffpp", "FaceSwap"),
    ]
    # Note: 0.40 and 0.80 have mean 0.60 (>=0.50), whereas hard binary decisions [0, 1] would give 0.50!
    probs = [0.40, 0.80, 0.20, 0.90]
    vids = ev.aggregate_ffpp_videos(recs, probs)
    assert len(vids) == 3
    lookup = {(v["compression"], v["manipulation_method"], v["video_id"]): v for v in vids}
    assert lookup[("c23", "Deepfakes", "013_883")]["mean_prob"] == pytest.approx(0.60)
    assert lookup[("c40", "Deepfakes", "013_883")]["mean_prob"] == pytest.approx(0.20)
    assert lookup[("c23", "FaceSwap", "013_883")]["mean_prob"] == pytest.approx(0.90)


# 18-21. Confusion matrix, balanced accuracy, EER, and single-class metrics.
def test_18_to_21_metrics_eer_and_single_class():
    y = [0, 0, 0, 1, 1, 1]
    p = [0.1, 0.2, 0.7, 0.4, 0.8, 0.9]
    m = ev.compute_metrics_at_threshold(y, p, threshold=0.5)
    # TN=2, FP=1, FN=1, TP=2
    assert m["confusion_matrix"] == [[2, 1], [1, 2]]
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 1, 1, 2)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(2 / 3)
    assert m["balanced_accuracy"] == pytest.approx(2 / 3)
    assert m["fpr"] == pytest.approx(1 / 3)
    assert m["fnr"] == pytest.approx(1 / 3)

    # 20. Perfect EER == 0.0; noisy symmetric EER == 0.5.
    assert ev.compute_eer([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(0.0)
    assert ev.compute_eer([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    noisy_eer = ev.compute_eer([0, 0, 0, 1, 1, 1], [0.1, 0.4, 0.7, 0.3, 0.6, 0.9])
    assert 0.2 <= noisy_eer <= 0.4

    # 21. Single-class all-FAKE dataset returns null for undefined metrics.
    single = ev.compute_metrics_at_threshold([1, 1, 1], [0.2, 0.6, 0.9], threshold=0.5)
    assert single["roc_auc"] is None
    assert single["pr_auc"] is None
    assert single["eer"] is None
    assert single["balanced_accuracy"] is None
    assert single["specificity"] is None
    assert single["fpr"] is None
    assert single["recall"] == pytest.approx(2 / 3)


# 22-27. Validation-only calibration, tie-breaking, low-FPR edge cases, test independence.
def test_22_to_27_threshold_calibration_behavior():
    # 23. Calibration improves balanced accuracy and lowers FPR when threshold shifts up from 0.50.
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    p = [0.10, 0.55, 0.58, 0.62, 0.70, 0.75, 0.80, 0.90]
    cal = ev.calibrate_thresholds_on_series(y, p, low_fpr_target=0.15)
    assert cal["val_fpr_before"] == pytest.approx(0.75)
    assert cal["val_fpr_after"] == pytest.approx(0.0)
    assert cal["val_balanced_acc_after"] > cal["val_balanced_acc_before"]
    assert 0.63 <= cal["optimal_threshold"] <= 0.70

    # 24. Calibration maximizes Youden's J even when FPR rises vs 0.50 (truthful tradeoff reporting).
    y2 = [0, 0, 0, 0, 1, 1, 1, 1]
    p2 = [0.10, 0.20, 0.30, 0.45, 0.46, 0.47, 0.48, 0.49]
    cal2 = ev.calibrate_thresholds_on_series(y2, p2, low_fpr_target=0.15)
    assert cal2["val_fpr_before"] == pytest.approx(0.0)
    assert cal2["optimal_threshold"] <= 0.46
    assert cal2["val_balanced_acc_after"] == pytest.approx(1.0)

    # 25. Deterministic tie-breaking prefers lower FPR, then closer to 0.50.
    # For y=[0,1], p=[0.2, 0.8], every t in [0.21..0.80] has J=1.0, FPR=0.0 -> closest to 0.50 is 0.50!
    cal_tie = ev.calibrate_thresholds_on_series([0, 1], [0.2, 0.8], low_fpr_target=0.15)
    assert cal_tie["optimal_threshold"] == pytest.approx(0.50)

    # 26. Unreachable low-FPR target returns None and explicit reason.
    y_unreach = [0, 0, 1, 1]
    p_unreach = [0.97, 0.98, 0.99, 0.99]
    cal_unreach = ev.calibrate_thresholds_on_series(y_unreach, p_unreach, low_fpr_target=0.15)
    assert cal_unreach["low_fpr_threshold"] is None
    assert "minimum FPR achieved" in cal_unreach["low_fpr_reason"]

    # 27. Calibration artifact is completely independent of test data.
    val_recs = [
        ev.EvalRecord(0, "val/c23/original/100/f0.jpg", Path("a"), 0, 0, "val", "100", "100", 0, "p1", "c23", "original", "ffpp", "original"),
        ev.EvalRecord(1, "val/c40/original/100/f0.jpg", Path("b"), 0, 1, "val", "100", "100", 0, "p1", "c40", "original", "ffpp", "original"),
        ev.EvalRecord(2, "val/c23/Deepfakes/100_101/f0.jpg", Path("c"), 1, 0, "val", "100_101", "100", 0, "p2", "c23", "Deepfakes", "ffpp", "Deepfakes"),
        ev.EvalRecord(3, "val/c40/Deepfakes/100_101/f0.jpg", Path("d"), 1, 1, "val", "100_101", "100", 0, "p2", "c40", "Deepfakes", "ffpp", "Deepfakes"),
    ]
    art_a, _ = ev.build_calibration_artifact(
        exp_name="e", checkpoint_sha256="c", manifest_sha256="m", low_fpr_target=0.15,
        val_records=val_recs, val_probs_single=[0.1, 0.2, 0.8, 0.9], val_probs_tta=[0.15, 0.2, 0.85, 0.9],
    )
    assert art_a["flip_tta"] is not None
    assert art_a["single_pass"]["image"]["optimal_threshold"] == pytest.approx(0.50)


# 28-29. Flip-TTA probability averaging (not logits) & separate TTA thresholds.
def test_28_and_29_flip_tta_probability_averaging(tmp_path):
    class AsymmetricFlipModel(torch.nn.Module):
        def forward(self, x):
            # Left half bright vs right half dark yields distinct logits on flip!
            left_mean = x[:, :, :, :112].mean(dim=(1, 2, 3), keepdim=False)
            logit = ((left_mean - 0.5) * 4.0)[:, None]
            return logit, torch.zeros(len(x), 352, 7, 7)

    p_img = tmp_path / "half.png"
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    arr[:, :112, :] = 255
    Image.fromarray(arr).save(p_img)

    rec = ev.EvalRecord(0, "half.png", p_img, 1, 0, "test", "200", "200", 0, "p", "c23", "Deepfakes", "ffpp", "Deepfakes")
    p_sp, p_tta, _ = ev.predict_records(AsymmetricFlipModel(), [rec], torch.device("cpu"), batch_size=1, tta=True)
    # Original left=1.0 -> logit=+2.0 -> sigmoid(2.0); flipped left=0.0 -> logit=-2.0 -> sigmoid(-2.0)
    expected_sp = float(torch.sigmoid(torch.tensor(2.0)))
    expected_flip = float(torch.sigmoid(torch.tensor(-2.0)))
    assert p_sp[0] == pytest.approx(expected_sp, abs=1e-5)
    assert p_tta[0] == pytest.approx(0.5 * (expected_sp + expected_flip), abs=1e-5)


# 30-31. JPEG stress transform exact QF & non-sequential direct recompression from stored crop.
def test_30_and_31_jpeg_stress_no_chaining(tmp_path, b2_model_artifacts):
    _, raw_ckpt, _, _ = b2_model_artifacts
    model, _, _, _ = ev.load_checkpoint_and_model(raw_ckpt, torch.device("cpu"))
    tf40 = get_jpeg_stress_transform(40, 224)
    assert tf40.transforms[1].quality_range == (40, 40) and tf40.transforms[1].p == 1

    img_path = tmp_path / "crop.jpg"
    _save_rgb_image(img_path, (190, 90, 60))
    rec = ev.EvalRecord(0, "crop.jpg", img_path, 1, 0, "test", "200", "200", 0, "p", "c23", "Deepfakes", "ffpp", "Deepfakes")
    rec_c40 = ev.EvalRecord(1, "crop2.jpg", img_path, 0, 1, "test", "201", "201", 0, "p2", "c40", "original", "ffpp", "original")

    # Direct QF 40 probabilities:
    direct_40, _, _ = ev.predict_records(model, [rec, rec_c40], torch.device("cpu"), batch_size=2, jpeg_quality=40)
    args = ev.parse_args(["--checkpoint", str(raw_ckpt), "--csv_path", str(img_path), "--batch_size", "2"])
    # Ignore csv_path content because evaluate_jpeg_sweep takes records directly.
    base_sp, _, _ = ev.predict_records(model, [rec, rec_c40], torch.device("cpu"), batch_size=2)
    sweep = ev.evaluate_jpeg_sweep([rec, rec_c40], base_sp, None, model, torch.device("cpu"), args, 0.5, None)
    assert set(sweep["single_pass"]) == {"baseline_stored", "qf_100", "qf_80", "qf_60", "qf_40"}
    assert sweep["single_pass"]["qf_40"]["overall"]["roc_auc_drop_pp"] is not None
    # Verify QF 40 matches direct QF 40 from stored crop (no 100->80->60->40 sequential drift).
    direct_m = ev.compute_metrics_at_threshold([1, 0], direct_40, 0.5)
    assert sweep["single_pass"]["qf_40"]["overall"]["roc_auc"] == pytest.approx(direct_m["roc_auc"], abs=1e-7)


# 32. Independent FLUX1_pro handling & external AI deduplication.
def test_32_ai_external_deduplication(tmp_path):
    root = tmp_path / "data"
    csv_path = _write_combined_manifest(root, include_methods=("Deepfakes",), include_ai=True)
    manifest = ev.load_evaluation_manifest(csv_path, splits_to_verify_files={"val", "test"})
    existing_ai = [r for s in ("train", "val", "test") for r in manifest["splits"][s] if r.source == "ai_generated"]

    ext_dir = tmp_path / "ext_ai"
    ext_dir.mkdir()
    # Duplicate one existing FLUX1_pro file + add one unique new image.
    shutil.copy2(root / "test/ai_generated/ai_flux_pro_0.jpg", ext_dir / "dup_flux.jpg")
    _save_rgb_image(ext_dir / "new_midjourney.jpg", (50, 90, 220))
    ext_recs, dups = ev.load_external_ai_dir(ext_dir, existing_ai)
    assert dups == ["dup_flux.jpg"]
    assert len(ext_recs) == 1 and ext_recs[0].generator == "ext_ai"


# 33. Missing Celeb-DF graceful skip + working Celeb-DF zero-shot evaluation.
def test_33_celebdf_missing_and_present(tmp_path, b2_model_artifacts):
    _, raw_ckpt, _, _ = b2_model_artifacts
    model, _, _, _ = ev.load_checkpoint_and_model(raw_ckpt, torch.device("cpu"))
    missing = ev.load_celebdf_manifest(tmp_path / "missing_celebdf.csv")
    assert missing["status"] == "skipped_unavailable"

    cdir = tmp_path / "celeb"
    _save_rgb_image(cdir / "r0.jpg", (40, 200, 40))
    _save_rgb_image(cdir / "f0.jpg", (200, 40, 40))
    c_csv = cdir / "celeb.csv"
    c_csv.write_text("image_path,label,video_id\nr0.jpg,0,id0\nf0.jpg,1,id1\n", encoding="utf-8")
    loaded = ev.load_celebdf_manifest(c_csv)
    assert loaded["status"] == "loaded"
    args = ev.parse_args(["--checkpoint", str(raw_ckpt), "--csv_path", str(c_csv), "--batch_size", "2"])
    res = ev.evaluate_celebdf(loaded, model, torch.device("cpu"), args, 0.5, 0.5, None, None)
    assert res["status"] == "evaluated" and res["n"] == 2
    assert "video" in res["single_pass"]


# 34. Strict JSON serialization rejects NaN/Infinity.
def test_34_strict_json_rejects_nan():
    with pytest.raises(ValueError, match="Nonfinite"):
        ev.sanitize_for_json({"bad": float("nan")})
    with pytest.raises(ValueError, match="Nonfinite"):
        ev.sanitize_for_json([1.0, float("inf")])


# 37. Validation-only mode never opens test or train image pixels.
def test_37_val_only_never_touches_test_or_train_pixels(tmp_path, b2_model_artifacts, monkeypatch):
    _, raw_ckpt, _, _ = b2_model_artifacts
    root = tmp_path / "ds"
    csv_path = _write_combined_manifest(root, include_methods=("Deepfakes",), include_ai=True)

    opened: list[Path] = []
    real_open = Image.open

    def tracked_open(fp, *a, **kw):
        opened.append(Path(fp).resolve())
        return real_open(fp, *a, **kw)

    monkeypatch.setattr(Image, "open", tracked_open)
    out = tmp_path / "eval_out"
    args = ev.parse_args([
        "--checkpoint", str(raw_ckpt),
        "--csv_path", str(csv_path),
        "--output_dir", str(out),
        "--exp_name", "val_check",
        "--batch_size", "4",
        "--val_only",
        "--tta",
    ])
    rep = ev.run_evaluation(args)
    assert rep["validation"]["status"] == "evaluated"
    assert rep["test"]["status"] == "not_evaluated"
    for p in opened:
        rel = p.relative_to(root).as_posix()
        assert rel.startswith("val/"), f"Unexpected image opened outside val/: {rel}"


# 35, 36, 38, 39, 40. Full E2E CPU evaluation (all 20 outputs), --test_only verification, and --max_samples isolation.
def test_35_36_38_39_40_end_to_end_and_test_only_and_diagnostic_isolation(tmp_path, b2_model_artifacts):
    _, raw_ckpt, _, _ = b2_model_artifacts
    root = tmp_path / "ds"
    csv_path = _write_combined_manifest(root, include_methods=("Deepfakes", "FaceSwap"), include_ai=True)
    ext_ai = tmp_path / "ext_ai"
    _save_rgb_image(ext_ai / "Midjourney" / "mj_01.jpg", (230, 50, 50))
    out_dir = tmp_path / "eval_out"

    # Dry run creates no output directory.
    dry_args = ev.parse_args([
        "--checkpoint", str(raw_ckpt),
        "--csv_path", str(csv_path),
        "--output_dir", str(out_dir),
        "--exp_name", "b2_full",
        "--dry_run",
    ])
    dry_res = ev.run_evaluation(dry_args)
    assert dry_res["dry_run"] is True and not (out_dir / "b2_full").exists()

    # Full run with TTA, JPEG sweep, missing Celeb-DF, and external AI dir.
    full_args = ev.parse_args([
        "--checkpoint", str(raw_ckpt),
        "--csv_path", str(csv_path),
        "--ai_test_dir", str(ext_ai),
        "--celebdf_csv", str(tmp_path / "absent_celebdf.csv"),
        "--output_dir", str(out_dir),
        "--exp_name", "b2_full",
        "--batch_size", "4",
        "--tta",
        "--run_jpeg_sweep",
    ])
    rep = ev.run_evaluation(full_args)
    run_dir = out_dir / "b2_full"

    expected_files = [
        "calibrated_threshold.json",
        "phase7_report.json",
        "phase7_summary.md",
        "metrics_summary.csv",
        "threshold_sweep.csv",
        "frame_predictions.csv",
        "video_predictions.csv",
        "manipulation_metrics.csv",
        "generator_metrics.csv",
        "roc_curves.png",
        "precision_recall_curves.png",
        "confusion_matrices.png",
        "threshold_calibration.png",
        "manipulation_comparison.png",
        "compression_comparison.png",
        "tta_comparison.png",
        "jpeg_degradation_curve.png",
        "jpeg_metrics.csv",
        "training_curves.png",
        "evaluation_config.json",
    ]
    for fname in expected_files:
        fpath = run_dir / fname
        assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing or empty artifact: {fname}"

    # Verify strict JSON (no NaN/Infinity literals anywhere).
    def reject_nonfinite(val):
        raise ValueError(f"Invalid JSON constant {val}")

    for jname in ("calibrated_threshold.json", "phase7_report.json", "evaluation_config.json"):
        json.loads((run_dir / jname).read_text(encoding="utf-8"), parse_constant=reject_nonfinite)

    assert rep["celebdf"]["status"] == "skipped_unavailable"
    assert "FLUX1_pro" in rep["test"]["ai_generators"]
    assert "Midjourney" in rep["test"]["ai_generators"]
    assert rep["test"]["ai_generators"]["FLUX1_pro"]["roc_auc"] is None
    assert rep["regression_against_metadata"] is not None

    # 38. --test_only using frozen calibrated_threshold.json + mismatch rejection.
    cal_path = run_dir / "calibrated_threshold.json"
    test_only_args = ev.parse_args([
        "--checkpoint", str(raw_ckpt),
        "--csv_path", str(csv_path),
        "--calibration_path", str(cal_path),
        "--test_only",
        "--tta",
        "--output_dir", str(out_dir),
        "--exp_name", "b2_test_only",
        "--batch_size", "4",
    ])
    rep_to = ev.run_evaluation(test_only_args)
    assert rep_to["validation"]["status"] == "not_evaluated"
    assert rep_to["test"]["status"] == "evaluated"

    # Tampered calibration SHA must be rejected.
    bad_cal = tmp_path / "bad_cal.json"
    cal_obj = json.loads(cal_path.read_text(encoding="utf-8"))
    cal_obj["checkpoint_sha256"] = "0" * 64
    bad_cal.write_text(json.dumps(cal_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        ev.run_evaluation(
            ev.parse_args([
                "--checkpoint", str(raw_ckpt),
                "--csv_path", str(csv_path),
                "--calibration_path", str(bad_cal),
                "--test_only",
                "--tta",
            ])
        )

    # Diagnostic --max_samples never overwrites official b2_full artifacts.
    before_bytes = (run_dir / "phase7_report.json").read_bytes()
    before_cal_bytes = (run_dir / "calibrated_threshold.json").read_bytes()
    diag_args = ev.parse_args([
        "--checkpoint", str(raw_ckpt),
        "--csv_path", str(csv_path),
        "--output_dir", str(out_dir),
        "--exp_name", "b2_full",
        "--max_samples", "4",
        "--batch_size", "2",
    ])
    diag_rep = ev.run_evaluation(diag_args)
    assert diag_rep["diagnostic"] is True
    assert (out_dir / "b2_full_diagnostic_max4" / "phase7_report.json").is_file()
    assert (run_dir / "phase7_report.json").read_bytes() == before_bytes
    assert (run_dir / "calibrated_threshold.json").read_bytes() == before_cal_bytes


def test_27_and_39_batchwise_contract_and_test_label_independence(tmp_path, b2_model_artifacts):
    _, raw_ckpt, _, _ = b2_model_artifacts
    seen_batches: list[tuple[tuple[int, ...], torch.dtype, float, float]] = []

    class ProbeModel(torch.nn.Module):
        def forward(self, x):
            seen_batches.append((tuple(x.shape), x.dtype, float(x.min()), float(x.max())))
            logit = torch.zeros(len(x), 1, dtype=x.dtype, device=x.device)
            return logit, torch.zeros(len(x), 352, 7, 7, device=x.device)

    recs = []
    for idx in range(5):
        p = tmp_path / f"img_{idx}.jpg"
        _save_rgb_image(p, (50 + idx * 30, 120, 80))
        recs.append(ev.EvalRecord(idx, p.name, p, idx % 2, 0, "test", "200", "200", idx, "p", "c23", "Deepfakes", "ffpp", "Deepfakes"))

    probs, _, _ = ev.predict_records(ProbeModel(), recs, torch.device("cpu"), batch_size=2, num_workers=0)
    assert len(probs) == 5
    assert [b[0][0] for b in seen_batches] == [2, 2, 1]
    assert all(b[0][1:] == (3, 224, 224) and b[1] == torch.float32 and 0.0 <= b[2] <= b[3] <= 1.0 for b in seen_batches)

    # Test-label independence of validation calibration via two end-to-end runs with altered test labels.
    root_a = tmp_path / "run_a"
    root_b = tmp_path / "run_b"
    csv_a = _write_combined_manifest(root_a, include_methods=("Deepfakes",), include_ai=False)
    csv_b = _write_combined_manifest(root_b, include_methods=("Deepfakes",), include_ai=False)
    # Invert ONLY test labels in csv_b (note paired c23/c40 remain consistent within each pair).
    with csv_b.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys())
    for row in rows:
        if row["split"] == "test":
            row["label"] = "1" if row["label"] == "0" else "0"
    with csv_b.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    ev.run_evaluation(ev.parse_args(["--checkpoint", str(raw_ckpt), "--csv_path", str(csv_a), "--output_dir", str(out_a), "--exp_name", "e", "--batch_size", "4"]))
    ev.run_evaluation(ev.parse_args(["--checkpoint", str(raw_ckpt), "--csv_path", str(csv_b), "--output_dir", str(out_b), "--exp_name", "e", "--batch_size", "4"]))
    cal_a = json.loads((out_a / "e" / "calibrated_threshold.json").read_text(encoding="utf-8"))
    cal_b = json.loads((out_b / "e" / "calibrated_threshold.json").read_text(encoding="utf-8"))
    for k in ("optimal_threshold", "low_fpr_threshold", "val_balanced_acc_before", "val_balanced_acc_after", "single_pass", "deployment"):
        assert cal_a[k] == cal_b[k]
