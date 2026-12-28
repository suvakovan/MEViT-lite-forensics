"""Offline synthetic tests for Phase 6 FF++ paired crop extraction and manifest creation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest

from src.data import face_crop as fc
from src.data import prepare_ffpp_crops as prep
from src.data.datasets import ffpp_source_ids, group_ffpp_sources, validate_source_disjoint_splits
from src.training import train_runner as tr


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Unexpected network request during Phase 6 prep")

    monkeypatch.setattr(socket.socket, "connect", fail)
    monkeypatch.setattr(socket, "getaddrinfo", fail)


def _write_mp4(path: Path, num_frames: int = 10, size: tuple[int, int] = (128, 128), rgb_color=(210, 40, 20), fps: int = 10) -> None:
    """Write a synthetic local MP4 using OpenCV (BGR input -> color channels verifiable)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened(), f"Could not create synthetic MP4 at {path}"
    try:
        r, g, b = rgb_color
        for idx in range(num_frames):
            frame_bgr = np.zeros((h, w, 3), dtype=np.uint8)
            frame_bgr[:, :, 0] = min(255, b + idx)
            frame_bgr[:, :, 1] = min(255, g + idx)
            frame_bgr[:, :, 2] = min(255, r - idx if r >= idx else r)
            writer.write(frame_bgr)
    finally:
        writer.release()


def _make_mock_cropper(monkeypatch, *, reject_indices: set[int] | None = None, reject_if_mean_below: float | None = None, backend: str = "mediapipe"):
    """Mock FaceCropper backend to deterministically return centered face boxes without native detector variance."""
    reject_indices = reject_indices or set()
    calls = {"count": 0}

    class MockDetector:
        def process(self, rgb_image):
            idx = calls["count"]
            calls["count"] += 1
            if idx in reject_indices:
                return SimpleNamespace(detections=[])
            if reject_if_mean_below is not None and float(rgb_image.mean()) < reject_if_mean_below:
                return SimpleNamespace(detections=[])
            det = SimpleNamespace(
                score=[0.95],
                location_data=SimpleNamespace(
                    relative_bounding_box=SimpleNamespace(xmin=0.2, ymin=0.2, width=0.5, height=0.5)
                ),
            )
            return SimpleNamespace(detections=[det])

        def close(self):
            pass

    if backend == "mediapipe":
        monkeypatch.setattr(fc, "_create_mediapipe", lambda *a, **kw: MockDetector())
    else:
        def fail_mp(*a, **kw):
            raise ImportError("No mediapipe")

        class MockHaar:
            def detectMultiScale(self, gray, **kw):
                if reject_if_mean_below is not None and float(gray.mean()) < reject_if_mean_below:
                    return []
                h, w = gray.shape[:2]
                return [(int(0.2 * w), int(0.2 * h), int(0.5 * w), int(0.5 * h))]

        monkeypatch.setattr(fc, "_create_mediapipe", fail_mp)
        monkeypatch.setattr(fc, "_create_haar", lambda: MockHaar())
    return calls


def _build_synthetic_ffpp(root: Path, methods=("Deepfakes",), frames: int = 8) -> Path:
    """Create a 3-group (000/003, 100/101, 200/201) matched c23/c40 FF++ directory tree."""
    groups = [
        ("000", "003", "000_003", "003_000"),
        ("100", "101", "100_101", "101_100"),
        ("200", "201", "200_201", "201_200"),
    ]
    for a, b, ab, ba in groups:
        for orig in (a, b):
            for comp in ("c23", "c40"):
                _write_mp4(root / "original_sequences" / "youtube" / comp / "videos" / f"{orig}.mp4", num_frames=frames)
        for method in methods:
            for fake in (ab, ba):
                for comp in ("c23", "c40"):
                    _write_mp4(root / "manipulated_sequences" / method / comp / "videos" / f"{fake}.mp4", num_frames=frames)
    return root


# 1 & 29. CLI parsing & invalid CLI arguments.
def test_01_and_29_cli_parsing_and_validation(tmp_path):
    ffpp = tmp_path / "ffpp"
    ffpp.mkdir()
    args = prep.parse_args(["--ffpp_root", str(ffpp)])
    assert args.out_dir == Path("ffpp_crops")
    assert args.frames_train == 12
    assert args.frames_eval == 8
    assert args.scale == pytest.approx(1.3)
    assert args.image_size == 224
    assert args.jpeg_quality == 95
    assert args.image_format == "jpg"
    assert args.seed == 42
    assert args.train_ratio == pytest.approx(0.70)
    assert args.val_ratio == pytest.approx(0.15)
    assert args.backend == "auto"
    assert args.methods == ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
    assert args.max_videos == 0

    # Help exits cleanly without side effects.
    res = subprocess.run(
        [sys.executable, "-m", "src.data.prepare_ffpp_crops", "--help"],
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0 and "--ffpp_root" in res.stdout

    # Invalid arguments rejected cleanly.
    bad_cases = [
        ["--ffpp_root", str(tmp_path / "missing")],
        ["--ffpp_root", str(ffpp), "--frames_train", "0"],
        ["--ffpp_root", str(ffpp), "--frames_eval", "-1"],
        ["--ffpp_root", str(ffpp), "--scale", "0"],
        ["--ffpp_root", str(ffpp), "--image_size", "128"],
        ["--ffpp_root", str(ffpp), "--jpeg_quality", "101"],
        ["--ffpp_root", str(ffpp), "--train_ratio", "0.8", "--val_ratio", "0.2"],
        ["--ffpp_root", str(ffpp), "--max_videos", "-1"],
        ["--ffpp_root", str(ffpp), "--ai_fake_dir", str(tmp_path / "no_ai")],
        ["--ffpp_root", str(ffpp), "--official_splits_dir", str(tmp_path / "no_splits")],
    ]
    for bad in bad_cases:
        with pytest.raises(SystemExit):
            prep.parse_args(bad)


# 2-10. Source ID extraction, leading zeros, reverse pairing, connected grouping, deterministic splitting.
def test_02_to_10_source_grouping_and_anti_leakage(tmp_path, monkeypatch):
    assert ffpp_source_ids("000") == frozenset({"000"})
    assert ffpp_source_ids("183_253") == frozenset({"183", "253"})
    assert ffpp_source_ids("253_183") == frozenset({"183", "253"})

    # Connected component includes transitive links: 183, 253, 183_253, 253_183, 253_999, 999.
    groups = group_ffpp_sources(["183", "253", "183_253", "253_183", "253_999", "999", "000", "003", "000_003"])
    assert {"183", "253", "183_253", "253_183", "253_999", "999"} in groups
    assert {"000", "003", "000_003"} in groups

    ffpp = _build_synthetic_ffpp(tmp_path / "ffpp", methods=("Deepfakes", "FaceSwap"), frames=6)
    # Also add 183/253 reverse pair group.
    for orig in ("183", "253"):
        for comp in ("c23", "c40"):
            _write_mp4(ffpp / "original_sequences" / "youtube" / comp / "videos" / f"{orig}.mp4", num_frames=6)
    for m in ("Deepfakes", "FaceSwap"):
        for fake in ("183_253", "253_183"):
            for comp in ("c23", "c40"):
                _write_mp4(ffpp / "manipulated_sequences" / m / comp / "videos" / f"{fake}.mp4", num_frames=6)

    args = prep.parse_args(["--ffpp_root", str(ffpp), "--out_dir", str(tmp_path / "out"), "--methods", "Deepfakes", "FaceSwap"])
    disc = prep.discover_ffpp_videos(ffpp, args.methods)
    splits1, payload1 = prep.resolve_video_splits(disc["matched_pairs"], args, "mediapipe")
    splits2, _ = prep.resolve_video_splits(disc["matched_pairs"], args, "mediapipe")
    assert splits1 == splits2
    validate_source_disjoint_splits(splits1)

    # All 183/253 variants share exact same split.
    owner_183 = [s for s, stems in splits1.items() if "183" in stems]
    assert len(owner_183) == 1
    assert {"183", "253", "183_253", "253_183"}.issubset(splits1[owner_183[0]])
    # Leading zeros preserved.
    assert any("000" in stems and "000_003" in stems for stems in splits1.values())
    assert payload1["splits"][owner_183[0]]


# 8b. Official split definitions support.
def test_official_splits_dir(tmp_path):
    ffpp = _build_synthetic_ffpp(tmp_path / "ffpp", methods=("Deepfakes",), frames=5)
    off = tmp_path / "official"
    off.mkdir()
    (off / "train.json").write_text(json.dumps([["000", "003"]]), encoding="utf-8")
    (off / "val.json").write_text(json.dumps([["100", "101"]]), encoding="utf-8")
    (off / "test.json").write_text(json.dumps([["200", "201"]]), encoding="utf-8")

    args = prep.parse_args([
        "--ffpp_root", str(ffpp),
        "--out_dir", str(tmp_path / "out"),
        "--methods", "Deepfakes",
        "--official_splits_dir", str(off),
    ])
    disc = prep.discover_ffpp_videos(ffpp, args.methods)
    splits, payload = prep.resolve_video_splits(disc["matched_pairs"], args, "mediapipe")
    assert splits["train"] == {"000", "003", "000_003", "003_000"}
    assert splits["val"] == {"100", "101", "100_101", "101_100"}
    assert splits["test"] == {"200", "201", "200_201", "201_200"}
    assert payload["config"]["official_splits_used"] is True


# 11 & 28. Missing compression partner detection and corrupted/empty video handling.
def test_11_and_28_missing_partner_and_corrupted_videos(tmp_path, monkeypatch):
    ffpp = _build_synthetic_ffpp(tmp_path / "ffpp", methods=("Deepfakes",), frames=5)
    # Unpaired c23-only video (050) and empty c40 video (051)
    _write_mp4(ffpp / "original_sequences" / "youtube" / "c23" / "videos" / "050.mp4", num_frames=5)
    _write_mp4(ffpp / "original_sequences" / "youtube" / "c23" / "videos" / "051.mp4", num_frames=5)
    (ffpp / "original_sequences" / "youtube" / "c40" / "videos" / "051.mp4").write_bytes(b"")
    # Corrupted video pair (052) with invalid MP4 bytes
    (ffpp / "original_sequences" / "youtube" / "c23" / "videos" / "052.mp4").write_bytes(b"not an mp4")
    (ffpp / "original_sequences" / "youtube" / "c40" / "videos" / "052.mp4").write_bytes(b"not an mp4")
    # Unrelated ignored file
    (ffpp / "original_sequences" / "youtube" / "c23" / "videos" / "notes.txt").write_text("ignore", encoding="utf-8")

    disc = prep.discover_ffpp_videos(ffpp, ["Deepfakes"])
    assert any(m["video_id"] == "050" and m["missing"] == "c40" for m in disc["missing_partners"])
    assert any(e["video_id"] == "051" and e["compression"] == "c40" for e in disc["empty_files"])

    _make_mock_cropper(monkeypatch)
    out = tmp_path / "out"
    args = prep.parse_args(["--ffpp_root", str(ffpp), "--out_dir", str(out), "--methods", "Deepfakes", "--frames_train", "3", "--frames_eval", "2"])
    summary = prep.run_preparation(args)
    assert summary["missing_compression_partners"] == 1
    assert summary["empty_files"] == 1
    assert summary["video_pairs_rejected"] >= 1
    rejected_text = (out / "rejected_samples.csv").read_text(encoding="utf-8")
    assert "missing_compression_partner" in rejected_text
    assert "empty_video_file" in rejected_text
    assert "corrupted_or_unreadable_video" in rejected_text


# 12-26 & 31 & 33-35. Full pipeline: labels, binary domains, multi-method collision prevention,
# shared bbox, RGB/BGR parity, CSV schema, relative paths, summary, and train_runner compatibility.
def test_12_to_26_and_31_to_35_full_pipeline_and_runner_integration(tmp_path, monkeypatch):
    ffpp = _build_synthetic_ffpp(tmp_path / "ffpp", methods=("Deepfakes", "FaceSwap"), frames=10)
    ai_dir = tmp_path / "ai_fakes"
    ai_dir.mkdir()
    # Two distinct AI images + 1 exact byte duplicate.
    arr1 = np.full((128, 128, 3), 180, dtype=np.uint8)
    arr2 = np.full((128, 128, 3), 200, dtype=np.uint8)
    Image.fromarray(arr1).save(ai_dir / "gen_01.png")
    Image.fromarray(arr2).save(ai_dir / "gen_02.jpg")
    shutil.copy2(ai_dir / "gen_01.png", ai_dir / "gen_01_dup.png")

    _make_mock_cropper(monkeypatch)
    out_dir = tmp_path / "ffpp_crops"
    args = prep.parse_args([
        "--ffpp_root", str(ffpp),
        "--out_dir", str(out_dir),
        "--ai_fake_dir", str(ai_dir),
        "--methods", "Deepfakes", "FaceSwap",
        "--frames_train", "4",
        "--frames_eval", "3",
        "--image_format", "png",
    ])
    summary = prep.run_preparation(args)

    assert summary["is_full_ffpp"] is False
    assert "subset:Deepfakes,FaceSwap" == summary["experiment_scope"]
    assert summary["synthetic_ai_crop_count"] == 2
    assert summary["ai_duplicates_skipped"] == 1
    assert summary["c23_count"] == summary["c40_count"] > 0
    assert summary["domain_0_count"] == summary["c23_count"] + 2
    assert summary["domain_1_count"] == summary["c40_count"]

    manifest_path = out_dir / "ffpp_splits.csv"
    with manifest_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == prep.MANIFEST_HEADER
        rows = list(reader)

    # Verify labels, binary domains, relative POSIX paths, no collisions, and exact RGB channel order.
    seen_paths = set()
    pair_map = {}
    for r in rows:
        rel = r["image_path"]
        assert not Path(rel).is_absolute() and "\\" not in rel
        assert rel not in seen_paths
        seen_paths.add(rel)
        crop = np.asarray(Image.open(out_dir / rel).convert("RGB"))
        assert crop.shape == (224, 224, 3)
        if r["source"] == "ffpp":
            # Synthetic videos have R >= 200, G ~ 40, B ~ 20 -> verifies RGB->BGR conversion before cv2.imwrite.
            assert crop[:, :, 0].mean() > 190 and crop[:, :, 2].mean() < 40
            if r["manipulation_method"] == "original":
                assert r["label"] == "0"
                assert r["source_video_id"] == r["video_id"]
            else:
                assert r["label"] == "1"
                assert r["source_video_id"] == r["video_id"].split("_")[0]
            assert r["domain_id"] in ("0", "1")
            assert r["compression"] == ("c23" if r["domain_id"] == "0" else "c40")
            pair_map.setdefault(r["pair_id"], []).append(r)
        else:
            assert r["label"] == "1"
            assert r["domain_id"] == "0"
            assert r["split"] == "train"
            assert r["compression"] == ""

    # Every FF++ pair has matching frame_index, method, video_id, split, and distinct c23/c40 paths.
    for pid, members in pair_map.items():
        assert len(members) == 2
        assert {m["domain_id"] for m in members} == {"0", "1"}
        assert len({(m["split"], m["manipulation_method"], m["video_id"], m["frame_index"]) for m in members}) == 1

    # Multiple manipulation methods with identical video_id stay collision-free.
    df_paths = {r["image_path"] for r in rows if r["manipulation_method"] == "Deepfakes"}
    fs_paths = {r["image_path"] for r in rows if r["manipulation_method"] == "FaceSwap"}
    assert df_paths and fs_paths and df_paths.isdisjoint(fs_paths)

    # Portability: move output directory and verify train_runner read_manifest + ffpp_datasets succeed.
    moved_dir = tmp_path / "moved_ffpp_crops"
    out_dir.rename(moved_dir)
    moved_csv = moved_dir / "ffpp_splits.csv"
    pairs, generated = tr.read_manifest(moved_csv)
    assert len(pairs) == summary["valid_crop_pairs"]
    assert len(generated) == 2
    train_ds, train_labels, val_ds = tr.ffpp_datasets(
        SimpleNamespace(csv_path=moved_csv, max_samples=0, seed=42, image_size=224)
    )
    assert set(train_labels) == {0, 1}
    clean, comp, lbl = train_ds[0]
    assert clean.shape == comp.shape == (3, 224, 224) and lbl in (0.0, 1.0)
    val_img, val_lbl, val_dom, val_vid = val_ds[0]
    assert val_img.shape == (3, 224, 224) and val_dom in (0, 1) and isinstance(val_vid, str)


# 18-21. Matching frame indices, frame-count mismatch, shared crop coords, no-face & incomplete pair rejection.
def test_18_to_21_matching_indices_shared_box_and_rejections(tmp_path, monkeypatch):
    ffpp = _build_synthetic_ffpp(tmp_path / "ffpp", methods=("Deepfakes",), frames=6)
    # Add a frame-count mismatch video pair (070: c23 has 6 frames, c40 has 4 frames)
    _write_mp4(ffpp / "original_sequences" / "youtube" / "c23" / "videos" / "070.mp4", num_frames=6)
    _write_mp4(ffpp / "original_sequences" / "youtube" / "c40" / "videos" / "070.mp4", num_frames=4)
    # Add a dark-frame video pair (071) rejected by detector threshold
    _write_mp4(ffpp / "original_sequences" / "youtube" / "c23" / "videos" / "071.mp4", num_frames=6, rgb_color=(10, 10, 10))
    _write_mp4(ffpp / "original_sequences" / "youtube" / "c40" / "videos" / "071.mp4", num_frames=6, rgb_color=(10, 10, 10))

    _make_mock_cropper(monkeypatch, reject_if_mean_below=30.0)
    out = tmp_path / "out"
    args = prep.parse_args(["--ffpp_root", str(ffpp), "--out_dir", str(out), "--methods", "Deepfakes", "--frames_train", "3", "--frames_eval", "2"])
    summary = prep.run_preparation(args)
    assert summary["rejected_crop_pairs"] >= 2
    assert summary["video_pairs_rejected"] >= 1
    rej_text = (out / "rejected_samples.csv").read_text(encoding="utf-8")
    assert "frame_count_mismatch" in rej_text
    assert "no_face_detected" in rej_text
    # Ensure dark video 071 left zero crops on disk or in manifest.
    manifest_text = (out / "ffpp_splits.csv").read_text(encoding="utf-8")
    assert "/071/" not in manifest_text and "/070/" not in manifest_text

    # Test shared bbox mapping across compatible vs incompatible aspect ratios.
    rgb_same = np.zeros((100, 100, 3), dtype=np.uint8)
    assert prep._crop_with_bbox(rgb_same, (10, 10, 60, 60), 224, src_hw=(100, 100)).shape == (224, 224, 3)
    rgb_scaled = np.zeros((200, 200, 3), dtype=np.uint8)
    assert prep._crop_with_bbox(rgb_scaled, (10, 10, 60, 60), 224, src_hw=(100, 100)).shape == (224, 224, 3)
    rgb_mismatch = np.zeros((100, 200, 3), dtype=np.uint8)
    assert prep._crop_with_bbox(rgb_mismatch, (10, 10, 60, 60), 224, src_hw=(100, 100)) is None


# 27. Resume extraction skips valid pairs, repairs broken/incomplete pairs, avoids duplicates, and rejects mismatch.
def test_27_resume_extraction_and_config_protection(tmp_path, monkeypatch):
    ffpp = _build_synthetic_ffpp(tmp_path / "ffpp", methods=("Deepfakes",), frames=5)
    _make_mock_cropper(monkeypatch)
    out = tmp_path / "out"
    base_argv = [
        "--ffpp_root", str(ffpp),
        "--out_dir", str(out),
        "--methods", "Deepfakes",
        "--frames_train", "3",
        "--frames_eval", "2",
    ]
    first = prep.run_preparation(prep.parse_args(base_argv))

    # Corrupt one c40 crop and delete another c40 crop to simulate partial interruption.
    with (out / "ffpp_splits.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    c40_rows = [r for r in rows if r["compression"] == "c40"]
    (out / c40_rows[0]["image_path"]).write_bytes(b"corrupt")
    (out / c40_rows[1]["image_path"]).unlink()

    resumed = prep.run_preparation(prep.parse_args([*base_argv, "--resume"]))
    assert resumed["valid_crop_pairs"] == first["valid_crop_pairs"]
    assert resumed["resumed_crop_pairs"] == first["valid_crop_pairs"] - 2
    assert resumed["runner_validation"]["total_manifest_rows"] == first["runner_validation"]["total_manifest_rows"]
    assert (out / c40_rows[0]["image_path"]).stat().st_size > 0
    assert (out / c40_rows[1]["image_path"]).is_file()

    # Incompatible scale change on --resume must fail instead of mixing scale=1.0 and scale=1.3.
    with pytest.raises(ValueError, match="scale"):
        prep.run_preparation(prep.parse_args([*base_argv, "--scale", "1.0", "--resume"]))

    # Incompatible backend change on --resume must fail.
    _make_mock_cropper(monkeypatch, backend="haar")
    with pytest.raises(ValueError, match="backend_active"):
        prep.run_preparation(prep.parse_args([*base_argv, "--backend", "haar", "--resume"]))


# 30. Missing/empty optional AI directory handled gracefully.
def test_30_optional_empty_ai_dir(tmp_path, monkeypatch):
    ffpp = _build_synthetic_ffpp(tmp_path / "ffpp", methods=("Deepfakes",), frames=5)
    empty_ai = tmp_path / "empty_ai"
    empty_ai.mkdir()
    _make_mock_cropper(monkeypatch)
    summary = prep.run_preparation(
        prep.parse_args([
            "--ffpp_root", str(ffpp),
            "--out_dir", str(tmp_path / "out"),
            "--ai_fake_dir", str(empty_ai),
            "--methods", "Deepfakes",
            "--frames_train", "3",
            "--frames_eval", "2",
        ])
    )
    assert summary["synthetic_ai_crop_count"] == 0


# 32. Dry run does not write outputs or modify input videos.
def test_32_dry_run_no_writes(tmp_path):
    ffpp = _build_synthetic_ffpp(tmp_path / "ffpp", methods=("Deepfakes",), frames=6)
    out = tmp_path / "dry_out"
    before = {p.relative_to(ffpp): p.stat().st_mtime_ns for p in ffpp.rglob("*.mp4")}
    summary = prep.run_preparation(
        prep.parse_args([
            "--ffpp_root", str(ffpp),
            "--out_dir", str(out),
            "--methods", "Deepfakes",
            "--dry_run",
            "--max_videos", "6",
        ])
    )
    assert summary["dry_run"] is True
    assert summary["matched_video_pairs"] == 6
    assert not out.exists()
    after = {p.relative_to(ffpp): p.stat().st_mtime_ns for p in ffpp.rglob("*.mp4")}
    assert before == after


def test_c40_fallback_and_default_jpeg(tmp_path, monkeypatch):
    ffpp = _build_synthetic_ffpp(tmp_path / "ffpp", methods=("Deepfakes",), frames=5)
    # Darken only c23 of video 000 so c23 fails detection while c40 succeeds.
    _write_mp4(ffpp / "original_sequences" / "youtube" / "c23" / "videos" / "000.mp4", num_frames=5, rgb_color=(10, 10, 10))
    _write_mp4(ffpp / "original_sequences" / "youtube" / "c40" / "videos" / "000.mp4", num_frames=5, rgb_color=(200, 50, 30))

    _make_mock_cropper(monkeypatch, reject_if_mean_below=30.0)
    out_strict = tmp_path / "out_strict"
    s_strict = prep.run_preparation(
        prep.parse_args([
            "--ffpp_root", str(ffpp),
            "--out_dir", str(out_strict),
            "--methods", "Deepfakes",
            "--frames_train", "2",
            "--frames_eval", "2",
        ])
    )
    assert s_strict["rejected_crop_pairs"] > 0

    out_fb = tmp_path / "out_fb"
    s_fb = prep.run_preparation(
        prep.parse_args([
            "--ffpp_root", str(ffpp),
            "--out_dir", str(out_fb),
            "--methods", "Deepfakes",
            "--frames_train", "2",
            "--frames_eval", "2",
            "--c40_fallback",
        ])
    )
    assert s_fb["rejected_crop_pairs"] == 0
    assert s_fb["image_format"] == "jpg" and s_fb["jpeg_quality"] == 95
    assert any(out_fb.rglob("*.jpg"))
