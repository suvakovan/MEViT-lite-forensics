"""FaceForensics++ paired c23/c40 1.3x face-crop extractor and leakage-free manifest builder."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
import time
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from src.data.datasets import (
    create_ffpp_splits,
    ffpp_source_ids,
    group_ffpp_sources,
    validate_source_disjoint_splits,
)
from src.data.face_crop import FaceCropper
from src.data.labels import FFPP, binary_label
from src.data.media import sample_video_frames
from src.data.validation import positive_int, validate_rgb_uint8

LOG = logging.getLogger(__name__)

CANONICAL_METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
AI_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MANIFEST_HEADER = [
    "image_path",
    "label",
    "domain_id",
    "split",
    "video_id",
    "source_video_id",
    "frame_index",
    "pair_id",
    "compression",
    "manipulation_method",
    "source",
]
REJECTED_HEADER = [
    "split",
    "manipulation_method",
    "video_id",
    "frame_index",
    "label",
    "source",
    "reason",
    "detail",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments for FaceForensics++ crop preparation."""
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--ffpp_root", type=Path, required=True, help="Root directory of downloaded FaceForensics++")
    p.add_argument("--out_dir", type=Path, default=Path("ffpp_crops"), help="Output directory for crops and manifests")
    p.add_argument("--ai_fake_dir", type=Path, default=None, help="Optional directory of AI-generated human face images")
    p.add_argument("--frames_train", type=int, default=12, help="Max uniformly spaced frames per training video")
    p.add_argument("--frames_eval", type=int, default=8, help="Max uniformly spaced frames per val/test video")
    p.add_argument("--scale", type=float, default=1.3, help="Face crop bounding-box expansion factor")
    p.add_argument("--image_size", type=int, default=224, help="Square crop output resolution")
    p.add_argument("--jpeg_quality", type=int, default=95, help="JPEG write quality when image_format=jpg")
    p.add_argument("--image_format", choices=["jpg", "png"], default="jpg", help="Output crop image format")
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed for source-level splits")
    p.add_argument("--train_ratio", type=float, default=0.70, help="Target train split proportion")
    p.add_argument("--val_ratio", type=float, default=0.15, help="Target validation split proportion")
    p.add_argument("--backend", choices=["auto", "mediapipe", "haar"], default="auto", help="Face detector backend")
    p.add_argument(
        "--methods",
        nargs="+",
        choices=list(CANONICAL_METHODS),
        default=list(CANONICAL_METHODS),
        help="Requested FF++ manipulation methods (original is always required)",
    )
    p.add_argument(
        "--official_splits_dir",
        type=Path,
        default=None,
        help="Optional directory with official FF++ train/val/test JSON split definitions",
    )
    p.add_argument("--resume", action="store_true", help="Resume interrupted extraction without duplicating manifest rows")
    p.add_argument("--dry_run", action="store_true", help="Inspect videos, splits and estimates without writing crops")
    p.add_argument("--max_videos", type=int, default=0, help="Optional cap on matched video pairs (0 = all)")
    p.add_argument(
        "--c40_fallback",
        action="store_true",
        help="Optionally detect face on c40 frame when c23 detection misses",
    )
    a = p.parse_args(argv)

    # Deduplicate methods while preserving canonical order.
    requested_set = set(a.methods)
    a.methods = [m for m in CANONICAL_METHODS if m in requested_set]

    if not a.ffpp_root.is_dir():
        p.error(f"--ffpp_root does not exist or is not a directory: {a.ffpp_root}")
    if a.ai_fake_dir is not None and not a.ai_fake_dir.is_dir():
        p.error(f"--ai_fake_dir does not exist or is not a directory: {a.ai_fake_dir}")
    if a.official_splits_dir is not None and not a.official_splits_dir.is_dir():
        p.error(f"--official_splits_dir does not exist or is not a directory: {a.official_splits_dir}")
    if a.frames_train <= 0 or a.frames_eval <= 0:
        p.error("--frames_train and --frames_eval must be positive integers")
    if not math.isfinite(a.scale) or a.scale <= 0:
        p.error("--scale must be finite and positive")
    if a.image_size != 224:
        p.error("--image_size must be 224 to match CompactMEViT and train_runner.py")
    if not 1 <= a.jpeg_quality <= 100:
        p.error("--jpeg_quality must be within [1, 100]")
    if not 0 <= a.seed < 2**32:
        p.error("--seed must be within [0, 2**32)")
    if not math.isfinite(a.train_ratio) or not math.isfinite(a.val_ratio):
        p.error("--train_ratio and --val_ratio must be finite")
    if not (0 < a.train_ratio < 1 and 0 < a.val_ratio < 1 and a.train_ratio + a.val_ratio < 1):
        p.error("Require 0 < train_ratio < 1, 0 < val_ratio < 1, and train_ratio + val_ratio < 1")
    if a.max_videos < 0:
        p.error("--max_videos must be nonnegative")
    return a


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via a same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp", encoding="utf-8", newline="") as handle:
        tmp = Path(handle.name)
        handle.write(text)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically without permitting NaN or Infinity."""
    atomic_write_text(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")


def atomic_write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    """Write CSV atomically via a temporary file in the target directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp", encoding="utf-8", newline="") as handle:
        tmp = Path(handle.name)
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _scan_mp4_dir(folder: Path) -> tuple[dict[str, Path], list[dict[str, Any]]]:
    """Scan deterministic sorted MP4 files in a directory, separating empty files."""
    valid: dict[str, Path] = {}
    empty: list[dict[str, Any]] = []
    for entry in sorted(folder.iterdir(), key=lambda p: p.name):
        if not entry.is_file() or entry.suffix.lower() != ".mp4":
            continue
        stem = entry.stem
        # Verify canonical FF++ numeric stem early (preserves leading zeros).
        ffpp_source_ids(stem)
        if entry.stat().st_size == 0:
            empty.append({"video_id": stem, "path": str(entry)})
            continue
        if stem in valid:
            raise ValueError(f"Duplicate video stem {stem!r} in {folder}")
        valid[stem] = entry
    return valid, empty


def discover_ffpp_videos(
    ffpp_root: Path,
    requested_methods: list[str],
) -> dict[str, Any]:
    """Discover and pair c23/c40 FF++ videos under the official directory layout."""
    orig_c23_dir = ffpp_root / "original_sequences" / "youtube" / "c23" / "videos"
    orig_c40_dir = ffpp_root / "original_sequences" / "youtube" / "c40" / "videos"
    if not orig_c23_dir.is_dir():
        raise FileNotFoundError(f"Missing original c23 videos directory: {orig_c23_dir}")
    if not orig_c40_dir.is_dir():
        raise FileNotFoundError(f"Missing original c40 videos directory: {orig_c40_dir}")

    matched_pairs: list[dict[str, Any]] = []
    missing_partners: list[dict[str, Any]] = []
    empty_files: list[dict[str, Any]] = []
    available_methods: list[str] = []
    missing_methods: list[str] = []
    missing_method_dirs: list[str] = []

    def pair_dirs(method: str, label: int, c23_dir: Path, c40_dir: Path) -> None:
        c23_map, c23_empty = _scan_mp4_dir(c23_dir) if c23_dir.is_dir() else ({}, [])
        c40_map, c40_empty = _scan_mp4_dir(c40_dir) if c40_dir.is_dir() else ({}, [])
        c23_empty_stems = {item["video_id"] for item in c23_empty}
        c40_empty_stems = {item["video_id"] for item in c40_empty}
        for item in c23_empty:
            empty_files.append({"method": method, "compression": "c23", **item})
        for item in c40_empty:
            empty_files.append({"method": method, "compression": "c40", **item})

        all_stems = sorted(set(c23_map) | set(c40_map))
        for stem in all_stems:
            if stem in c23_map and stem in c40_map:
                matched_pairs.append(
                    {
                        "method": method,
                        "label": label,
                        "video_id": stem,
                        "source_video_id": stem.split("_")[0] if "_" in stem else stem,
                        "c23_path": c23_map[stem],
                        "c40_path": c40_map[stem],
                    }
                )
            elif stem in c23_map and stem not in c40_empty_stems:
                missing_partners.append(
                    {"method": method, "video_id": stem, "present": "c23", "missing": "c40"}
                )
            elif stem in c40_map and stem not in c23_empty_stems:
                missing_partners.append(
                    {"method": method, "video_id": stem, "present": "c40", "missing": "c23"}
                )

    pair_dirs("original", binary_label(FFPP, "original"), orig_c23_dir, orig_c40_dir)

    manip_root = ffpp_root / "manipulated_sequences"
    if not manip_root.is_dir():
        raise FileNotFoundError(f"Missing manipulated_sequences directory: {manip_root}")

    for method in requested_methods:
        method_root = manip_root / method
        if not method_root.is_dir():
            missing_methods.append(method)
            continue
        c23_dir = method_root / "c23" / "videos"
        c40_dir = method_root / "c40" / "videos"
        if not c23_dir.is_dir() or not c40_dir.is_dir():
            missing_method_dirs.append(method)
        available_methods.append(method)
        pair_dirs(method, binary_label(FFPP, method), c23_dir, c40_dir)

    orig_count = sum(1 for v in matched_pairs if v["label"] == 0)
    manip_count = sum(1 for v in matched_pairs if v["label"] == 1)
    if orig_count == 0:
        raise ValueError("No matched original c23/c40 video pairs found")
    if manip_count == 0:
        raise ValueError("No matched manipulated c23/c40 video pairs found for requested methods")

    if missing_methods:
        LOG.warning(
            "Requested FF++ methods missing from %s: %s. Experiment is a subset, NOT full FF++.",
            manip_root,
            missing_methods,
        )
    if missing_method_dirs:
        LOG.warning("Methods missing c23 or c40 videos directories: %s", missing_method_dirs)

    return {
        "matched_pairs": matched_pairs,
        "missing_partners": missing_partners,
        "empty_files": empty_files,
        "available_methods": available_methods,
        "missing_methods": missing_methods,
        "missing_method_dirs": missing_method_dirs,
    }


def _select_max_videos(
    matched_pairs: list[dict[str, Any]],
    max_videos: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically cap video pairs while preserving connected groups and real/fake balance."""
    if not max_videos or max_videos >= len(matched_pairs):
        return list(matched_pairs)
    all_stems = sorted({v["video_id"] for v in matched_pairs})
    groups = group_ffpp_sources(all_stems)
    by_stem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in matched_pairs:
        by_stem[rec["video_id"]].append(rec)

    group_records: list[tuple[bool, list[dict[str, Any]]]] = []
    for grp in groups:
        recs = [r for s in sorted(grp) for r in by_stem[s]]
        has_both = any(r["label"] == 0 for r in recs) and any(r["label"] == 1 for r in recs)
        group_records.append((has_both, recs))

    rng = random.Random(seed)
    both_groups = [recs for has_both, recs in group_records if has_both]
    single_groups = [recs for has_both, recs in group_records if not has_both]
    rng.shuffle(both_groups)
    rng.shuffle(single_groups)
    ordered_groups = both_groups + single_groups

    selected: list[dict[str, Any]] = []
    selected_keys: set[tuple[str, str]] = set()
    used_groups: list[list[dict[str, Any]]] = []

    # First pick one original and one manipulated representative from as many disjoint groups as fit.
    for recs in ordered_groups:
        if len(selected) >= max_videos:
            break
        reals = [r for r in recs if r["label"] == 0]
        fakes = [r for r in recs if r["label"] == 1]
        picks: list[dict[str, Any]] = []
        if reals:
            picks.append(reals[0])
        if fakes and len(selected) + len(picks) < max_videos:
            picks.append(fakes[0])
        if picks:
            used_groups.append(recs)
            for r in picks:
                selected.append(r)
                selected_keys.add((r["method"], r["video_id"]))

    # Fill any remaining budget strictly from already selected connected groups.
    for recs in used_groups:
        for r in recs:
            if len(selected) >= max_videos:
                break
            key = (r["method"], r["video_id"])
            if key not in selected_keys:
                selected.append(r)
                selected_keys.add(key)

    selected.sort(key=lambda r: (r["method"] != "original", r["method"], r["video_id"]))
    return selected


def _load_official_splits(splits_dir: Path) -> dict[str, list[Any]]:
    """Load official FF++ train/val/test split definitions from JSON or text files."""
    candidates = {
        "train": ("train.json", "train.txt"),
        "val": ("val.json", "validation.json", "val.txt", "validation.txt"),
        "test": ("test.json", "test.txt"),
    }
    official: dict[str, list[Any]] = {}
    for split, filenames in candidates.items():
        found = next((splits_dir / name for name in filenames if (splits_dir / name).is_file()), None)
        if found is None:
            raise FileNotFoundError(f"Missing official {split} split file under {splits_dir}")
        if found.suffix.lower() == ".json":
            data = json.loads(found.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                raise ValueError(f"Official split JSON must contain a list: {found}")
            official[split] = data
        else:
            entries = []
            for raw_line in found.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.replace(",", " ").split()
                entries.append(parts if len(parts) > 1 else parts[0])
            official[split] = entries
    return official


def _inventory_hash(matched_pairs: list[dict[str, Any]]) -> str:
    payload = "|".join(f"{r['method']}:{r['video_id']}" for r in sorted(matched_pairs, key=lambda x: (x["method"], x["video_id"])))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def resolve_video_splits(
    matched_pairs: list[dict[str, Any]],
    args: argparse.Namespace,
    active_backend: str,
) -> tuple[dict[str, set[str]], dict[str, Any]]:
    """Assign deterministic connected-source splits and enforce resume compatibility."""
    video_stems = sorted({r["video_id"] for r in matched_pairs})
    inv_hash = _inventory_hash(matched_pairs)
    expected_cfg = {
        "scale": float(args.scale),
        "image_size": int(args.image_size),
        "image_format": args.image_format,
        "jpeg_quality": int(args.jpeg_quality) if args.image_format == "jpg" else None,
        "frames_train": int(args.frames_train),
        "frames_eval": int(args.frames_eval),
        "train_ratio": float(args.train_ratio),
        "val_ratio": float(args.val_ratio),
        "seed": int(args.seed),
        "methods": list(args.methods),
        "c40_fallback": bool(args.c40_fallback),
        "backend_requested": args.backend,
        "backend_active": active_backend,
        "official_splits_used": args.official_splits_dir is not None,
    }

    splits_file = args.out_dir / "video_splits.json"
    if args.resume and splits_file.is_file():
        saved = json.loads(splits_file.read_text(encoding="utf-8"))
        saved_cfg = saved.get("config", {})
        for key in (
            "scale",
            "image_size",
            "image_format",
            "jpeg_quality",
            "frames_train",
            "frames_eval",
            "train_ratio",
            "val_ratio",
            "seed",
            "methods",
            "c40_fallback",
            "backend_active",
            "official_splits_used",
        ):
            if saved_cfg.get(key) != expected_cfg.get(key):
                raise ValueError(
                    f"Resume configuration mismatch on {key!r}: "
                    f"saved={saved_cfg.get(key)!r} vs current={expected_cfg.get(key)!r}"
                )
        if saved.get("video_inventory_hash") != inv_hash:
            raise ValueError("Source video inventory changed since video_splits.json was created")
        splits = {k: set(v) for k, v in saved["splits"].items()}
        validate_source_disjoint_splits(splits)
        if set().union(*splits.values()) != set(video_stems):
            raise ValueError("Saved video_splits.json does not match discovered video stems")
        return splits, saved

    if args.resume and not splits_file.is_file() and args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileNotFoundError(f"Cannot resume in {args.out_dir}: video_splits.json is missing")

    official = _load_official_splits(args.official_splits_dir) if args.official_splits_dir else None
    splits = create_ffpp_splits(
        video_stems,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        official_splits=official,
    )
    validate_source_disjoint_splits(splits)

    groups = [sorted(g) for g in group_ffpp_sources(video_stems)]
    payload = {
        "version": 1,
        "config": expected_cfg,
        "video_inventory_hash": inv_hash,
        "splits": {k: sorted(splits[k]) for k in ("train", "val", "test")},
        "source_groups": groups,
    }
    return splits, payload


def _inspect_video(path: Path) -> dict[str, Any]:
    """Read frame count, resolution and FPS from a local MP4 without decoding frames."""
    cap = cv2.VideoCapture(str(path.resolve()))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(count) or int(count) < 1:
            raise ValueError(f"Video has no readable frames: {path}")
        if not math.isfinite(width) or not math.isfinite(height) or int(width) < 1 or int(height) < 1:
            raise ValueError(f"Video has invalid resolution: {path}")
        fps_val = float(fps) if math.isfinite(fps) and fps > 0 else None
        return {
            "frame_count": int(count),
            "width": int(width),
            "height": int(height),
            "fps": fps_val,
        }
    finally:
        cap.release()


def _dimensions_compatible(src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> bool:
    """Allow exact shape match or closely matching aspect ratio (within 2%)."""
    sh, sw = src_hw
    dh, dw = dst_hw
    if sh <= 0 or sw <= 0 or dh <= 0 or dw <= 0:
        return False
    if (sh, sw) == (dh, dw):
        return True
    src_ar = sw / sh
    dst_ar = dw / dh
    return abs(src_ar - dst_ar) / max(src_ar, dst_ar) <= 0.02


def _crop_with_bbox(
    rgb: np.ndarray,
    bbox: tuple[int, int, int, int],
    out_size: int,
    src_hw: tuple[int, int] | None = None,
) -> np.ndarray | None:
    """Apply an expanded bounding box (mapped if dimensions differ validly) and resize to RGB uint8."""
    validate_rgb_uint8(rgb)
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    if src_hw is not None and src_hw != (h, w):
        if not _dimensions_compatible(src_hw, (h, w)):
            return None
        sh, sw = src_hw
        x1 = max(0, min(w - 1, int(round(x1 * w / sw))))
        y1 = max(0, min(h - 1, int(round(y1 * h / sh))))
        x2 = max(x1 + 1, min(w, int(round(x2 * w / sw))))
        y2 = max(y1 + 1, min(h, int(round(y2 * h / sh))))
    else:
        x1 = max(0, min(w - 1, int(x1)))
        y1 = max(0, min(h - 1, int(y1)))
        x2 = max(0, min(w, int(x2)))
        y2 = max(0, min(h, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    mode = cv2.INTER_AREA if min(x2 - x1, y2 - y1) >= out_size else cv2.INTER_CUBIC
    crop = cv2.resize(rgb[y1:y2, x1:x2], (out_size, out_size), interpolation=mode)
    return np.ascontiguousarray(validate_rgb_uint8(crop, (out_size, out_size, 3)))


def _is_valid_saved_crop(path: Path, image_size: int) -> bool:
    """Verify an existing crop image file exists, decodes cleanly, and matches shape."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as img:
            arr = np.asarray(img.convert("RGB"))
        validate_rgb_uint8(arr, (image_size, image_size, 3))
        return True
    except Exception:
        return False


def _save_crop_rgb(path: Path, crop_rgb: np.ndarray, image_format: str, jpeg_quality: int) -> None:
    """Convert RGB crop to BGR and write atomically via cv2.imwrite."""
    validate_rgb_uint8(crop_rgb)
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if image_format == "jpg" else []
    suffix = f".{image_format}"
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=suffix) as handle:
        tmp = Path(handle.name)
    try:
        ok = cv2.imwrite(str(tmp), bgr, params)
        if not ok or not tmp.is_file() or tmp.stat().st_size == 0:
            raise OSError(f"Failed to write crop image: {path}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _discover_ai_images(ai_fake_dir: Path | None) -> list[Path]:
    if ai_fake_dir is None:
        return []
    return sorted(
        (p for p in ai_fake_dir.rglob("*") if p.is_file() and p.suffix.lower() in AI_IMAGE_EXTS),
        key=lambda p: p.as_posix(),
    )


def _process_ai_images(
    ai_files: list[Path],
    args: argparse.Namespace,
    cropper: FaceCropper,
    rejected_rows: list[list[Any]],
    stats: dict[str, Any],
) -> list[list[Any]]:
    """Detect/crop optional AI-generated face images as train-only FAKE domain=0 records."""
    if not ai_files:
        LOG.info("No synthetic AI training images included.")
        return []

    seen_hashes: set[str] = set()
    rows: list[list[Any]] = []
    ext = args.image_format

    for img_path in tqdm(ai_files, desc="AI fake crops", leave=False):
        try:
            raw_bytes = img_path.read_bytes()
            if not raw_bytes:
                raise ValueError("Empty image file")
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if digest in seen_hashes:
                stats["ai_duplicates_skipped"] += 1
                rejected_rows.append(["train", "ai_generated", f"ai_{digest[:16]}", 0, 1, "ai_generated", "duplicate_content_hash", img_path.name])
                continue
            seen_hashes.add(digest)

            stable_id = f"ai_{digest[:16]}"
            rel_path = Path("train") / "ai_generated" / f"{stable_id}.{ext}"
            out_path = args.out_dir / rel_path

            if args.resume and _is_valid_saved_crop(out_path, args.image_size):
                stats["ai_resumed"] += 1
            else:
                with Image.open(img_path) as im:
                    rgb = np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(im).convert("RGB")))
                validate_rgb_uint8(rgb)
                res = cropper.crop_face(rgb, scale=args.scale, out_size=args.image_size)
                if not res["face_detected"]:
                    stats["ai_rejected"] += 1
                    rejected_rows.append(["train", "ai_generated", stable_id, 0, 1, "ai_generated", "no_face_detected", img_path.name])
                    continue
                _save_crop_rgb(out_path, res["crop_rgb"], args.image_format, args.jpeg_quality)

            stats["ai_valid"] += 1
            rows.append([
                rel_path.as_posix(),
                1,
                0,
                "train",
                stable_id,
                stable_id,
                0,
                f"{stable_id}_f000000",
                "",
                "ai_generated",
                "ai_generated",
            ])
        except Exception as exc:
            stats["ai_rejected"] += 1
            rejected_rows.append(["train", "ai_generated", img_path.stem, 0, 1, "ai_generated", "invalid_image", str(exc)])
    return rows


def _process_ffpp_pairs(
    matched_pairs: list[dict[str, Any]],
    splits: dict[str, set[str]],
    args: argparse.Namespace,
    cropper: FaceCropper,
    rejected_rows: list[list[Any]],
    stats: dict[str, Any],
) -> list[list[Any]]:
    """Extract matched c23/c40 1.3x face crops with shared coordinates and strict pair atomicity."""
    stem_to_split = {stem: split for split, stems in splits.items() for stem in stems}
    manifest_rows: list[list[Any]] = []
    ext = args.image_format

    ordered_pairs = sorted(matched_pairs, key=lambda r: (stem_to_split[r["video_id"]], r["method"], r["video_id"]))
    for rec in tqdm(ordered_pairs, desc="FF++ video pairs", leave=False):
        method = rec["method"]
        video_id = rec["video_id"]
        source_video_id = rec["source_video_id"]
        label = int(rec["label"])
        split = stem_to_split[video_id]
        target_frames = args.frames_train if split == "train" else args.frames_eval

        try:
            c23_meta = _inspect_video(rec["c23_path"])
            c40_meta = _inspect_video(rec["c40_path"])
        except Exception as exc:
            stats["video_pairs_rejected"] += 1
            rejected_rows.append([split, method, video_id, -1, label, "ffpp", "corrupted_or_unreadable_video", str(exc)])
            continue

        if c23_meta["frame_count"] != c40_meta["frame_count"]:
            stats["video_pairs_rejected"] += 1
            detail = f"c23={c23_meta['frame_count']} vs c40={c40_meta['frame_count']}"
            rejected_rows.append([split, method, video_id, -1, label, "ffpp", "frame_count_mismatch", detail])
            continue

        if not _dimensions_compatible((c23_meta["height"], c23_meta["width"]), (c40_meta["height"], c40_meta["width"])):
            stats["video_pairs_rejected"] += 1
            detail = f"c23={c23_meta['width']}x{c23_meta['height']} vs c40={c40_meta['width']}x{c40_meta['height']}"
            rejected_rows.append([split, method, video_id, -1, label, "ffpp", "dimension_mismatch", detail])
            continue

        expected_indices = np.linspace(0, c23_meta["frame_count"] - 1, min(target_frames, c23_meta["frame_count"]), dtype=int).tolist()

        # Fast resume check before decoding video frames if every expected crop already exists validly.
        if args.resume:
            all_cached = True
            cached_entries = []
            for fidx in expected_indices:
                rel_c23 = Path(split) / "c23" / method / video_id / f"frame_{fidx:06d}.{ext}"
                rel_c40 = Path(split) / "c40" / method / video_id / f"frame_{fidx:06d}.{ext}"
                if _is_valid_saved_crop(args.out_dir / rel_c23, args.image_size) and _is_valid_saved_crop(args.out_dir / rel_c40, args.image_size):
                    cached_entries.append((fidx, rel_c23, rel_c40))
                else:
                    all_cached = False
                    break
            if all_cached and cached_entries:
                stats["sampled_frame_pairs"] += len(cached_entries)
                stats["valid_frame_pairs"] += len(cached_entries)
                stats["resumed_frame_pairs"] += len(cached_entries)
                stats["per_split"][split]["pairs"] += len(cached_entries)
                stats["per_method"][method]["valid"] += len(cached_entries)
                for fidx, rel_c23, rel_c40 in cached_entries:
                    pair_id = f"{method}_{video_id}_f{fidx:06d}"
                    manifest_rows.append([rel_c23.as_posix(), label, 0, split, video_id, source_video_id, fidx, pair_id, "c23", method, "ffpp"])
                    manifest_rows.append([rel_c40.as_posix(), label, 1, split, video_id, source_video_id, fidx, pair_id, "c40", method, "ffpp"])
                continue

        try:
            c23_samples = sample_video_frames(str(rec["c23_path"]), num_frames=target_frames)
            c40_samples = sample_video_frames(str(rec["c40_path"]), num_frames=target_frames)
        except Exception as exc:
            stats["video_pairs_rejected"] += 1
            rejected_rows.append([split, method, video_id, -1, label, "ffpp", "video_decode_failed", str(exc)])
            continue

        c23_by_idx = {item["frame_index"]: item["frame_rgb"] for item in c23_samples}
        c40_by_idx = {item["frame_index"]: item["frame_rgb"] for item in c40_samples}
        if list(c23_by_idx) != list(c40_by_idx):
            stats["video_pairs_rejected"] += 1
            rejected_rows.append([split, method, video_id, -1, label, "ffpp", "frame_index_mismatch", f"c23={list(c23_by_idx)} vs c40={list(c40_by_idx)}"])
            continue

        for fidx, c23_rgb in c23_by_idx.items():
            c40_rgb = c40_by_idx[fidx]
            stats["sampled_frame_pairs"] += 1
            rel_c23 = Path(split) / "c23" / method / video_id / f"frame_{fidx:06d}.{ext}"
            rel_c40 = Path(split) / "c40" / method / video_id / f"frame_{fidx:06d}.{ext}"
            out_c23 = args.out_dir / rel_c23
            out_c40 = args.out_dir / rel_c40

            if args.resume and _is_valid_saved_crop(out_c23, args.image_size) and _is_valid_saved_crop(out_c40, args.image_size):
                stats["valid_frame_pairs"] += 1
                stats["resumed_frame_pairs"] += 1
                stats["per_split"][split]["pairs"] += 1
                stats["per_method"][method]["valid"] += 1
                pair_id = f"{method}_{video_id}_f{fidx:06d}"
                manifest_rows.append([rel_c23.as_posix(), label, 0, split, video_id, source_video_id, fidx, pair_id, "c23", method, "ffpp"])
                manifest_rows.append([rel_c40.as_posix(), label, 1, split, video_id, source_video_id, fidx, pair_id, "c40", method, "ffpp"])
                continue

            # Remove any incomplete partial partner before recreating.
            out_c23.unlink(missing_ok=True)
            out_c40.unlink(missing_ok=True)

            c23_crop = None
            c40_crop = None
            reason = "no_face_detected"

            res23 = cropper.crop_face(c23_rgb, scale=args.scale, out_size=args.image_size)
            if res23["face_detected"]:
                c23_crop = res23["crop_rgb"]
                c40_crop = _crop_with_bbox(c40_rgb, res23["bbox"], args.image_size, src_hw=c23_rgb.shape[:2])
                if c40_crop is None:
                    reason = "partner_crop_invalid"
            elif args.c40_fallback:
                res40 = cropper.crop_face(c40_rgb, scale=args.scale, out_size=args.image_size)
                if res40["face_detected"]:
                    c40_crop = res40["crop_rgb"]
                    c23_crop = _crop_with_bbox(c23_rgb, res40["bbox"], args.image_size, src_hw=c40_rgb.shape[:2])
                    if c23_crop is None:
                        reason = "partner_crop_invalid"

            if c23_crop is None or c40_crop is None:
                stats["rejected_frame_pairs"] += 1
                stats["rejection_reasons"][reason] += 1
                stats["per_class_rejected"][str(label)] += 1
                stats["per_method"][method]["rejected"] += 1
                rejected_rows.append([split, method, video_id, fidx, label, "ffpp", reason, ""])
                continue

            try:
                _save_crop_rgb(out_c23, c23_crop, args.image_format, args.jpeg_quality)
                _save_crop_rgb(out_c40, c40_crop, args.image_format, args.jpeg_quality)
            except Exception as exc:
                out_c23.unlink(missing_ok=True)
                out_c40.unlink(missing_ok=True)
                stats["rejected_frame_pairs"] += 1
                stats["rejection_reasons"]["crop_write_failed"] += 1
                stats["per_class_rejected"][str(label)] += 1
                stats["per_method"][method]["rejected"] += 1
                rejected_rows.append([split, method, video_id, fidx, label, "ffpp", "crop_write_failed", str(exc)])
                continue

            stats["valid_frame_pairs"] += 1
            stats["per_split"][split]["pairs"] += 1
            stats["per_method"][method]["valid"] += 1
            pair_id = f"{method}_{video_id}_f{fidx:06d}"
            manifest_rows.append([rel_c23.as_posix(), label, 0, split, video_id, source_video_id, fidx, pair_id, "c23", method, "ffpp"])
            manifest_rows.append([rel_c40.as_posix(), label, 1, split, video_id, source_video_id, fidx, pair_id, "c40", method, "ffpp"])

    return manifest_rows


def validate_extracted_dataset(
    manifest_path: Path,
    out_dir: Path,
    image_size: int,
    seed: int,
    verify_runner: bool = True,
) -> dict[str, Any]:
    """Verify all 14 manifest/crop integrity rules and compatibility with train_runner."""
    seen_paths: set[str] = set()
    seen_keys: set[tuple[str, str, str, str, str]] = set()
    split_classes: dict[str, set[int]] = {s: set() for s in ("train", "val", "test")}
    ffpp_owners: dict[str, set[str]] = {s: set() for s in ("train", "val", "test")}
    ffpp_pair_domains: dict[tuple[str, str, str, str, str], set[int]] = defaultdict(set)
    ffpp_pair_splits: dict[str, set[str]] = defaultdict(set)

    with manifest_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != MANIFEST_HEADER:
            raise ValueError(f"Manifest header mismatch: {reader.fieldnames}")
        rows = list(reader)

    if not rows:
        raise ValueError("Generated manifest is empty")

    for row in rows:
        rel = row["image_path"]
        if rel in seen_paths:
            raise ValueError(f"Duplicate image_path in manifest: {rel}")
        seen_paths.add(rel)

        crop_path = out_dir / rel
        if not _is_valid_saved_crop(crop_path, image_size):
            raise ValueError(f"Missing or unreadable {image_size}x{image_size} RGB crop: {crop_path}")

        label = int(row["label"])
        domain = int(row["domain_id"])
        split = row["split"]
        if label not in (0, 1) or domain not in (0, 1) or split not in split_classes:
            raise ValueError(f"Invalid label/domain/split in row: {row}")

        row_key = (split, row["manipulation_method"], row["video_id"], row["frame_index"], row["domain_id"])
        if row_key in seen_keys:
            raise ValueError(f"Duplicate manifest row key: {row_key}")
        seen_keys.add(row_key)

        split_classes[split].add(label)
        if row["source"] == "ffpp":
            ffpp_owners[split].update((row["video_id"], row["source_video_id"]))
            pair_key = (split, row["manipulation_method"], row["video_id"], row["frame_index"], row["pair_id"])
            ffpp_pair_domains[pair_key].add(domain)
            ffpp_pair_splits[row["pair_id"]].add(split)

    validate_source_disjoint_splits(ffpp_owners)
    for pair_id, pair_splits in ffpp_pair_splits.items():
        if len(pair_splits) != 1:
            raise ValueError(f"FF++ pair crosses split boundaries: {pair_id} -> {pair_splits}")
    for pair_key, doms in ffpp_pair_domains.items():
        if doms != {0, 1}:
            raise ValueError(f"FF++ pair lacks matched c23/c40 domains: {pair_key} -> {doms}")

    for split in ("train", "val", "test"):
        if split_classes[split] != {0, 1}:
            raise ValueError(f"Split {split!r} must contain both REAL (0) and FAKE (1); found {split_classes[split]}")

    runner_counts: dict[str, int] = {}
    if verify_runner:
        from src.training.train_runner import ffpp_datasets, read_manifest

        pairs, generated = read_manifest(manifest_path)
        train_ds, train_labels, val_ds = ffpp_datasets(
            SimpleNamespace(csv_path=manifest_path, max_samples=0, seed=seed, image_size=image_size)
        )
        runner_counts = {
            "runner_pairs": len(pairs),
            "runner_ai_records": len(generated),
            "runner_train_sources": len(train_ds),
            "runner_train_labels": len(train_labels),
            "runner_val_frames": len(val_ds),
        }

    return {"total_manifest_rows": len(rows), **runner_counts}


def _directory_size_bytes(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def run_preparation(args: argparse.Namespace) -> dict[str, Any]:
    """Execute FF++ crop discovery, splitting, extraction (or dry run), and manifest validation."""
    started = time.monotonic()

    if not args.dry_run and not args.resume and args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory {args.out_dir} is not empty; pass --resume or choose another --out_dir")

    discovery = discover_ffpp_videos(args.ffpp_root, args.methods)
    matched_pairs = _select_max_videos(discovery["matched_pairs"], args.max_videos, args.seed)
    ai_files = _discover_ai_images(args.ai_fake_dir)

    if args.dry_run:
        splits, split_payload = resolve_video_splits(matched_pairs, args, args.backend)
        stem_to_split = {stem: s for s, stems in splits.items() for stem in stems}
        est_crops = 0
        split_video_counts = Counter()
        for rec in matched_pairs:
            s = stem_to_split[rec["video_id"]]
            split_video_counts[s] += 1
            est_crops += 2 * (args.frames_train if s == "train" else args.frames_eval)
        est_crops += len(ai_files)
        est_mb = est_crops * (0.045 if args.image_format == "jpg" else 0.110)
        summary = {
            "dry_run": True,
            "original_videos": sum(1 for v in matched_pairs if v["label"] == 0),
            "manipulated_videos": sum(1 for v in matched_pairs if v["label"] == 1),
            "matched_video_pairs": len(matched_pairs),
            "missing_compression_partners": len(discovery["missing_partners"]),
            "empty_files": len(discovery["empty_files"]),
            "available_methods": discovery["available_methods"],
            "missing_methods": discovery["missing_methods"],
            "is_full_ffpp": set(discovery["available_methods"]) == set(CANONICAL_METHODS),
            "ai_fake_candidates": len(ai_files),
            "split_videos": dict(split_video_counts),
            "source_groups": len(split_payload["source_groups"]),
            "estimated_total_crops": est_crops,
            "estimated_storage_mb": round(est_mb, 2),
        }
        LOG.info("Dry-run summary: %s", summary)
        print(json.dumps(summary, indent=2))
        return summary

    rejected_rows: list[list[Any]] = []
    for item in discovery["missing_partners"]:
        rejected_rows.append(["unassigned", item["method"], item["video_id"], -1, 0 if item["method"] == "original" else 1, "ffpp", "missing_compression_partner", f"present={item['present']} missing={item['missing']}"])
    for item in discovery["empty_files"]:
        rejected_rows.append(["unassigned", item["method"], item["video_id"], -1, 0 if item["method"] == "original" else 1, "ffpp", "empty_video_file", item["compression"]])

    stats: dict[str, Any] = {
        "sampled_frame_pairs": 0,
        "valid_frame_pairs": 0,
        "rejected_frame_pairs": 0,
        "resumed_frame_pairs": 0,
        "video_pairs_rejected": 0,
        "rejection_reasons": Counter(),
        "per_class_rejected": Counter(),
        "per_split": {s: {"pairs": 0} for s in ("train", "val", "test")},
        "per_method": defaultdict(lambda: {"valid": 0, "rejected": 0}),
        "ai_valid": 0,
        "ai_rejected": 0,
        "ai_resumed": 0,
        "ai_duplicates_skipped": 0,
    }

    with FaceCropper(model_selection=1, min_detection_confidence=0.5, backend=args.backend) as cropper:
        LOG.info("Active face detector backend: %s (fallback_reason=%s)", cropper.backend, cropper.fallback_reason)
        splits, split_payload = resolve_video_splits(matched_pairs, args, cropper.backend)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(args.out_dir / "video_splits.json", split_payload)

        ffpp_rows = _process_ffpp_pairs(matched_pairs, splits, args, cropper, rejected_rows, stats)
        ai_rows = _process_ai_images(ai_files, args, cropper, rejected_rows, stats)
        active_backend = cropper.backend

    all_rows = ffpp_rows + ai_rows
    all_rows.sort(key=lambda r: (r[3], r[9], r[4], int(r[6]), int(r[2])))

    manifest_path = args.out_dir / "ffpp_splits.csv"
    rejected_path = args.out_dir / "rejected_samples.csv"
    atomic_write_csv(manifest_path, MANIFEST_HEADER, all_rows)
    atomic_write_csv(rejected_path, REJECTED_HEADER, rejected_rows)

    runner_info = validate_extracted_dataset(manifest_path, args.out_dir, args.image_size, args.seed, verify_runner=True)

    split_counts = Counter(r[3] for r in all_rows)
    label_counts = Counter(int(r[1]) for r in all_rows)
    domain_counts = Counter(int(r[2]) for r in all_rows)
    method_crop_counts = Counter(r[9] for r in all_rows)
    sampled = stats["sampled_frame_pairs"]
    detection_rate = (stats["valid_frame_pairs"] / sampled) if sampled else 0.0
    total_bytes = _directory_size_bytes(args.out_dir)
    elapsed = time.monotonic() - started

    summary = {
        "dry_run": False,
        "experiment_scope": "full_ffpp" if set(discovery["available_methods"]) == set(CANONICAL_METHODS) else f"subset:{','.join(discovery['available_methods'])}",
        "is_full_ffpp": set(discovery["available_methods"]) == set(CANONICAL_METHODS),
        "available_methods": discovery["available_methods"],
        "missing_methods": discovery["missing_methods"],
        "original_videos": sum(1 for v in matched_pairs if v["label"] == 0),
        "manipulated_videos": sum(1 for v in matched_pairs if v["label"] == 1),
        "matched_video_pairs": len(matched_pairs),
        "video_pairs_rejected": stats["video_pairs_rejected"],
        "missing_compression_partners": len(discovery["missing_partners"]),
        "empty_files": len(discovery["empty_files"]),
        "total_sampled_frame_pairs": sampled,
        "valid_crop_pairs": stats["valid_frame_pairs"],
        "rejected_crop_pairs": stats["rejected_frame_pairs"],
        "resumed_crop_pairs": stats["resumed_frame_pairs"],
        "detection_success_rate": round(detection_rate, 6),
        "real_crop_count": label_counts[0],
        "fake_crop_count": label_counts[1],
        "synthetic_ai_crop_count": stats["ai_valid"],
        "ai_rejected_count": stats["ai_rejected"],
        "ai_duplicates_skipped": stats["ai_duplicates_skipped"],
        "train_count": split_counts["train"],
        "val_count": split_counts["val"],
        "test_count": split_counts["test"],
        "c23_count": domain_counts[0] - stats["ai_valid"],
        "c40_count": domain_counts[1],
        "domain_0_count": domain_counts[0],
        "domain_1_count": domain_counts[1],
        "per_split_video_counts": {k: len(v) for k, v in splits.items()},
        "per_split_crop_counts": dict(split_counts),
        "per_method_crop_counts": dict(method_crop_counts),
        "per_method_pair_stats": {k: dict(v) for k, v in stats["per_method"].items()},
        "rejection_reasons": dict(stats["rejection_reasons"]),
        "per_class_rejected": dict(stats["per_class_rejected"]),
        "total_output_bytes": total_bytes,
        "total_output_mb": round(total_bytes / (1024 * 1024), 3),
        "extraction_duration_seconds": round(elapsed, 3),
        "active_detector_backend": active_backend,
        "image_format": args.image_format,
        "jpeg_quality": args.jpeg_quality if args.image_format == "jpg" else None,
        "storage_note": (
            f"JPEG quality {args.jpeg_quality} introduces an additional recompression stage."
            if args.image_format == "jpg"
            else "Lossless PNG crop output."
        ),
        "runner_validation": runner_info,
    }
    atomic_write_json(args.out_dir / "extraction_summary.json", summary)
    LOG.info(
        "FF++ prep complete | scope=%s backend=%s pairs=%d/%d (%.1f%%) REAL=%d FAKE=%d AI=%d train/val/test=%d/%d/%d %.2f MB in %.1fs",
        summary["experiment_scope"],
        active_backend,
        stats["valid_frame_pairs"],
        sampled,
        detection_rate * 100.0,
        summary["real_crop_count"],
        summary["fake_crop_count"],
        summary["synthetic_ai_crop_count"],
        summary["train_count"],
        summary["val_count"],
        summary["test_count"],
        summary["total_output_mb"],
        elapsed,
    )
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    run_preparation(args)


if __name__ == "__main__":
    main()
