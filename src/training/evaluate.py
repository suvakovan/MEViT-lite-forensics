"""Phase 7 comprehensive evaluation, validation-only calibration, Flip-TTA, JPEG sweep, and reporting."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.data.augmentations import get_jpeg_stress_transform, get_val_transforms
from src.data.datasets import (
    _rgb,
    _validate_tensor,
    seed_everything,
    validate_source_disjoint_splits,
)
from src.data.labels import FFPP, binary_label
from src.models.compact_mevit import CompactMEViT, count_parameters
from src.training.train_runner import atomic_save, setup_device

LOG = logging.getLogger(__name__)

CANONICAL_METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
_METHOD_CASE = {m.lower(): m for m in CANONICAL_METHODS}
_METHOD_CASE["original"] = "original"
AI_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
THRESHOLD_GRID = [i / 100.0 for i in range(5, 96)]
JPEG_SWEEP_QUALITIES = (100, 80, 60, 40)
MODEL_ARCH_KEYS = (
    "backbone",
    "use_srm",
    "image_size",
    "embed_dim",
    "vit_depth",
    "num_heads",
    "mlp_ratio",
    "dropout",
    "srm_channels",
)


@dataclass(frozen=True)
class EvalRecord:
    """Single manifest or external evaluation record."""

    index: int
    image_path: str
    abs_path: Path
    label: int
    domain_id: int
    split: str
    video_id: str
    source_video_id: str
    frame_index: int
    pair_id: str
    compression: str
    manipulation_method: str
    source: str
    generator: str


def _get_pyplot():
    """Import matplotlib lazily with headless Agg backend configured."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest streaming in 64 KB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sanitize_for_json(value: Any) -> Any:
    """Convert NumPy/Path objects to JSON-safe Python values and reject NaN/Inf."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite float encountered for JSON serialization: {value!r}")
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        num = float(value)
        if not math.isfinite(num):
            raise ValueError(f"Nonfinite NumPy float encountered for JSON serialization: {value!r}")
        return num
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.ndarray):
        return [sanitize_for_json(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(v) for v in value]
    if isinstance(value, dict):
        return {str(k): sanitize_for_json(v) for k, v in value.items()}
    raise TypeError(f"Unsupported type for strict JSON serialization: {type(value).__name__}")


def _write_json(path: Path, payload: Any) -> None:
    atomic_save(path, sanitize_for_json(payload))


def _write_text(path: Path, text: str) -> None:
    from tempfile import NamedTemporaryFile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp", encoding="utf-8", newline="") as stream:
        tmp = Path(stream.name)
        stream.write(text)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    from tempfile import NamedTemporaryFile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp", encoding="utf-8", newline="") as stream:
        tmp = Path(stream.name)
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments for Phase 7 evaluation."""
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to trained model weights or checkpoint")
    p.add_argument("--csv_path", type=Path, required=True, help="Path to combined evaluation manifest CSV")
    p.add_argument("--metadata_path", type=Path, default=None, help="Optional checkpoint metadata JSON path")
    p.add_argument("--ai_test_dir", type=Path, default=None, help="Optional directory of external AI-generated crops")
    p.add_argument("--celebdf_csv", type=Path, default=None, help="Optional Celeb-DF v2 zero-shot manifest CSV")
    p.add_argument("--backbone", choices=["efficientnet_b4", "efficientnet_b2"], default=None, help="Optional backbone override")
    srm_group = p.add_mutually_exclusive_group()
    srm_group.add_argument("--use_srm", action="store_true", dest="use_srm", help="Explicitly enable SRM branch")
    srm_group.add_argument("--no_srm", action="store_false", dest="use_srm", help="Explicitly disable SRM branch")
    p.set_defaults(use_srm=None)
    p.add_argument("--batch_size", type=int, default=32, help="Evaluation microbatch size (default: 32)")
    p.add_argument("--num_workers", type=int, default=0, help="DataLoader worker processes (default: 0)")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Execution device")
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42)")
    p.add_argument("--tta", action="store_true", help="Enable horizontal-flip TTA alongside single-pass inference")
    p.add_argument("--run_jpeg_sweep", action="store_true", help="Run FF++ test JPEG QF 100/80/60/40 robustness sweep")
    p.add_argument("--output_dir", type=Path, default=Path("eval_outputs"), help="Root output directory")
    p.add_argument("--exp_name", default="mevit_b4_srm", help="Experiment subfolder name")
    p.add_argument("--low_fpr_target", type=float, default=0.15, help="Max FPR target for low-false-alarm operating point")
    p.add_argument("--val_only", action="store_true", help="Run validation and threshold calibration without touching test pixels")
    p.add_argument("--max_samples", type=int, default=0, help="Diagnostic sample cap per split (0 = full evaluation)")
    p.add_argument("--dry_run", action="store_true", help="Validate checkpoint, config, and manifest without running inference")
    p.add_argument("--calibration_path", type=Path, default=None, help="Frozen calibrated_threshold.json for --test_only")
    p.add_argument("--test_only", action="store_true", help="Evaluate held-out test data using --calibration_path")
    p.add_argument("--amp", action="store_true", help="Enable CUDA FP16 autocast (default: FP32 evaluation)")
    p.add_argument(
        "--allow_unsafe_checkpoint",
        action="store_true",
        help="Opt-in to torch.load(weights_only=False) for trusted full checkpoints containing optimizer/RNG state",
    )

    a = p.parse_args(argv)
    if not a.checkpoint.is_file():
        p.error(f"--checkpoint does not exist or is not a file: {a.checkpoint}")
    if not a.csv_path.is_file():
        p.error(f"--csv_path does not exist or is not a file: {a.csv_path}")
    if a.metadata_path is not None and not a.metadata_path.is_file():
        p.error(f"--metadata_path does not exist or is not a file: {a.metadata_path}")
    if a.ai_test_dir is not None and not a.ai_test_dir.is_dir():
        p.error(f"--ai_test_dir does not exist or is not a directory: {a.ai_test_dir}")
    if a.batch_size < 1:
        p.error("--batch_size must be positive")
    if a.num_workers < 0:
        p.error("--num_workers must be nonnegative")
    if not math.isfinite(a.low_fpr_target) or not 0 < a.low_fpr_target < 1:
        p.error("--low_fpr_target must be finite and within (0, 1)")
    if not 0 <= a.seed < 2**32:
        p.error("--seed must be within [0, 2**32)")
    if a.max_samples < 0:
        p.error("--max_samples must be nonnegative")
    if not a.exp_name or "/" in a.exp_name or "\\" in a.exp_name or ".." in a.exp_name:
        p.error("--exp_name must be a single clean directory name")

    if a.val_only and a.test_only:
        p.error("--val_only and --test_only are mutually exclusive")
    if a.val_only and a.calibration_path is not None:
        p.error("--val_only calibrates from validation and cannot be combined with --calibration_path")
    if a.val_only and (a.run_jpeg_sweep or a.ai_test_dir is not None or a.celebdf_csv is not None):
        p.error("--val_only cannot be combined with test-only options (--run_jpeg_sweep, --ai_test_dir, --celebdf_csv)")
    if a.test_only and a.calibration_path is None:
        p.error("--test_only requires --calibration_path pointing to a frozen calibrated_threshold.json")
    if a.calibration_path is not None and not a.test_only:
        p.error("--calibration_path requires --test_only")
    if a.calibration_path is not None and not a.calibration_path.is_file():
        p.error(f"--calibration_path does not exist or is not a file: {a.calibration_path}")
    return a


def _strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not state_dict:
        raise ValueError("Checkpoint state_dict is empty")
    if not any(k.startswith("module.") for k in state_dict):
        return dict(state_dict)
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        new_k = k[len("module.") :] if k.startswith("module.") else k
        if new_k in cleaned:
            raise ValueError(f"Duplicate parameter key after stripping DataParallel prefix: {new_k}")
        cleaned[new_k] = v
    return cleaned


def _extract_checkpoint_payload(raw_obj: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
    """Support raw state_dict, wrapped train_runner checkpoint, legacy checkpoint, and DataParallel prefixes."""
    if not isinstance(raw_obj, dict) or not raw_obj:
        raise ValueError("Unsupported checkpoint structure; expected a state_dict or checkpoint dictionary")

    if all(isinstance(v, torch.Tensor) for v in raw_obj.values()):
        return _strip_module_prefix(raw_obj), {}, {}

    state_key = next((k for k in ("model_state_dict", "state_dict", "model") if isinstance(raw_obj.get(k), dict)), None)
    if state_key is None:
        raise ValueError("Checkpoint dict lacks tensor weights or model_state_dict/state_dict")

    state_dict = _strip_module_prefix(raw_obj[state_key])
    embedded: dict[str, Any] = {}
    for cfg_key in ("model_config", "config"):
        if isinstance(raw_obj.get(cfg_key), dict):
            embedded.update(raw_obj[cfg_key])
    extra = {
        k: raw_obj[k]
        for k in ("epoch", "best_auc", "best_epoch", "validation_metrics", "training_config", "history")
        if k in raw_obj
    }
    return state_dict, embedded, extra


def _normalize_arch_fields(raw: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "backbone" in raw and raw["backbone"] is not None:
        out["backbone"] = str(raw["backbone"])
    elif "backbone_name" in raw and raw["backbone_name"] is not None:
        out["backbone"] = str(raw["backbone_name"])
    for key in MODEL_ARCH_KEYS[1:]:
        if key in raw and raw[key] is not None:
            out[key] = raw[key]
    return out


def load_checkpoint_and_model(
    checkpoint_path: Path,
    device: torch.device,
    *,
    metadata_path: Path | None = None,
    backbone_override: str | None = None,
    use_srm_override: bool | None = None,
    allow_unsafe_checkpoint: bool = False,
) -> tuple[CompactMEViT, dict[str, Any], dict[str, Any] | None, list[dict[str, Any]] | None]:
    """Load checkpoint safely with weights_only=True by default, validate architecture, and instantiate CompactMEViT."""
    checkpoint_path = Path(checkpoint_path)
    ckpt_sha256 = sha256_file(checkpoint_path)

    try:
        raw_obj = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        if not allow_unsafe_checkpoint:
            raise RuntimeError(
                "Safe torch.load(..., weights_only=True) failed. Refusing silent unsafe pickle fallback. "
                "If this is a trusted locally generated full training checkpoint (e.g. last_epoch.pt), "
                "pass --allow_unsafe_checkpoint explicitly."
            ) from exc
        LOG.warning("Loading trusted checkpoint with weights_only=False because --allow_unsafe_checkpoint was set.")
        raw_obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    state_dict, embedded_cfg, embedded_extra = _extract_checkpoint_payload(raw_obj)

    sources: list[tuple[str, dict[str, Any]]] = []
    explicit_meta: dict[str, Any] | None = None
    if metadata_path is not None:
        explicit_meta = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        sources.append(("metadata_path", _normalize_arch_fields(explicit_meta.get("model_config", explicit_meta))))

    if embedded_cfg:
        sources.append(("checkpoint_embedded", _normalize_arch_fields(embedded_cfg)))

    adj_meta_path = checkpoint_path.parent / "best_auc_metadata.json"
    adj_meta: dict[str, Any] | None = None
    if adj_meta_path.is_file():
        adj_meta = json.loads(adj_meta_path.read_text(encoding="utf-8"))
        # Auto-apply adjacent best_auc_metadata.json architecture unless checkpoint already carries its own config
        if "model_config" in adj_meta:
            sources.append(("best_auc_metadata.json", _normalize_arch_fields(adj_meta["model_config"])))

    run_cfg_path = checkpoint_path.parent / "run_config.json"
    if run_cfg_path.is_file():
        run_cfg = json.loads(run_cfg_path.read_text(encoding="utf-8"))
        sources.append(("run_config.json", _normalize_arch_fields(run_cfg)))

    cli_overrides: dict[str, Any] = {}
    if backbone_override is not None:
        cli_overrides["backbone"] = backbone_override
    if use_srm_override is not None:
        cli_overrides["use_srm"] = bool(use_srm_override)
    if cli_overrides:
        sources.append(("cli_override", cli_overrides))

    merged: dict[str, Any] = {}
    merged_origin: dict[str, str] = {}
    for src_name, cfg in sources:
        for key, val in cfg.items():
            if key not in MODEL_ARCH_KEYS:
                continue
            if key in merged and merged[key] != val:
                raise ValueError(
                    f"Conflicting architecture setting for {key!r}: "
                    f"{merged_origin[key]}={merged[key]!r} vs {src_name}={val!r}"
                )
            merged[key] = val
            merged_origin[key] = src_name

    backbone = merged.get("backbone", "efficientnet_b4")
    use_srm = bool(merged.get("use_srm", True))
    image_size = int(merged.get("image_size", 224))
    embed_dim = int(merged.get("embed_dim", 512))
    vit_depth = int(merged.get("vit_depth", 6))
    num_heads = int(merged.get("num_heads", 8))
    mlp_ratio = float(merged.get("mlp_ratio", 4.0))
    dropout = float(merged.get("dropout", 0.1))
    srm_channels = int(merged.get("srm_channels", 128))

    if image_size != 224:
        raise ValueError(f"Unsupported model image_size={image_size}; CompactMEViT requires 224")

    model = CompactMEViT(
        backbone_name=backbone,
        pretrained=False,
        use_srm=use_srm,
        embed_dim=embed_dim,
        vit_depth=vit_depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        dropout=dropout,
        srm_channels=srm_channels,
    )
    model.load_state_dict(state_dict, strict=True)
    if use_srm:
        if model.tail.noise is None or model.tail.noise[0].filters.requires_grad:
            raise RuntimeError("SRM filter buffer must exist and remain frozen")
    else:
        if model.tail.noise is not None:
            raise RuntimeError("RGB-only model unexpectedly includes SRM branch")

    model.to(device)
    model.eval()
    param_stats = count_parameters(model)

    history_path = checkpoint_path.parent / "training_history.json"
    training_history: list[dict[str, Any]] | None = None
    if isinstance(embedded_extra.get("history"), list):
        training_history = embedded_extra["history"]
    elif history_path.is_file():
        training_history = json.loads(history_path.read_text(encoding="utf-8"))

    ref_meta = explicit_meta or adj_meta or (embedded_extra if embedded_extra.get("validation_metrics") else None)

    model_info = {
        "checkpoint_name": checkpoint_path.name,
        "checkpoint_sha256": ckpt_sha256,
        "backbone": backbone,
        "use_srm": use_srm,
        "srm_filters": 3 if use_srm else 0,
        "embed_dim": embed_dim,
        "vit_depth": vit_depth,
        "num_heads": num_heads,
        "mlp_ratio": mlp_ratio,
        "dropout": dropout,
        "srm_channels": srm_channels if use_srm else 0,
        "image_size": image_size,
        "total_parameters": param_stats["total"],
        "trainable_parameters": param_stats["trainable"],
        "frozen_parameters": param_stats["frozen"],
        "metadata_sources": [name for name, _ in sources],
    }

    LOG.info(
        "Model loaded | backbone=%s use_srm=%s embed_dim=%d vit_depth=%d num_heads=%d params=%d sha256=%s",
        backbone,
        use_srm,
        embed_dim,
        vit_depth,
        num_heads,
        param_stats["total"],
        ckpt_sha256[:16],
    )
    return model, model_info, ref_meta, training_history


def _norm_generator_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _canonical_method(raw: str, label: int, source: str) -> str:
    cleaned = raw.strip()
    if source == "ai_generated":
        return cleaned or "ai_generated"
    if not cleaned:
        return "original" if label == 0 else "manipulated"
    return _METHOD_CASE.get(cleaned.lower(), cleaned)


def load_evaluation_manifest(
    csv_path: Path,
    *,
    splits_to_verify_files: set[str],
) -> dict[str, Any]:
    """Load, validate, and leakage-check combined FF++/AI manifest without reading train pixels."""
    csv_path = Path(csv_path)
    manifest_sha256 = sha256_file(csv_path)
    ffpp_owners: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    ai_ident_splits: dict[str, str] = {}
    seen_abs_paths: set[Path] = set()
    ffpp_pair_labels: dict[tuple[str, str, str, str, int, str], dict[int, int]] = {}
    split_records: dict[str, list[EvalRecord]] = {"train": [], "val": [], "test": []}
    split_summary: dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
    missing_files: list[str] = []

    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"image_path", "label", "domain_id", "split", "video_id", "frame_index"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(
                f"Manifest missing required columns {sorted(required - set(reader.fieldnames or ()))}: {csv_path}"
            )
        has_generator_col = "generator" in (reader.fieldnames or ())

        for line_no, raw_row in enumerate(reader, 2):
            row = {k: (v or "").strip() for k, v in raw_row.items() if k}
            split = row["split"].lower()
            if split == "validation":
                split = "val"
            if split not in split_records:
                raise ValueError(f"Invalid split {row['split']!r} on line {line_no}")

            src_raw = row.get("source", "").lower() or "ffpp"
            if src_raw in {"ffpp", "faceforensics++"}:
                source = "ffpp"
            elif src_raw in {"ai_generated", "ai-generated"}:
                source = "ai_generated"
            else:
                raise ValueError(f"Unsupported source {row.get('source')!r} on line {line_no}")

            if row["domain_id"] not in ("0", "1"):
                raise ValueError(f"Invalid domain_id {row['domain_id']!r} on line {line_no}")
            domain_id = int(row["domain_id"])

            val_str = row["label"]
            label = binary_label(FFPP, int(val_str) if val_str in ("0", "1") else val_str)

            video_id = row["video_id"]
            if not video_id:
                raise ValueError(f"Empty video_id on line {line_no}")
            source_video_id = row.get("source_video_id") or video_id

            try:
                frame_index = int(row["frame_index"])
            except ValueError as exc:
                raise ValueError(f"Invalid frame_index {row['frame_index']!r} on line {line_no}") from exc
            if frame_index < 0:
                raise ValueError(f"Negative frame_index on line {line_no}")

            method = _canonical_method(row.get("manipulation_method", ""), label, source)
            comp_raw = row.get("compression", "").lower()

            if source == "ai_generated":
                if label != 1:
                    raise ValueError(f"AI-generated row must have FAKE label 1 on line {line_no}")
                if domain_id != 0:
                    raise ValueError(f"AI-generated row must have domain_id 0 on line {line_no}")
                compression = ""
                generator = (row.get("generator", "") if has_generator_col else "") or (
                    row.get("manipulation_method", "") or "ai_generated"
                )
                if _norm_generator_key(generator) == "flux1pro" and split in ("train", "val"):
                    raise ValueError(f"FLUX1_pro sample illegally placed in {split!r} split on line {line_no}")
                for ident in (video_id, source_video_id):
                    if ai_ident_splits.setdefault(ident, split) != split:
                        raise ValueError(f"AI-generated identifier {ident!r} crosses split boundaries")
            else:
                expected_comp = ("c23", "c40")[domain_id]
                if comp_raw and comp_raw != expected_comp:
                    raise ValueError(f"Compression/domain mismatch ({comp_raw!r} vs {expected_comp!r}) on line {line_no}")
                compression = expected_comp
                generator = row.get("generator", "") or method
                ffpp_owners[split].update((video_id, source_video_id))
                pair_key = (
                    split,
                    video_id,
                    source_video_id,
                    method.lower(),
                    frame_index,
                    row.get("pair_id", ""),
                )
                dom_labels = ffpp_pair_labels.setdefault(pair_key, {})
                if domain_id in dom_labels:
                    raise ValueError(f"Duplicate compression domain {domain_id} for FF++ pair on line {line_no}")
                dom_labels[domain_id] = label
                if len(dom_labels) == 2 and dom_labels[0] != dom_labels[1]:
                    raise ValueError(f"Mismatched paired c23/c40 labels for {pair_key} on line {line_no}")

            rel_path = row["image_path"]
            if not rel_path:
                raise ValueError(f"Empty image_path on line {line_no}")
            abs_path = (csv_path.parent / rel_path).resolve()
            if abs_path in seen_abs_paths:
                raise ValueError(f"Duplicate image_path in manifest: {rel_path!r} (line {line_no})")
            seen_abs_paths.add(abs_path)

            if split in splits_to_verify_files and not abs_path.is_file():
                missing_files.append(rel_path)

            rec = EvalRecord(
                index=len(split_records[split]),
                image_path=rel_path.replace("\\", "/"),
                abs_path=abs_path,
                label=label,
                domain_id=domain_id,
                split=split,
                video_id=video_id,
                source_video_id=source_video_id,
                frame_index=frame_index,
                pair_id=row.get("pair_id", ""),
                compression=compression,
                manipulation_method=method,
                source=source,
                generator=generator,
            )
            split_records[split].append(rec)
            split_summary[split]["total"] += 1
            split_summary[split][source] += 1
            if source == "ffpp":
                split_summary[split][f"ffpp_{compression}"] += 1
            else:
                split_summary[split][f"gen:{generator}"] += 1

    validate_source_disjoint_splits(ffpp_owners)
    if missing_files:
        preview = ", ".join(missing_files[:5])
        raise FileNotFoundError(f"{len(missing_files)} image files missing for evaluated split(s): {preview}")

    return {
        "manifest_sha256": manifest_sha256,
        "splits": split_records,
        "distribution": {k: dict(v) for k, v in split_summary.items()},
    }


def _subsample_records(records: list[EvalRecord], max_samples: int, seed: int) -> list[EvalRecord]:
    """Deterministically subsample diagnostic slices preserving FF++ class/compression balance first."""
    if not max_samples or max_samples >= len(records):
        return list(records)
    rng = random.Random(seed)
    buckets: dict[tuple[int, str, int], list[EvalRecord]] = defaultdict(list)
    for rec in records:
        prio = 0 if rec.source == "ffpp" else 1
        tag = rec.compression if rec.source == "ffpp" else rec.generator
        buckets[(prio, tag, rec.label)].append(rec)
    keys = sorted(buckets)
    for k in keys:
        rng.shuffle(buckets[k])
    chosen: list[EvalRecord] = []
    pos = 0
    while len(chosen) < max_samples:
        added = False
        for k in keys:
            if pos < len(buckets[k]) and len(chosen) < max_samples:
                chosen.append(buckets[k][pos])
                added = True
        if not added:
            break
        pos += 1
    chosen.sort(key=lambda r: r.index)
    return [
        EvalRecord(
            index=i,
            image_path=r.image_path,
            abs_path=r.abs_path,
            label=r.label,
            domain_id=r.domain_id,
            split=r.split,
            video_id=r.video_id,
            source_video_id=r.source_video_id,
            frame_index=r.frame_index,
            pair_id=r.pair_id,
            compression=r.compression,
            manipulation_method=r.manipulation_method,
            source=r.source,
            generator=r.generator,
        )
        for i, r in enumerate(chosen)
    ]


def load_external_ai_dir(
    ai_test_dir: Path | None,
    existing_ai_records: list[EvalRecord],
) -> tuple[list[EvalRecord], list[str]]:
    """Load preprocessed external AI test crops while deduplicating against existing manifest AI records."""
    if ai_test_dir is None:
        return [], []
    ai_test_dir = Path(ai_test_dir)
    existing_paths = {r.abs_path.resolve() for r in existing_ai_records}
    existing_hashes: set[str] = set()
    for r in existing_ai_records:
        if r.abs_path.is_file():
            existing_hashes.add(sha256_file(r.abs_path))

    records: list[EvalRecord] = []
    duplicates_excluded: list[str] = []
    candidates = sorted(
        (p for p in ai_test_dir.rglob("*") if p.is_file() and p.suffix.lower() in AI_IMAGE_EXTS),
        key=lambda p: p.as_posix(),
    )
    if not candidates:
        raise ValueError(f"No image files found under --ai_test_dir: {ai_test_dir}")

    for path in candidates:
        resolved = path.resolve()
        rel = path.relative_to(ai_test_dir).as_posix()
        digest = sha256_file(resolved)
        if resolved in existing_paths or digest in existing_hashes:
            duplicates_excluded.append(rel)
            continue
        existing_paths.add(resolved)
        existing_hashes.add(digest)
        gen = path.relative_to(ai_test_dir).parts[0] if len(path.relative_to(ai_test_dir).parts) > 1 else ai_test_dir.name
        records.append(
            EvalRecord(
                index=len(records),
                image_path=f"external_ai/{rel}",
                abs_path=resolved,
                label=1,
                domain_id=0,
                split="test",
                video_id=f"ext_ai_{digest[:16]}",
                source_video_id=f"ext_ai_{digest[:16]}",
                frame_index=0,
                pair_id="",
                compression="",
                manipulation_method="ai_generated",
                source="ai_generated",
                generator=gen,
            )
        )
    if duplicates_excluded:
        LOG.warning("Excluded %d duplicate image(s) from --ai_test_dir already present in manifest.", len(duplicates_excluded))
    return records, duplicates_excluded


def infer_video_group_fallback(image_path: str) -> str:
    """Fallback video ID extraction ONLY when explicit manifest video_id metadata is absent."""
    pure = Path(image_path.replace("\\", "/"))
    stem = pure.stem
    stripped = re.sub(r"_f\d+$", "", stem)
    if stripped != stem and stripped:
        return stripped
    if re.fullmatch(r"frame_\d+", stem) and len(pure.parts) >= 2:
        return pure.parts[-2]
    return stem


def load_celebdf_manifest(celebdf_csv: Path | None) -> dict[str, Any] | None:
    """Load optional Celeb-DF v2 zero-shot CSV cleanly, or return unavailable status if missing."""
    if celebdf_csv is None:
        return None
    celebdf_csv = Path(celebdf_csv)
    if not celebdf_csv.is_file():
        return {"status": "skipped_unavailable", "reason": f"Celeb-DF CSV not found: {celebdf_csv}"}

    records: list[EvalRecord] = []
    seen_paths: set[Path] = set()
    missing_files: list[str] = []
    with celebdf_csv.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"image_path", "label"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"Celeb-DF CSV requires image_path,label columns: {celebdf_csv}")
        has_video_id = "video_id" in (reader.fieldnames or ())
        for line_no, raw_row in enumerate(reader, 2):
            row = {k: (v or "").strip() for k, v in raw_row.items() if k}
            val_str = row["label"]
            if val_str not in ("0", "1"):
                raise ValueError(f"Celeb-DF label must be binary 0 or 1 on line {line_no}")
            label = int(val_str)
            rel_path = row["image_path"]
            abs_path = (celebdf_csv.parent / rel_path).resolve()
            if abs_path in seen_paths:
                raise ValueError(f"Duplicate image_path in Celeb-DF CSV: {rel_path}")
            seen_paths.add(abs_path)
            if not abs_path.is_file():
                missing_files.append(rel_path)
            raw_vid = row.get("video_id", "") if has_video_id else ""
            records.append(
                EvalRecord(
                    index=len(records),
                    image_path=rel_path.replace("\\", "/"),
                    abs_path=abs_path,
                    label=label,
                    domain_id=0,
                    split="celebdf_test",
                    video_id=raw_vid,
                    source_video_id=row.get("source_video_id", "") or raw_vid,
                    frame_index=int(row["frame_index"]) if row.get("frame_index") else 0,
                    pair_id="",
                    compression="",
                    manipulation_method="celebdf",
                    source="celebdf",
                    generator="celebdf",
                )
            )
    if not records:
        return {"status": "skipped_unavailable", "reason": f"Celeb-DF CSV is empty: {celebdf_csv}"}
    if missing_files:
        raise FileNotFoundError(f"Missing {len(missing_files)} image(s) referenced in Celeb-DF CSV: {missing_files[:5]}")
    return {"status": "loaded", "records": records, "has_video_ids": all(bool(r.video_id) for r in records)}


class EvalImageDataset(Dataset):
    """Memory-safe lazy RGB image loader applying Phase 3 validation/JPEG transforms."""

    def __init__(self, records: list[EvalRecord], transform):
        self.records = list(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        with Image.open(rec.abs_path) as image:
            rgb = _rgb(image)
        result = self.transform(image=rgb)
        tensor = _validate_tensor(result["image"] if isinstance(result, dict) else result)
        return tensor, idx


@torch.inference_mode()
def predict_records(
    model: CompactMEViT,
    records: list[EvalRecord],
    device: torch.device,
    *,
    batch_size: int = 32,
    num_workers: int = 0,
    amp: bool = False,
    tta: bool = False,
    jpeg_quality: int | None = None,
    desc: str = "Evaluating",
) -> tuple[list[float], list[float] | None, dict[str, Any]]:
    """Run memory-safe batched inference on CPU or CUDA; retain only scalar probabilities."""
    if not records:
        return [], ([] if tta else None), {"n": 0, "elapsed_seconds": 0.0, "ms_per_image": None, "images_per_sec": None}

    transform = get_val_transforms(224) if jpeg_quality is None else get_jpeg_stress_transform(jpeg_quality, 224)
    dataset = EvalImageDataset(records, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )

    probs_single = [0.0] * len(records)
    probs_tta = [0.0] * len(records) if tta else None
    amp_enabled = bool(amp and device.type == "cuda")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()

    model.eval()
    for images, indices in tqdm(loader, desc=desc, leave=False):
        if images.dtype != torch.float32 or images.ndim != 4 or images.shape[1:] != (3, 224, 224):
            raise ValueError(f"Expected float32 [B,3,224,224] tensor, got {images.dtype} {tuple(images.shape)}")
        if not torch.isfinite(images).all() or float(images.min()) < 0.0 or float(images.max()) > 1.0:
            raise ValueError("Input batch must be finite in [0, 1] without external ImageNet normalization")

        batch_gpu = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            logits, _ = model(batch_gpu)
        logits_fp32 = logits.float().reshape(-1)
        if not torch.isfinite(logits_fp32).all():
            raise FloatingPointError("Nonfinite model logits encountered during evaluation")
        p_orig = logits_fp32.sigmoid().cpu().tolist()

        if tta:
            flipped_gpu = torch.flip(batch_gpu, dims=[3])
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits_flip, _ = model(flipped_gpu)
            logits_flip_fp32 = logits_flip.float().reshape(-1)
            if not torch.isfinite(logits_flip_fp32).all():
                raise FloatingPointError("Nonfinite model logits encountered during TTA flipped pass")
            p_flip = logits_flip_fp32.sigmoid().cpu().tolist()
            p_avg = [0.5 * (a + b) for a, b in zip(p_orig, p_flip, strict=True)]
        else:
            p_avg = None

        for pos, rec_idx in enumerate(indices.tolist()):
            probs_single[rec_idx] = float(p_orig[pos])
            if probs_tta is not None and p_avg is not None:
                probs_tta[rec_idx] = float(p_avg[pos])

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(time.perf_counter() - started, 1e-9)
    n = len(records)
    timing = {
        "n": n,
        "device": device.type,
        "amp": amp_enabled,
        "tta": tta,
        "elapsed_seconds": elapsed,
        "ms_per_image": 1000.0 * elapsed / n,
        "images_per_sec": n / elapsed,
        "timing_note": (
            "CUDA GPU timing does not represent offline Intel CPU deployment latency."
            if device.type == "cuda"
            else "CPU PyTorch timing in training environment (distinct from quantized ONNX Runtime)."
        ),
    }
    return probs_single, probs_tta, timing


def compute_eer(y_true: list[int] | np.ndarray, y_prob: list[float] | np.ndarray) -> float | None:
    """Compute Equal Error Rate via piecewise-linear ROC intersection where FPR == FNR (1 - TPR)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite probabilities passed to compute_eer")
    fpr, tpr, _ = roc_curve(y, p, pos_label=1)
    fnr = 1.0 - tpr
    diff = fpr - fnr
    exact = np.where(np.isclose(diff, 0.0, atol=1e-12))[0]
    if len(exact):
        return float(np.clip(fpr[exact[0]], 0.0, 1.0))
    for idx in range(len(diff) - 1):
        d0, d1 = float(diff[idx]), float(diff[idx + 1])
        if d0 <= 0.0 <= d1:
            denom = d1 - d0
            alpha = (-d0 / denom) if denom > 0 else 0.0
            eer = float(fpr[idx] + alpha * (fpr[idx + 1] - fpr[idx]))
            return float(np.clip(eer, 0.0, 1.0))
    # Fallback minimal absolute gap if degenerate ROC curve
    best = int(np.argmin(np.abs(diff)))
    return float(np.clip(0.5 * (fpr[best] + fnr[best]), 0.0, 1.0))


def compute_metrics_at_threshold(
    y_true: list[int] | np.ndarray,
    y_prob: list[float] | np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute full binary classification metrics; return None (JSON null) for undefined terms."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    if y.ndim != 1 or p.shape != y.shape:
        raise ValueError("Aligned 1D labels and probabilities required")
    if len(y) > 0 and (not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or (p < 0.0).any() or (p > 1.0).any()):
        raise ValueError("Labels must be binary and probabilities finite in [0, 1]")
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Threshold must be in [0, 1], got {threshold!r}")

    n = int(len(y))
    real_count = int((y == 0).sum()) if n else 0
    fake_count = int((y == 1).sum()) if n else 0
    if n == 0:
        return {
            "n": 0,
            "real_count": 0,
            "fake_count": 0,
            "threshold": float(threshold),
            "accuracy": None,
            "balanced_accuracy": None,
            "roc_auc": None,
            "pr_auc": None,
            "precision": None,
            "recall": None,
            "specificity": None,
            "f1": None,
            "fpr": None,
            "fnr": None,
            "eer": None,
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "confusion_matrix": [[0, 0], [0, 0]],
        }

    pred = (p >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    has_both = len(np.unique(y)) == 2
    roc_auc = float(roc_auc_score(y, p)) if has_both else None
    pr_auc = float(average_precision_score(y, p)) if has_both else None
    eer = compute_eer(y, p) if has_both else None

    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else None
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else None
    balanced_accuracy = float(0.5 * (recall + specificity)) if (recall is not None and specificity is not None) else None

    if (tp + fp) > 0:
        precision = float(tp / (tp + fp))
    elif (tp + fn) > 0:
        precision = 0.0
    else:
        precision = None

    if precision is not None and recall is not None:
        f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    else:
        f1 = None

    return {
        "n": n,
        "real_count": real_count,
        "fake_count": fake_count,
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": balanced_accuracy,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
        "eer": eer,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_threshold_bundle(
    y_true: list[int],
    y_prob: list[float],
    optimal_threshold: float,
    low_fpr_threshold: float | None = None,
) -> dict[str, Any]:
    """Evaluate metrics at 0.50, calibrated optimal threshold, and optional low-FPR threshold."""
    p_arr = np.asarray(y_prob, dtype=float)
    dist = (
        {
            "mean_prob": float(np.mean(p_arr)),
            "median_prob": float(np.median(p_arr)),
            "std_prob": float(np.std(p_arr)),
            "min_prob": float(np.min(p_arr)),
            "max_prob": float(np.max(p_arr)),
            "q25_prob": float(np.quantile(p_arr, 0.25)),
            "q75_prob": float(np.quantile(p_arr, 0.75)),
        }
        if len(p_arr)
        else {}
    )
    return {
        "default_0.50": compute_metrics_at_threshold(y_true, y_prob, 0.5),
        "calibrated_optimal": compute_metrics_at_threshold(y_true, y_prob, optimal_threshold),
        "low_fpr": (
            compute_metrics_at_threshold(y_true, y_prob, low_fpr_threshold)
            if low_fpr_threshold is not None
            else None
        ),
        "prob_stats": dist,
    }


def aggregate_ffpp_videos(records: list[EvalRecord], probs: list[float]) -> list[dict[str, Any]]:
    """Aggregate FF++ frame probabilities strictly by (split, compression, manipulation_method, video_id)."""
    groups: dict[tuple[str, str, str, str], list[tuple[EvalRecord, float]]] = defaultdict(list)
    for rec, prob in zip(records, probs, strict=True):
        if rec.source != "ffpp":
            continue
        vid = rec.video_id or infer_video_group_fallback(rec.image_path)
        key = (rec.split, rec.compression, rec.manipulation_method, vid)
        groups[key].append((rec, prob))

    videos: list[dict[str, Any]] = []
    for key in sorted(groups):
        split, compression, method, video_id = key
        items = groups[key]
        labels = {r.label for r, _ in items}
        if len(labels) != 1:
            raise ValueError(f"Inconsistent frame labels within video group {key}: {labels}")
        mean_prob = float(np.mean([prob for _, prob in items]))
        videos.append(
            {
                "split": split,
                "compression": compression,
                "manipulation_method": method,
                "video_id": video_id,
                "source_video_id": items[0][0].source_video_id,
                "label": int(next(iter(labels))),
                "num_frames": len(items),
                "mean_prob": mean_prob,
            }
        )
    return videos


def calibrate_thresholds_on_series(
    y_true: list[int],
    y_prob: list[float],
    low_fpr_target: float = 0.15,
) -> dict[str, Any]:
    """Select Youden's J optimal threshold and low-FPR threshold strictly from validation observations."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        raise ValueError("Validation threshold calibration requires both REAL (0) and FAKE (1) samples")

    sweep: list[dict[str, Any]] = []
    for t in THRESHOLD_GRID:
        m = compute_metrics_at_threshold(y, p, t)
        tpr = float(m["recall"])
        tnr = float(m["specificity"])
        fpr = float(m["fpr"])
        fnr = float(m["fnr"])
        sweep.append(
            {
                "threshold": t,
                "tp": m["tp"],
                "tn": m["tn"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tpr": tpr,
                "tnr": tnr,
                "fpr": fpr,
                "fnr": fnr,
                "balanced_accuracy": float(m["balanced_accuracy"]),
                "youdens_j": float(tpr - fpr),
                "f1": float(m["f1"]),
                "accuracy": float(m["accuracy"]),
            }
        )

    best = min(
        sweep,
        key=lambda r: (
            -round(r["youdens_j"], 12),
            round(r["fpr"], 12),
            round(abs(r["threshold"] - 0.50), 12),
            r["threshold"],
        ),
    )

    eligible = [r for r in sweep if r["fpr"] <= low_fpr_target + 1e-12]
    if eligible:
        low_fpr_row = min(
            eligible,
            key=lambda r: (
                -round(r["tpr"], 12),
                round(r["fpr"], 12),
                round(abs(r["threshold"] - 0.50), 12),
                r["threshold"],
            ),
        )
        low_fpr_thresh: float | None = float(low_fpr_row["threshold"])
        low_fpr_reason: str | None = None
        low_fpr_metrics = low_fpr_row
    else:
        min_fpr = min(r["fpr"] for r in sweep)
        low_fpr_thresh = None
        low_fpr_metrics = None
        low_fpr_reason = (
            f"No candidate threshold in [0.05, 0.95] achieved FPR <= {low_fpr_target:.4f} "
            f"(minimum FPR achieved={min_fpr:.4f})"
        )

    before = compute_metrics_at_threshold(y, p, 0.50)
    return {
        "n": int(len(y)),
        "real_count": int((y == 0).sum()),
        "fake_count": int((y == 1).sum()),
        "roc_auc": before["roc_auc"],
        "pr_auc": before["pr_auc"],
        "eer": before["eer"],
        "optimal_threshold": float(best["threshold"]),
        "optimal_metrics": best,
        "low_fpr_target": float(low_fpr_target),
        "low_fpr_threshold": low_fpr_thresh,
        "low_fpr_metrics": low_fpr_metrics,
        "low_fpr_reason": low_fpr_reason,
        "val_balanced_acc_before": float(before["balanced_accuracy"]),
        "val_balanced_acc_after": float(best["balanced_accuracy"]),
        "val_fpr_before": float(before["fpr"]),
        "val_fpr_after": float(best["fpr"]),
        "sweep": sweep,
    }


def _compression_summary(
    records: list[EvalRecord],
    probs: list[float],
    videos: list[dict[str, Any]],
    image_thresh: float,
    video_thresh: float,
    low_fpr_image: float | None = None,
    low_fpr_video: float | None = None,
) -> dict[str, Any]:
    """Compute overall, c23, and c40 FF++ metrics at image and video levels."""
    ffpp_idx = [i for i, r in enumerate(records) if r.source == "ffpp"]
    img_all_y = [records[i].label for i in ffpp_idx]
    img_all_p = [probs[i] for i in ffpp_idx]

    c23_idx = [i for i in ffpp_idx if records[i].compression == "c23"]
    c40_idx = [i for i in ffpp_idx if records[i].compression == "c40"]

    vid_c23 = [v for v in videos if v["compression"] == "c23"]
    vid_c40 = [v for v in videos if v["compression"] == "c40"]

    img_overall = evaluate_threshold_bundle(img_all_y, img_all_p, image_thresh, low_fpr_image)
    img_c23 = evaluate_threshold_bundle(
        [records[i].label for i in c23_idx], [probs[i] for i in c23_idx], image_thresh, low_fpr_image
    )
    img_c40 = evaluate_threshold_bundle(
        [records[i].label for i in c40_idx], [probs[i] for i in c40_idx], image_thresh, low_fpr_image
    )
    vid_overall = evaluate_threshold_bundle(
        [v["label"] for v in videos], [v["mean_prob"] for v in videos], video_thresh, low_fpr_video
    )
    vid_c23_m = evaluate_threshold_bundle(
        [v["label"] for v in vid_c23], [v["mean_prob"] for v in vid_c23], video_thresh, low_fpr_video
    )
    vid_c40_m = evaluate_threshold_bundle(
        [v["label"] for v in vid_c40], [v["mean_prob"] for v in vid_c40], video_thresh, low_fpr_video
    )

    auc_23 = img_c23["default_0.50"]["roc_auc"]
    auc_40 = img_c40["default_0.50"]["roc_auc"]
    mean_img_auc = 0.5 * (auc_23 + auc_40) if (auc_23 is not None and auc_40 is not None) else None

    vauc_23 = vid_c23_m["default_0.50"]["roc_auc"]
    vauc_40 = vid_c40_m["default_0.50"]["roc_auc"]
    mean_vid_auc = 0.5 * (vauc_23 + vauc_40) if (vauc_23 is not None and vauc_40 is not None) else None

    return {
        "image": {
            "overall": img_overall,
            "c23": img_c23,
            "c40": img_c40,
            "mean_compression_auc": mean_img_auc,
        },
        "video": {
            "overall": vid_overall,
            "c23": vid_c23_m,
            "c40": vid_c40_m,
            "mean_compression_auc": mean_vid_auc,
        },
    }


def _strip_sweep(cal_entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in cal_entry.items() if k != "sweep"}


def build_calibration_artifact(
    *,
    exp_name: str,
    checkpoint_sha256: str,
    manifest_sha256: str,
    low_fpr_target: float,
    val_records: list[EvalRecord],
    val_probs_single: list[float],
    val_probs_tta: list[float] | None,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Build strict calibrated_threshold.json payload strictly from FF++ validation records."""
    ffpp_idx = [i for i, r in enumerate(val_records) if r.source == "ffpp"]
    if not ffpp_idx:
        raise ValueError("No FF++ validation records available for threshold calibration")

    ffpp_records = [val_records[i] for i in ffpp_idx]
    ffpp_y = [r.label for r in ffpp_records]
    ffpp_p_single = [val_probs_single[i] for i in ffpp_idx]
    val_videos_single = aggregate_ffpp_videos(ffpp_records, ffpp_p_single)

    sp_img_cal = calibrate_thresholds_on_series(ffpp_y, ffpp_p_single, low_fpr_target=low_fpr_target)
    sp_vid_cal = calibrate_thresholds_on_series(
        [v["label"] for v in val_videos_single],
        [v["mean_prob"] for v in val_videos_single],
        low_fpr_target=low_fpr_target,
    )
    sp_comp = _compression_summary(
        ffpp_records,
        ffpp_p_single,
        val_videos_single,
        sp_img_cal["optimal_threshold"],
        sp_vid_cal["optimal_threshold"],
        sp_img_cal["low_fpr_threshold"],
        sp_vid_cal["low_fpr_threshold"],
    )

    sweeps = {"single_pass_image": sp_img_cal["sweep"], "single_pass_video": sp_vid_cal["sweep"]}

    tta_block = None
    tta_selected = False
    if val_probs_tta is not None:
        ffpp_p_tta = [val_probs_tta[i] for i in ffpp_idx]
        val_videos_tta = aggregate_ffpp_videos(ffpp_records, ffpp_p_tta)
        tta_img_cal = calibrate_thresholds_on_series(ffpp_y, ffpp_p_tta, low_fpr_target=low_fpr_target)
        tta_vid_cal = calibrate_thresholds_on_series(
            [v["label"] for v in val_videos_tta],
            [v["mean_prob"] for v in val_videos_tta],
            low_fpr_target=low_fpr_target,
        )
        tta_comp = _compression_summary(
            ffpp_records,
            ffpp_p_tta,
            val_videos_tta,
            tta_img_cal["optimal_threshold"],
            tta_vid_cal["optimal_threshold"],
            tta_img_cal["low_fpr_threshold"],
            tta_vid_cal["low_fpr_threshold"],
        )
        tta_block = {"image": _strip_sweep(tta_img_cal), "video": _strip_sweep(tta_vid_cal)}
        sweeps["flip_tta_image"] = tta_img_cal["sweep"]
        sweeps["flip_tta_video"] = tta_vid_cal["sweep"]

        sp_score = (
            sp_comp["image"]["mean_compression_auc"] or -1.0,
            sp_img_cal["roc_auc"] or -1.0,
            sp_img_cal["val_balanced_acc_after"],
        )
        tta_score = (
            tta_comp["image"]["mean_compression_auc"] or -1.0,
            tta_img_cal["roc_auc"] or -1.0,
            tta_img_cal["val_balanced_acc_after"],
        )
        tta_selected = tta_score > sp_score

    selected_img = tta_block["image"] if (tta_selected and tta_block is not None) else _strip_sweep(sp_img_cal)
    selected_vid = tta_block["video"] if (tta_selected and tta_block is not None) else _strip_sweep(sp_vid_cal)

    artifact = {
        "schema_version": 1,
        "exp_name": exp_name,
        "checkpoint_sha256": checkpoint_sha256,
        "manifest_sha256": manifest_sha256,
        "calibration_split": "val",
        "calibration_source": "ffpp",
        "positive_class": "FAKE",
        "positive_label": 1,
        "default_threshold": 0.5,
        "optimal_threshold": selected_img["optimal_threshold"],
        "low_fpr_threshold": selected_img["low_fpr_threshold"],
        "val_balanced_acc_before": selected_img["val_balanced_acc_before"],
        "val_balanced_acc_after": selected_img["val_balanced_acc_after"],
        "val_fpr_before": selected_img["val_fpr_before"],
        "val_fpr_after": selected_img["val_fpr_after"],
        "single_pass": {"image": _strip_sweep(sp_img_cal), "video": _strip_sweep(sp_vid_cal)},
        "flip_tta": tta_block,
        "deployment": {
            "tta_enabled": tta_selected,
            "image_threshold": selected_img["optimal_threshold"],
            "video_threshold": selected_vid["optimal_threshold"],
            "low_fpr_image_threshold": selected_img["low_fpr_threshold"],
            "low_fpr_video_threshold": selected_vid["low_fpr_threshold"],
            "selection_basis": "validation_ffpp_only",
        },
    }
    return artifact, sweeps


def verify_frozen_calibration(
    calibration_path: Path,
    checkpoint_sha256: str,
    manifest_sha256: str,
    tta_requested: bool,
) -> dict[str, Any]:
    """Load and validate a frozen calibration JSON artifact before test-only evaluation."""
    cal = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
    if cal.get("schema_version") != 1:
        raise ValueError(f"Unsupported calibration schema_version: {cal.get('schema_version')!r}")
    if cal.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("Calibration checkpoint_sha256 does not match the provided --checkpoint")
    if cal.get("manifest_sha256") != manifest_sha256:
        raise ValueError("Calibration manifest_sha256 does not match the provided --csv_path")
    if cal.get("calibration_split") != "val" or cal.get("calibration_source") != "ffpp":
        raise ValueError("Calibration artifact must originate from validation FF++ records")
    if tta_requested and not cal.get("flip_tta"):
        raise ValueError("--tta requested in --test_only mode, but calibration artifact has no flip_tta calibration")
    if cal.get("deployment", {}).get("tta_enabled") and not tta_requested:
        raise ValueError("Frozen deployment selected TTA, so --tta must be passed in --test_only mode")
    return cal


def evaluate_manipulation_methods(
    records: list[EvalRecord],
    probs: list[float],
    videos: list[dict[str, Any]],
    image_thresh: float,
    video_thresh: float,
    low_fpr_image: float | None = None,
    low_fpr_video: float | None = None,
) -> dict[str, Any]:
    """Compare each FF++ manipulation method against original REAL samples from the same split & domain."""
    ffpp_items = [(r, p) for r, p in zip(records, probs, strict=True) if r.source == "ffpp"]
    real_items = [(r, p) for r, p in ffpp_items if r.label == 0]
    real_videos = [v for v in videos if v["label"] == 0]

    methods_report: dict[str, Any] = {}
    for method in CANONICAL_METHODS:
        m_items = [(r, p) for r, p in ffpp_items if r.manipulation_method == method]
        m_videos = [v for v in videos if v["manipulation_method"] == method]
        if not m_items:
            continue

        entry: dict[str, Any] = {"image": {}, "video": {}}
        for scope, dom_filter in (("overall", None), ("c23", "c23"), ("c40", "c40")):
            fakes = [(r, p) for r, p in m_items if dom_filter is None or r.compression == dom_filter]
            reals = [(r, p) for r, p in real_items if dom_filter is None or r.compression == dom_filter]
            if fakes:
                combined = reals + fakes
                entry["image"][scope] = evaluate_threshold_bundle(
                    [r.label for r, _ in combined],
                    [p for _, p in combined],
                    image_thresh,
                    low_fpr_image,
                )

            vfakes = [v for v in m_videos if dom_filter is None or v["compression"] == dom_filter]
            vreals = [v for v in real_videos if dom_filter is None or v["compression"] == dom_filter]
            if vfakes:
                vcombined = vreals + vfakes
                entry["video"][scope] = evaluate_threshold_bundle(
                    [v["label"] for v in vcombined],
                    [v["mean_prob"] for v in vcombined],
                    video_thresh,
                    low_fpr_video,
                )
        methods_report[method] = entry
    return methods_report


def evaluate_ai_generators(
    ai_records: list[EvalRecord],
    ai_probs: list[float],
    image_thresh: float,
    low_fpr_image: float | None = None,
    *,
    ffpp_real_records: list[EvalRecord] | None = None,
    ffpp_real_probs: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate AI-generated images per generator without fabricating single-class ROC-AUC."""
    by_gen: dict[str, list[tuple[EvalRecord, float]]] = defaultdict(list)
    for rec, prob in zip(ai_records, ai_probs, strict=True):
        by_gen[rec.generator].append((rec, prob))

    report: dict[str, Any] = {}
    bins = np.linspace(0.0, 1.0, 11)
    for gen in sorted(by_gen):
        items = by_gen[gen]
        y = [r.label for r, _ in items]
        p = [prob for _, prob in items]
        bundle = evaluate_threshold_bundle(y, p, image_thresh, low_fpr_image)
        hist_counts, _ = np.histogram(p, bins=bins)
        entry: dict[str, Any] = {
            "n": len(items),
            "roc_auc": None,
            "eer": None,
            "balanced_accuracy": None,
            "single_class_note": "All samples are FAKE (label=1); ROC-AUC, EER and balanced accuracy are undefined.",
            "metrics": bundle,
            "prob_histogram_10bins": [int(c) for c in hist_counts.tolist()],
        }

        if ffpp_real_records and ffpp_real_probs:
            ref_items = [(r, prob) for r, prob in zip(ffpp_real_records, ffpp_real_probs, strict=True) if r.label == 0]
            if ref_items:
                ref_y = [r.label for r, _ in ref_items] + y
                ref_p = [prob for _, prob in ref_items] + p
                entry["vs_ffpp_test_original_reference"] = {
                    "note": (
                        "Optional two-class comparison pairing generator FAKEs with held-out FF++ test original REALs; "
                        "subject to cross-source domain bias (YouTube video crops vs synthetic still images)."
                    ),
                    "real_reference_source": "ffpp_test_original",
                    "metrics": evaluate_threshold_bundle(ref_y, ref_p, image_thresh, low_fpr_image),
                }
        report[gen] = entry
    return report


def evaluate_celebdf(
    celeb_data: dict[str, Any] | None,
    model: CompactMEViT,
    device: torch.device,
    args: argparse.Namespace,
    image_thresh: float,
    video_thresh: float,
    low_fpr_image: float | None,
    low_fpr_video: float | None,
) -> dict[str, Any] | None:
    """Zero-shot evaluation on optional Celeb-DF v2 CSV using frozen thresholds."""
    if celeb_data is None:
        return None
    if celeb_data["status"] != "loaded":
        return celeb_data

    records: list[EvalRecord] = celeb_data["records"]
    if args.max_samples > 0:
        records = _subsample_records(records, args.max_samples, args.seed)
    p_single, p_tta, timing = predict_records(
        model,
        records,
        device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        amp=args.amp,
        tta=args.tta,
        desc="Celeb-DF zero-shot",
    )
    y = [r.label for r in records]
    result: dict[str, Any] = {
        "status": "evaluated",
        "protocol": "zero_shot_frozen_threshold",
        "n": len(records),
        "timing": timing,
        "single_pass": {"image": evaluate_threshold_bundle(y, p_single, image_thresh, low_fpr_image)},
    }
    has_videos = bool(celeb_data.get("has_video_ids"))
    if has_videos:
        def _vid_agg(probs: list[float]):
            by_vid: dict[str, list[tuple[int, float]]] = defaultdict(list)
            for rec, prob in zip(records, probs, strict=True):
                by_vid[rec.video_id].append((rec.label, prob))
            vy, vp = [], []
            for vid, vals in sorted(by_vid.items()):
                if len({lbl for lbl, _ in vals}) != 1:
                    raise ValueError(f"Inconsistent labels for Celeb-DF video {vid!r}")
                vy.append(vals[0][0])
                vp.append(float(np.mean([pr for _, pr in vals])))
            return evaluate_threshold_bundle(vy, vp, video_thresh, low_fpr_video)

        result["single_pass"]["video"] = _vid_agg(p_single)
        if p_tta is not None:
            result["flip_tta"] = {
                "image": evaluate_threshold_bundle(y, p_tta, image_thresh, low_fpr_image),
                "video": _vid_agg(p_tta),
            }
    elif p_tta is not None:
        result["flip_tta"] = {"image": evaluate_threshold_bundle(y, p_tta, image_thresh, low_fpr_image)}
    return result


def evaluate_jpeg_sweep(
    ffpp_test_records: list[EvalRecord],
    baseline_probs_single: list[float],
    baseline_probs_tta: list[float] | None,
    model: CompactMEViT,
    device: torch.device,
    args: argparse.Namespace,
    sp_thresh: float,
    tta_thresh: float | None,
) -> dict[str, Any]:
    """Evaluate FF++ test records across untouched stored crop and JPEG QF 100/80/60/40 without chaining."""
    if not ffpp_test_records:
        raise ValueError("No FF++ test records available for JPEG sweep")

    y_all = [r.label for r in ffpp_test_records]
    c23_idx = [i for i, r in enumerate(ffpp_test_records) if r.compression == "c23"]
    c40_idx = [i for i, r in enumerate(ffpp_test_records) if r.compression == "c40"]

    def _subset_metrics(probs: list[float], thresh: float) -> dict[str, Any]:
        return {
            "overall": compute_metrics_at_threshold(y_all, probs, thresh),
            "c23": compute_metrics_at_threshold([y_all[i] for i in c23_idx], [probs[i] for i in c23_idx], thresh),
            "c40": compute_metrics_at_threshold([y_all[i] for i in c40_idx], [probs[i] for i in c40_idx], thresh),
        }

    def _drops(base: dict[str, Any], cur: dict[str, Any]) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for metric_key in ("roc_auc", "balanced_accuracy", "accuracy", "f1"):
            b, c = base.get(metric_key), cur.get(metric_key)
            out[f"{metric_key}_drop_pp"] = (100.0 * (b - c)) if (b is not None and c is not None) else None
        return out

    results: dict[str, Any] = {
        "note": (
            "Each QF recompresses directly from the stored FF++ test crop (which was originally saved at JPEG QF 95). "
            "No sequential 100->80->60->40 recompression is performed. QF 100 is still a recompression pass."
        ),
        "single_pass": {},
        "flip_tta": {} if args.tta else None,
    }

    base_sp = _subset_metrics(baseline_probs_single, sp_thresh)
    results["single_pass"]["baseline_stored"] = {
        scope: {**m, **_drops(m, m)} for scope, m in base_sp.items()
    }
    if args.tta and baseline_probs_tta is not None and tta_thresh is not None:
        base_tta = _subset_metrics(baseline_probs_tta, tta_thresh)
        results["flip_tta"]["baseline_stored"] = {
            scope: {**m, **_drops(m, m)} for scope, m in base_tta.items()
        }
    else:
        base_tta = None

    for qf in JPEG_SWEEP_QUALITIES:
        p_sp, p_tta, _ = predict_records(
            model,
            ffpp_test_records,
            device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            amp=args.amp,
            tta=args.tta,
            jpeg_quality=qf,
            desc=f"JPEG QF {qf}",
        )
        cur_sp = _subset_metrics(p_sp, sp_thresh)
        results["single_pass"][f"qf_{qf}"] = {
            scope: {**m, **_drops(base_sp[scope], m)} for scope, m in cur_sp.items()
        }
        if args.tta and p_tta is not None and tta_thresh is not None and base_tta is not None:
            cur_tta = _subset_metrics(p_tta, tta_thresh)
            results["flip_tta"][f"qf_{qf}"] = {
                scope: {**m, **_drops(base_tta[scope], m)} for scope, m in cur_tta.items()
            }

    return results


def _plot_confusion_matrices(out_path: Path, panels: list[tuple[str, list[list[int]]]]) -> None:
    plt = _get_pyplot()
    cols = max(1, len(panels))
    fig, axes = plt.subplots(1, cols, figsize=(4.4 * cols, 4.0), squeeze=False)
    for ax, (title, cm) in zip(axes[0], panels):
        arr = np.asarray(cm, dtype=int)
        ax.imshow(arr, cmap="Blues")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([0, 1], labels=["Pred REAL (0)", "Pred FAKE (1)"])
        ax.set_yticks([0, 1], labels=["True REAL (0)", "True FAKE (1)"])
        vmax = max(int(arr.max()), 1)
        for i in range(2):
            for j in range(2):
                val = int(arr[i, j])
                color = "white" if val > 0.55 * vmax else "black"
                ax.text(j, i, f"{val}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_curves(out_path: Path, curves: list[tuple[str, list[int], list[float]]]) -> None:
    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    drawn = 0
    for label, y, p in curves:
        if len(y) and len(set(y)) == 2:
            fpr, tpr, _ = roc_curve(y, p, pos_label=1)
            auc = roc_auc_score(y, p)
            ax.plot(fpr, tpr, linewidth=2.0, label=f"{label} (AUC={auc:.4f})")
            drawn += 1
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Random (0.50)")
    if drawn == 0:
        ax.text(0.5, 0.5, "No two-class ROC subsets available", ha="center", va="center")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("MEViT ROC Curves")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_pr_curves(out_path: Path, curves: list[tuple[str, list[int], list[float]]]) -> None:
    from sklearn.metrics import precision_recall_curve

    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    drawn = 0
    for label, y, p in curves:
        if len(y) and len(set(y)) == 2:
            prec, rec, _ = precision_recall_curve(y, p, pos_label=1)
            ap = average_precision_score(y, p)
            ax.plot(rec, prec, linewidth=2.0, label=f"{label} (AP={ap:.4f})")
            drawn += 1
    if drawn == 0:
        ax.text(0.5, 0.5, "No two-class PR subsets available", ha="center", va="center")
    ax.set_xlabel("Recall (FAKE)")
    ax.set_ylabel("Precision (FAKE)")
    ax.set_title("MEViT Precision-Recall Curves")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_threshold_calibration(
    out_path: Path,
    sweep: list[dict[str, Any]],
    optimal_thresh: float,
    low_fpr_thresh: float | None,
) -> None:
    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    if sweep:
        ts = [r["threshold"] for r in sweep]
        ax.plot(ts, [r["balanced_accuracy"] for r in sweep], label="Balanced Accuracy", linewidth=2.0)
        ax.plot(ts, [r["youdens_j"] for r in sweep], label="Youden's J (TPR - FPR)", linewidth=2.0)
        ax.plot(ts, [r["fpr"] for r in sweep], label="FPR", linewidth=1.8)
        ax.plot(ts, [r["tpr"] for r in sweep], label="TPR (Recall)", linewidth=1.8)
        ax.axvline(0.50, color="gray", linestyle=":", label="Default 0.50")
        ax.axvline(optimal_thresh, color="black", linestyle="--", label=f"Optimal {optimal_thresh:.2f}")
        if low_fpr_thresh is not None:
            ax.axvline(low_fpr_thresh, color="green", linestyle="-.", label=f"Low-FPR {low_fpr_thresh:.2f}")
        ax.legend(loc="best", fontsize=8)
    else:
        ax.text(0.5, 0.5, "Calibration sweep unavailable", ha="center", va="center")
    ax.set_xlabel("Decision Threshold (p_fake >= threshold)")
    ax.set_ylabel("Metric Value")
    ax.set_title("Validation-Only Threshold Calibration")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_manipulation_comparison(out_path: Path, manip_report: dict[str, Any], split_label: str) -> None:
    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    methods = [m for m in CANONICAL_METHODS if m in manip_report]
    if methods:
        x = np.arange(len(methods))
        width = 0.25
        auc_vals = [(manip_report[m]["image"].get("overall", {}).get("calibrated_optimal", {}).get("roc_auc") or 0.0) for m in methods]
        c23_vals = [(manip_report[m]["image"].get("c23", {}).get("calibrated_optimal", {}).get("roc_auc") or 0.0) for m in methods]
        c40_vals = [(manip_report[m]["image"].get("c40", {}).get("calibrated_optimal", {}).get("roc_auc") or 0.0) for m in methods]
        ax.bar(x - width, auc_vals, width, label="Overall Image AUC")
        ax.bar(x, c23_vals, width, label="c23 Image AUC")
        ax.bar(x + width, c40_vals, width, label="c40 Image AUC")
        ax.set_xticks(x, methods)
        ax.set_ylim(0.0, 1.05)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No FF++ manipulation subsets evaluated", ha="center", va="center")
    ax.set_ylabel("ROC-AUC")
    ax.set_title(f"Manipulation-Wise Performance ({split_label})")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_compression_comparison(out_path: Path, comp_report: dict[str, Any], split_label: str) -> None:
    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    labels = ["Image c23", "Image c40", "Video c23", "Video c40"]
    items = [
        comp_report["image"]["c23"]["calibrated_optimal"],
        comp_report["image"]["c40"]["calibrated_optimal"],
        comp_report["video"]["c23"]["calibrated_optimal"],
        comp_report["video"]["c40"]["calibrated_optimal"],
    ]
    aucs = [m.get("roc_auc") or 0.0 for m in items]
    bal_accs = [m.get("balanced_accuracy") or 0.0 for m in items]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, aucs, w, label="ROC-AUC")
    ax.bar(x + w / 2, bal_accs, w, label="Balanced Accuracy")
    ax.set_xticks(x, labels)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"c23 vs c40 Comparison ({split_label})")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_tta_comparison(
    out_path: Path,
    sp_comp: dict[str, Any],
    tta_comp: dict[str, Any],
    split_label: str,
) -> None:
    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    cats = ["Image Overall", "Image c23", "Image c40", "Video Overall"]
    sp_vals = [
        sp_comp["image"]["overall"]["calibrated_optimal"]["roc_auc"] or 0.0,
        sp_comp["image"]["c23"]["calibrated_optimal"]["roc_auc"] or 0.0,
        sp_comp["image"]["c40"]["calibrated_optimal"]["roc_auc"] or 0.0,
        sp_comp["video"]["overall"]["calibrated_optimal"]["roc_auc"] or 0.0,
    ]
    tta_vals = [
        tta_comp["image"]["overall"]["calibrated_optimal"]["roc_auc"] or 0.0,
        tta_comp["image"]["c23"]["calibrated_optimal"]["roc_auc"] or 0.0,
        tta_comp["image"]["c40"]["calibrated_optimal"]["roc_auc"] or 0.0,
        tta_comp["video"]["overall"]["calibrated_optimal"]["roc_auc"] or 0.0,
    ]
    x = np.arange(len(cats))
    w = 0.35
    ax.bar(x - w / 2, sp_vals, w, label="Single-Pass")
    ax.bar(x + w / 2, tta_vals, w, label="Flip-TTA")
    ax.set_xticks(x, cats)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("ROC-AUC")
    ax.set_title(f"Single-Pass vs Horizontal-Flip TTA ({split_label})")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_jpeg_degradation(out_path: Path, jpeg_report: dict[str, Any]) -> None:
    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    stages = ["baseline_stored", "qf_100", "qf_80", "qf_60", "qf_40"]
    labels = ["Stored Crop", "QF 100", "QF 80", "QF 60", "QF 40"]
    for mode_key, mode_label in (("single_pass", "Single-Pass"), ("flip_tta", "Flip-TTA")):
        mode_data = jpeg_report.get(mode_key)
        if not mode_data:
            continue
        for scope, style in (("overall", "-o"), ("c23", "--s"), ("c40", ":^")):
            vals = [mode_data[s][scope]["roc_auc"] for s in stages]
            if all(v is not None for v in vals):
                ax.plot(labels, vals, style, linewidth=1.8, label=f"{mode_label} {scope}")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("JPEG Recompression Robustness Sweep (FF++ Test)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_training_curves(out_path: Path, history: list[dict[str, Any]]) -> None:
    plt = _get_pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    epochs = [h["epoch"] for h in history]
    axes[0].plot(epochs, [h.get("train_loss") for h in history], label="Train Loss")
    axes[0].plot(epochs, [h.get("val_loss") for h in history], label="Val BCE")
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, [h.get("train_accuracy") for h in history], label="Train Acc")
    axes[1].plot(epochs, [h.get("val_accuracy") for h in history], label="Val Acc")
    axes[1].set_title("Accuracy Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    axes[2].plot(epochs, [h.get("c23_auc") for h in history], label="c23 AUC")
    axes[2].plot(epochs, [h.get("c40_auc") for h in history], label="c40 AUC")
    axes[2].plot(epochs, [h.get("mean_val_auc") for h in history], label="Mean Val AUC", linewidth=2.0)
    best_ep = history[-1].get("best_epoch")
    if best_ep is not None:
        axes[2].axvline(best_ep, color="black", linestyle="--", label=f"Best Epoch ({best_ep})")
    axes[2].set_title("Validation ROC-AUC")
    axes[2].set_xlabel("Epoch")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _fmt(v: float | int | None, pct: bool = False) -> str:
    if v is None:
        return "null"
    if isinstance(v, int) and not isinstance(v, bool):
        return str(v)
    return f"{100.0 * v:.2f}%" if pct else f"{v:.4f}"


def _build_markdown_summary(report: dict[str, Any]) -> str:
    """Render comprehensive scientific Phase 7 summary markdown."""
    m = report["model"]
    cal = report["calibration"]
    dep = cal["deployment"]
    lines = [
        f"# Phase 7 Evaluation Report — {report['exp_name']}",
        "",
        "## 1. Experiment Configuration & Model Architecture",
        f"- Mode: `{report['mode']}` (diagnostic=`{report['diagnostic']}`, max_samples=`{report['max_samples']}`)",
        f"- Backbone: `{m['backbone']}`, `use_srm={m['use_srm']}`, SRM filters=`{m['srm_filters']}`",
        f"- Transformer: `embed_dim={m['embed_dim']}`, `vit_depth={m['vit_depth']}`, `num_heads={m['num_heads']}`, `image_size={m['image_size']}`",
        f"- Parameters: `{m['total_parameters']:,}` total (`{m['trainable_parameters']:,}` trainable, `{m['frozen_parameters']:,}` frozen)",
        f"- Checkpoint: `{m['checkpoint_name']}` (SHA-256: `{m['checkpoint_sha256']}`)",
        f"- Manifest SHA-256: `{report['manifest_sha256']}`",
        "",
        "## 2. Dataset Distribution & Split Methodology",
        "- Classification mapping: `0 = REAL`, `1 = FAKE` (no label inversion applied).",
        "- Split methodology: Source-disjoint connected components (`ffpp_source_ids` + `validate_source_disjoint_splits`). Custom subset splits are NOT claimed to reproduce the complete official FF++ benchmark split.",
        f"- Manifest counts: `{json.dumps(report['dataset_distribution'])}`",
        "",
        "## 3. Threshold Calibration Protocol (Validation FF++ Only)",
        f"- Calibration split/source: `{cal['calibration_split']}` / `{cal['calibration_source']}` (AI images, test data, Celeb-DF, and JPEG stress sets excluded).",
        f"- Selected deployment mode: `tta_enabled={dep['tta_enabled']}`, `image_threshold={dep['image_threshold']:.2f}`, `video_threshold={dep['video_threshold']:.2f}`",
        f"- Image validation before (0.50) vs after ({cal['optimal_threshold']:.2f}): Balanced Acc `{_fmt(cal['val_balanced_acc_before'], True)}` -> `{_fmt(cal['val_balanced_acc_after'], True)}`, FPR `{_fmt(cal['val_fpr_before'], True)}` -> `{_fmt(cal['val_fpr_after'], True)}`",
        f"- Low-FPR target (<= {report['low_fpr_target']:.2f}): threshold=`{cal['low_fpr_threshold']}` ({cal['single_pass']['image'].get('low_fpr_reason') or 'target achieved'})",
        "",
    ]

    if report.get("regression_against_metadata"):
        reg = report["regression_against_metadata"]
        lines.extend([
            "## 4. Checkpoint Validation Metadata Comparison",
            f"- Saved best epoch: `{reg.get('saved_best_epoch')}`",
            "| Metric | Saved Metadata | Reproduced FP32 Single-Pass | Diff (Reproduced - Saved) |",
            "|---|---:|---:|---:|",
        ])
        for k, vals in reg.get("comparisons", {}).items():
            lines.append(f"| {k} | {_fmt(vals['saved'])} | {_fmt(vals['reproduced'])} | {_fmt(vals['diff'])} |")
        lines.append("- Note: Minor numerical differences can arise from CUDA FP16 autocast during training validation versus FP32 CPU/GPU inference.")
        lines.append("")

    for split_name in ("validation", "test"):
        sec = report.get(split_name)
        if not sec or sec.get("status") == "not_evaluated":
            lines.append(f"## {split_name.title()} Results\n- Status: not evaluated in this mode.\n")
            continue
        sp = sec["ffpp"]["single_pass"]
        lines.extend([
            f"## {split_name.title()} Results (FF++ Held-Out)",
            "| Mode | Level | Subset | AUC | BalAcc (0.50) | BalAcc (Cal) | FPR (0.50 -> Cal) | FNR (Cal) | EER |",
            "|---|---|---|---:|---:|---:|---|---:|---:|",
        ])
        for mode_label, mode_data in (("Single-Pass", sp), ("Flip-TTA", sec["ffpp"].get("flip_tta"))):
            if not mode_data:
                continue
            for lvl in ("image", "video"):
                for sub in ("overall", "c23", "c40"):
                    d = mode_data[lvl][sub]["default_0.50"]
                    c = mode_data[lvl][sub]["calibrated_optimal"]
                    lines.append(
                        f"| {mode_label} | {lvl} | {sub} | {_fmt(c['roc_auc'])} | {_fmt(d['balanced_accuracy'], True)} | "
                        f"{_fmt(c['balanced_accuracy'], True)} | {_fmt(d['fpr'], True)} -> {_fmt(c['fpr'], True)} | "
                        f"{_fmt(c['fnr'], True)} | {_fmt(c['eer'])} |"
                    )
        lines.append("")
        lines.append(f"### {split_name.title()} Manipulation-Wise Performance (Reused REAL Originals)")
        lines.append("- Note: `original` REAL references from the same split/compression are reused per method comparison and never summed into overall metrics.")
        lines.append("| Method | Level | N (R/F) | AUC | Recall (Cal) | Missed (FN) |")
        lines.append("|---|---|---|---:|---:|---:|")
        for method, mdata in sec.get("manipulations", {}).items():
            for lvl in ("image", "video"):
                ov = mdata.get(lvl, {}).get("overall", {}).get("calibrated_optimal")
                if ov:
                    lines.append(
                        f"| {method} | {lvl} | {ov['real_count']}/{ov['fake_count']} | {_fmt(ov['roc_auc'])} | "
                        f"{_fmt(ov['recall'], True)} | {ov['fn']} |"
                    )
        lines.append("")

        if sec.get("ai_generators"):
            lines.append(f"### {split_name.title()} Independent AI-Generated Faces")
            lines.append("| Generator | N | Recall @0.50 | Recall @Cal | Missed @Cal | Mean Prob | Median Prob |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for gen, gdata in sec["ai_generators"].items():
                d0 = gdata["metrics"]["default_0.50"]
                dc = gdata["metrics"]["calibrated_optimal"]
                ps = gdata["metrics"]["prob_stats"]
                lines.append(
                    f"| {gen} | {gdata['n']} | {_fmt(d0['recall'], True)} | {_fmt(dc['recall'], True)} | "
                    f"{dc['fn']} | {_fmt(ps.get('mean_prob'))} | {_fmt(ps.get('median_prob'))} |"
                )
            lines.append("")

    if report.get("jpeg_sweep"):
        lines.extend([
            "## JPEG Compression Robustness Sweep (FF++ Test)",
            f"- {report['jpeg_sweep']['note']}",
            "| Mode | Stage | Overall AUC | c23 AUC | c40 AUC | Overall BalAcc | Drop (pp AUC) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for mode_label, key in (("Single-Pass", "single_pass"), ("Flip-TTA", "flip_tta")):
            mdata = report["jpeg_sweep"].get(key)
            if not mdata:
                continue
            for stg in ("baseline_stored", "qf_100", "qf_80", "qf_60", "qf_40"):
                ov = mdata[stg]["overall"]
                lines.append(
                    f"| {mode_label} | {stg} | {_fmt(ov['roc_auc'])} | {_fmt(mdata[stg]['c23']['roc_auc'])} | "
                    f"{_fmt(mdata[stg]['c40']['roc_auc'])} | {_fmt(ov['balanced_accuracy'], True)} | {_fmt(ov.get('roc_auc_drop_pp'))} |"
                )
        lines.append("")

    celeb = report.get("celebdf")
    lines.append("## Celeb-DF v2 Zero-Shot Evaluation")
    if not celeb:
        lines.append("- Not requested.")
    elif celeb.get("status") != "evaluated":
        lines.append(f"- Status: `{celeb.get('status')}` ({celeb.get('reason')})")
    else:
        im = celeb["single_pass"]["image"]["calibrated_optimal"]
        lines.append(f"- Evaluated `{im['n']}` images (AUC=`{_fmt(im['roc_auc'])}`, BalAcc=`{_fmt(im['balanced_accuracy'], True)}`, EER=`{_fmt(im['eer'])}`).")
    lines.append("")

    lines.extend([
        "## 9. Single-Pass vs Flip-TTA Comparison",
    ])
    for sname in ("validation", "test"):
        sdata = report.get(sname)
        if not sdata or sdata.get("status") != "evaluated":
            continue
        sp_ov = sdata["ffpp"]["single_pass"]["image"]["overall"]["calibrated_optimal"]
        tta_sec = sdata["ffpp"].get("flip_tta")
        if tta_sec:
            tt_ov = tta_sec["image"]["overall"]["calibrated_optimal"]
            lines.append(
                f"- {sname.title()} Image: Single-Pass AUC=`{_fmt(sp_ov['roc_auc'])}` BalAcc=`{_fmt(sp_ov['balanced_accuracy'], True)}` "
                f"vs Flip-TTA AUC=`{_fmt(tt_ov['roc_auc'])}` BalAcc=`{_fmt(tt_ov['balanced_accuracy'], True)}`."
            )
        else:
            lines.append(f"- {sname.title()}: `--tta` not enabled; single-pass inference only.")
    lines.extend([
        "",
        "## 10. False-Positive & False-Negative Analysis",
    ])
    for sname in ("validation", "test"):
        sdata = report.get(sname)
        if not sdata or sdata.get("status") != "evaluated":
            continue
        sp_img = sdata["ffpp"]["single_pass"]["image"]["overall"]
        d0, dc = sp_img["default_0.50"], sp_img["calibrated_optimal"]
        lines.append(
            f"- {sname.title()} FF++ Image Errors: at `0.50` -> FP={d0['fp']} (FPR={_fmt(d0['fpr'], True)}), "
            f"FN={d0['fn']} (FNR={_fmt(d0['fnr'], True)}); at calibrated `{dc['threshold']:.2f}` -> "
            f"FP={dc['fp']} (FPR={_fmt(dc['fpr'], True)}), FN={dc['fn']} (FNR={_fmt(dc['fnr'], True)})."
        )
    lines.extend([
        "",
        "## 11. Limitations, Recommended Threshold & Reproducibility",
        f"- Recommended validation-selected deployment configuration: `tta_enabled={dep['tta_enabled']}`, `image_threshold={dep['image_threshold']:.2f}`, `video_threshold={dep['video_threshold']:.2f}`.",
        "- GPU timing (when run on CUDA) does not represent offline Intel CPU deployment latency.",
        "- Threshold calibration trades off TPR vs FPR on validation FF++ observations and is not guaranteed to improve every metric simultaneously or calibrate out-of-distribution AI generators.",
        f"- Reproducibility: `seed={report['seed']}`, `torch={torch.__version__}`, `numpy={np.__version__}`.",
    ])
    return "\n".join(lines) + "\n"


def _flatten_metrics_rows(report: dict[str, Any]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for split_name in ("validation", "test"):
        sec = report.get(split_name)
        if not sec or sec.get("status") == "not_evaluated":
            continue
        for mode_name, mode_data in (("single_pass", sec["ffpp"]["single_pass"]), ("flip_tta", sec["ffpp"].get("flip_tta"))):
            if not mode_data:
                continue
            for lvl in ("image", "video"):
                for scope in ("overall", "c23", "c40"):
                    for tname, m in mode_data[lvl][scope].items():
                        if tname == "prob_stats" or m is None:
                            continue
                        rows.append([
                            split_name,
                            mode_name,
                            lvl,
                            scope,
                            tname,
                            m["threshold"],
                            m["n"],
                            m["real_count"],
                            m["fake_count"],
                            m["roc_auc"],
                            m["pr_auc"],
                            m["eer"],
                            m["accuracy"],
                            m["balanced_accuracy"],
                            m["precision"],
                            m["recall"],
                            m["specificity"],
                            m["f1"],
                            m["fpr"],
                            m["fnr"],
                            m["tp"],
                            m["tn"],
                            m["fp"],
                            m["fn"],
                        ])
    return rows


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Phase 7 evaluation workflow according to validated CLI options."""
    device = setup_device(args)
    seed_everything(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model, model_info, ref_meta, training_history = load_checkpoint_and_model(
        args.checkpoint,
        device,
        metadata_path=args.metadata_path,
        backbone_override=args.backbone,
        use_srm_override=args.use_srm,
        allow_unsafe_checkpoint=args.allow_unsafe_checkpoint,
    )

    if args.val_only:
        splits_to_verify = {"val"}
    elif args.test_only:
        splits_to_verify = {"test"}
    else:
        splits_to_verify = {"val", "test"}

    manifest = load_evaluation_manifest(args.csv_path, splits_to_verify_files=splits_to_verify)
    val_records: list[EvalRecord] = manifest["splits"]["val"]
    test_records: list[EvalRecord] = manifest["splits"]["test"]

    frozen_cal: dict[str, Any] | None = None
    if args.test_only:
        frozen_cal = verify_frozen_calibration(
            args.calibration_path,
            model_info["checkpoint_sha256"],
            manifest["manifest_sha256"],
            tta_requested=args.tta,
        )

    ext_ai_records, ext_ai_dups = ([], [])
    celeb_data = None
    if not args.val_only:
        existing_ai = [r for s in ("train", "val", "test") for r in manifest["splits"][s] if r.source == "ai_generated"]
        ext_ai_records, ext_ai_dups = load_external_ai_dir(args.ai_test_dir, existing_ai)
        celeb_data = load_celebdf_manifest(args.celebdf_csv)

    if args.dry_run:
        dry_summary = {
            "dry_run": True,
            "model": model_info,
            "manifest_sha256": manifest["manifest_sha256"],
            "dataset_distribution": manifest["distribution"],
            "external_ai_count": len(ext_ai_records),
            "external_ai_duplicates_excluded": len(ext_ai_dups),
            "celebdf_status": celeb_data["status"] if celeb_data else None,
            "calibration_verified": frozen_cal is not None,
        }
        print(json.dumps(sanitize_for_json(dry_summary), indent=2))
        return dry_summary

    diagnostic = args.max_samples > 0
    folder_name = f"{args.exp_name}_diagnostic_max{args.max_samples}" if diagnostic else args.exp_name
    run_dir = args.output_dir / folder_name
    run_dir.mkdir(parents=True, exist_ok=True)

    if diagnostic:
        val_records = _subsample_records(val_records, args.max_samples, args.seed)
        test_records = _subsample_records(test_records, args.max_samples, args.seed)
        if ext_ai_records:
            ext_ai_records = _subsample_records(ext_ai_records, args.max_samples, args.seed)

    # Save sanitized evaluation config (no credentials/secrets).
    eval_cfg = {
        "exp_name": args.exp_name,
        "diagnostic": diagnostic,
        "max_samples": args.max_samples,
        "mode": "val_only" if args.val_only else ("test_only" if args.test_only else "full"),
        "device": device.type,
        "amp": bool(args.amp and device.type == "cuda"),
        "tta": args.tta,
        "run_jpeg_sweep": args.run_jpeg_sweep,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "low_fpr_target": args.low_fpr_target,
        "model": model_info,
        "manifest_sha256": manifest["manifest_sha256"],
    }
    _write_json(run_dir / "evaluation_config.json", eval_cfg)

    all_frame_rows: list[list[Any]] = []
    all_video_rows: list[list[Any]] = []
    all_manip_rows: list[list[Any]] = []
    all_gen_rows: list[list[Any]] = []
    roc_curves: list[tuple[str, list[int], list[float]]] = []
    pr_curves: list[tuple[str, list[int], list[float]]] = []
    cm_panels: list[tuple[str, list[list[int]]]] = []

    sweeps: dict[str, list[dict[str, Any]]] = {}
    val_sec: dict[str, Any] = {"status": "not_evaluated"}
    test_sec: dict[str, Any] = {"status": "not_evaluated"}
    jpeg_rep: dict[str, Any] | None = None

    if frozen_cal is not None:
        cal_artifact = frozen_cal
    else:
        val_p_sp, val_p_tta, val_timing = predict_records(
            model,
            val_records,
            device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            amp=args.amp,
            tta=args.tta,
            desc="Validation",
        )
        cal_artifact, sweeps = build_calibration_artifact(
            exp_name=args.exp_name,
            checkpoint_sha256=model_info["checkpoint_sha256"],
            manifest_sha256=manifest["manifest_sha256"],
            low_fpr_target=args.low_fpr_target,
            val_records=val_records,
            val_probs_single=val_p_sp,
            val_probs_tta=val_p_tta,
        )
        # Write frozen calibration BEFORE evaluating test split!
        _write_json(run_dir / "calibrated_threshold.json", cal_artifact)
        _write_csv(
            run_dir / "threshold_sweep.csv",
            ["mode_level", "threshold", "tp", "tn", "fp", "fn", "tpr", "tnr", "fpr", "fnr", "balanced_accuracy", "youdens_j", "f1", "accuracy"],
            [
                [
                    mode_level,
                    r["threshold"],
                    r["tp"],
                    r["tn"],
                    r["fp"],
                    r["fn"],
                    r["tpr"],
                    r["tnr"],
                    r["fpr"],
                    r["fnr"],
                    r["balanced_accuracy"],
                    r["youdens_j"],
                    r["f1"],
                    r["accuracy"],
                ]
                for mode_level, rows in sweeps.items()
                for r in rows
            ],
        )
        val_sec = _finalize_split_evaluation(
            "val",
            val_records,
            val_p_sp,
            val_p_tta,
            val_timing,
            cal_artifact,
            all_frame_rows,
            all_video_rows,
            all_manip_rows,
            all_gen_rows,
            roc_curves,
            pr_curves,
            cm_panels,
        )

    if not args.val_only:
        test_p_sp, test_p_tta, test_timing = predict_records(
            model,
            test_records,
            device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            amp=args.amp,
            tta=args.tta,
            desc="Eval test",
        )
        if ext_ai_records:
            ext_sp, ext_tta, _ = predict_records(
                model,
                ext_ai_records,
                device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                amp=args.amp,
                tta=args.tta,
                desc="External AI",
            )
        else:
            ext_sp, ext_tta = [], None
        test_sec = _finalize_split_evaluation(
            "test",
            test_records,
            test_p_sp,
            test_p_tta,
            test_timing,
            cal_artifact,
            all_frame_rows,
            all_video_rows,
            all_manip_rows,
            all_gen_rows,
            roc_curves,
            pr_curves,
            cm_panels,
            ext_records=ext_ai_records,
            ext_sp=ext_sp,
            ext_tta=ext_tta,
        )
        if args.run_jpeg_sweep:
            ffpp_test_idx = [i for i, r in enumerate(test_records) if r.source == "ffpp"]
            ffpp_test_recs = [test_records[i] for i in ffpp_test_idx]
            ffpp_test_sp = [test_p_sp[i] for i in ffpp_test_idx]
            ffpp_test_tta = [test_p_tta[i] for i in ffpp_test_idx] if test_p_tta is not None else None
            sp_img_t = float(cal_artifact["single_pass"]["image"]["optimal_threshold"])
            tta_img_t = (
                float(cal_artifact["flip_tta"]["image"]["optimal_threshold"])
                if cal_artifact.get("flip_tta")
                else None
            )
            jpeg_rep = evaluate_jpeg_sweep(
                ffpp_test_recs, ffpp_test_sp, ffpp_test_tta, model, device, args, sp_img_t, tta_img_t
            )
            jpeg_rows = []
            for mode_key in ("single_pass", "flip_tta"):
                mdata = jpeg_rep.get(mode_key)
                if not mdata:
                    continue
                for stage in ("baseline_stored", "qf_100", "qf_80", "qf_60", "qf_40"):
                    for scope in ("overall", "c23", "c40"):
                        m = mdata[stage][scope]
                        jpeg_rows.append([
                            mode_key,
                            stage,
                            scope,
                            m["roc_auc"],
                            m["balanced_accuracy"],
                            m["accuracy"],
                            m["f1"],
                            m["fpr"],
                            m["fnr"],
                            m["eer"],
                            m.get("roc_auc_drop_pp"),
                            m.get("balanced_accuracy_drop_pp"),
                            m.get("accuracy_drop_pp"),
                            m.get("f1_drop_pp"),
                        ])
            _write_csv(
                run_dir / "jpeg_metrics.csv",
                ["mode", "stage", "scope", "roc_auc", "balanced_accuracy", "accuracy", "f1", "fpr", "fnr", "eer",
                 "roc_auc_drop_pp", "balanced_accuracy_drop_pp", "accuracy_drop_pp", "f1_drop_pp"],
                jpeg_rows,
            )

        if args.test_only and Path(args.calibration_path).resolve() != (run_dir / "calibrated_threshold.json").resolve():
            _write_json(run_dir / "calibrated_threshold.json", cal_artifact)
            if not (run_dir / "threshold_sweep.csv").exists():
                _write_csv(
                    run_dir / "threshold_sweep.csv",
                    ["mode_level", "threshold", "tp", "tn", "fp", "fn", "tpr", "tnr", "fpr", "fnr", "balanced_accuracy", "youdens_j", "f1", "accuracy"],
                    [],
                )

    dep_img_t = float(cal_artifact["deployment"]["image_threshold"])
    dep_vid_t = float(cal_artifact["deployment"]["video_threshold"])
    celeb_rep = evaluate_celebdf(
        celeb_data,
        model,
        device,
        args,
        dep_img_t,
        dep_vid_t,
        cal_artifact["deployment"].get("low_fpr_image_threshold"),
        cal_artifact["deployment"].get("low_fpr_video_threshold"),
    )

    regression_meta = None
    if ref_meta and val_sec.get("status") == "evaluated":
        saved_vm = ref_meta.get("validation_metrics", {})
        repro_sp = val_sec["ffpp"]["single_pass"]
        pairs_cmp = {
            "val_roc_auc": (saved_vm.get("val_roc_auc"), repro_sp["image"]["overall"]["default_0.50"]["roc_auc"]),
            "val_accuracy": (saved_vm.get("val_accuracy"), repro_sp["image"]["overall"]["default_0.50"]["accuracy"]),
            "c23_auc": (saved_vm.get("c23_auc"), repro_sp["image"]["c23"]["default_0.50"]["roc_auc"]),
            "c40_auc": (saved_vm.get("c40_auc"), repro_sp["image"]["c40"]["default_0.50"]["roc_auc"]),
            "mean_val_auc": (saved_vm.get("mean_val_auc"), repro_sp["image"]["mean_compression_auc"]),
            "c23_video_auc": (
                (saved_vm.get("c23_video") or {}).get("roc_auc"),
                repro_sp["video"]["c23"]["default_0.50"]["roc_auc"],
            ),
            "c40_video_auc": (
                (saved_vm.get("c40_video") or {}).get("roc_auc"),
                repro_sp["video"]["c40"]["default_0.50"]["roc_auc"],
            ),
        }
        regression_meta = {
            "saved_best_epoch": ref_meta.get("best_epoch"),
            "comparisons": {
                k: {
                    "saved": s,
                    "reproduced": r,
                    "diff": (r - s) if (s is not None and r is not None) else None,
                }
                for k, (s, r) in pairs_cmp.items()
            },
        }

    report = {
        "schema_version": 1,
        "exp_name": args.exp_name,
        "diagnostic": diagnostic,
        "max_samples": args.max_samples,
        "mode": eval_cfg["mode"],
        "seed": args.seed,
        "low_fpr_target": args.low_fpr_target,
        "model": model_info,
        "manifest_sha256": manifest["manifest_sha256"],
        "dataset_distribution": manifest["distribution"],
        "external_ai_duplicates_excluded": ext_ai_dups,
        "calibration": cal_artifact,
        "regression_against_metadata": regression_meta,
        "validation": val_sec,
        "test": test_sec,
        "jpeg_sweep": jpeg_rep,
        "celebdf": celeb_rep,
    }

    # Write CSV artifacts
    _write_csv(
        run_dir / "frame_predictions.csv",
        ["split", "source", "generator", "compression", "manipulation_method", "video_id", "source_video_id",
         "frame_index", "pair_id", "label", "p_fake_single", "p_fake_tta", "pred_0.50", "pred_calibrated", "image_path"],
        all_frame_rows,
    )
    _write_csv(
        run_dir / "video_predictions.csv",
        ["split", "compression", "manipulation_method", "video_id", "source_video_id", "label", "num_frames",
         "mean_prob_single", "mean_prob_tta", "pred_0.50", "pred_calibrated"],
        all_video_rows,
    )
    _write_csv(
        run_dir / "manipulation_metrics.csv",
        ["split", "method", "level", "scope", "threshold_mode", "threshold", "n", "real_count", "fake_count",
         "roc_auc", "pr_auc", "eer", "recall", "specificity", "balanced_accuracy", "f1", "fn", "fp"],
        all_manip_rows,
    )
    _write_csv(
        run_dir / "generator_metrics.csv",
        ["split", "generator", "threshold_mode", "threshold", "n", "tp", "fn", "recall", "fnr",
         "mean_prob", "median_prob", "q25_prob", "q75_prob"],
        all_gen_rows,
    )
    _write_csv(
        run_dir / "metrics_summary.csv",
        ["split", "mode", "level", "scope", "threshold_mode", "threshold", "n", "real_count", "fake_count",
         "roc_auc", "pr_auc", "eer", "accuracy", "balanced_accuracy", "precision", "recall", "specificity",
         "f1", "fpr", "fnr", "tp", "tn", "fp", "fn"],
        _flatten_metrics_rows(report),
    )

    # Plots (headless Agg)
    _plot_roc_curves(run_dir / "roc_curves.png", roc_curves)
    _plot_pr_curves(run_dir / "precision_recall_curves.png", pr_curves)
    _plot_confusion_matrices(run_dir / "confusion_matrices.png", cm_panels)
    if sweeps.get("single_pass_image") or not (run_dir / "threshold_calibration.png").exists():
        _plot_threshold_calibration(
            run_dir / "threshold_calibration.png",
            sweeps.get("single_pass_image", []),
            float(cal_artifact["single_pass"]["image"]["optimal_threshold"]),
            cal_artifact["single_pass"]["image"]["low_fpr_threshold"],
        )
    primary_sec = test_sec if test_sec.get("status") == "evaluated" else val_sec
    primary_label = "Test" if test_sec.get("status") == "evaluated" else "Validation"
    primary_comp = primary_sec["ffpp"]["flip_tta"] if (cal_artifact["deployment"]["tta_enabled"] and primary_sec["ffpp"].get("flip_tta")) else primary_sec["ffpp"]["single_pass"]
    _plot_manipulation_comparison(run_dir / "manipulation_comparison.png", primary_sec["manipulations"], primary_label)
    _plot_compression_comparison(run_dir / "compression_comparison.png", primary_comp, primary_label)
    if args.tta and primary_sec["ffpp"].get("flip_tta"):
        _plot_tta_comparison(run_dir / "tta_comparison.png", primary_sec["ffpp"]["single_pass"], primary_sec["ffpp"]["flip_tta"], primary_label)
    if jpeg_rep is not None:
        _plot_jpeg_degradation(run_dir / "jpeg_degradation_curve.png", jpeg_rep)
    if training_history:
        _plot_training_curves(run_dir / "training_curves.png", training_history)

    _write_json(run_dir / "phase7_report.json", report)
    _write_text(run_dir / "phase7_summary.md", _build_markdown_summary(report))

    LOG.info("Phase 7 evaluation complete -> %s", run_dir)
    return report


def _finalize_split_evaluation(
    split_name: str,
    records: list[EvalRecord],
    p_sp: list[float],
    p_tta: list[float] | None,
    timing: dict[str, Any],
    cal_artifact: dict[str, Any],
    all_frame_rows: list[list[Any]],
    all_video_rows: list[list[Any]],
    all_manip_rows: list[list[Any]],
    all_gen_rows: list[list[Any]],
    roc_curves: list[tuple[str, list[int], list[float]]],
    pr_curves: list[tuple[str, list[int], list[float]]],
    cm_panels: list[tuple[str, list[list[int]]]],
    *,
    ext_records: list[EvalRecord] | None = None,
    ext_sp: list[float] | None = None,
    ext_tta: list[float] | None = None,
) -> dict[str, Any]:
    sp_img_t = float(cal_artifact["single_pass"]["image"]["optimal_threshold"])
    sp_vid_t = float(cal_artifact["single_pass"]["video"]["optimal_threshold"])
    sp_img_low = cal_artifact["single_pass"]["image"]["low_fpr_threshold"]
    sp_vid_low = cal_artifact["single_pass"]["video"]["low_fpr_threshold"]

    ffpp_idx = [i for i, r in enumerate(records) if r.source == "ffpp"]
    ffpp_recs = [records[i] for i in ffpp_idx]
    ffpp_p_sp = [p_sp[i] for i in ffpp_idx]
    vids_sp = aggregate_ffpp_videos(ffpp_recs, ffpp_p_sp)
    comp_sp = _compression_summary(ffpp_recs, ffpp_p_sp, vids_sp, sp_img_t, sp_vid_t, sp_img_low, sp_vid_low)

    dep_tta = bool(cal_artifact["deployment"]["tta_enabled"] and p_tta is not None)
    if p_tta is not None and cal_artifact.get("flip_tta"):
        tta_img_t = float(cal_artifact["flip_tta"]["image"]["optimal_threshold"])
        tta_vid_t = float(cal_artifact["flip_tta"]["video"]["optimal_threshold"])
        tta_img_low = cal_artifact["flip_tta"]["image"]["low_fpr_threshold"]
        tta_vid_low = cal_artifact["flip_tta"]["video"]["low_fpr_threshold"]
        ffpp_p_tta = [p_tta[i] for i in ffpp_idx]
        vids_tta = aggregate_ffpp_videos(ffpp_recs, ffpp_p_tta)
        comp_tta = _compression_summary(ffpp_recs, ffpp_p_tta, vids_tta, tta_img_t, tta_vid_t, tta_img_low, tta_vid_low)
    else:
        tta_img_t, tta_vid_t, tta_img_low, tta_vid_low = sp_img_t, sp_vid_t, sp_img_low, sp_vid_low
        vids_tta, comp_tta, ffpp_p_tta = None, None, None

    active_p = ffpp_p_tta if (dep_tta and ffpp_p_tta is not None) else ffpp_p_sp
    active_vids = vids_tta if (dep_tta and vids_tta is not None) else vids_sp
    active_img_t = tta_img_t if dep_tta else sp_img_t
    active_vid_t = tta_vid_t if dep_tta else sp_vid_t
    active_img_low = tta_img_low if dep_tta else sp_img_low
    active_vid_low = tta_vid_low if dep_tta else sp_vid_low

    manip_rep = evaluate_manipulation_methods(
        ffpp_recs, active_p, active_vids, active_img_t, active_vid_t, active_img_low, active_vid_low
    )
    ai_idx = [i for i, r in enumerate(records) if r.source == "ai_generated"]
    ai_recs = [records[i] for i in ai_idx]
    ai_probs = [(p_tta[i] if (dep_tta and p_tta is not None) else p_sp[i]) for i in ai_idx]
    if ext_records and ext_sp is not None:
        ext_active = ext_tta if (dep_tta and ext_tta is not None) else ext_sp
        ai_recs = ai_recs + ext_records
        ai_probs = ai_probs + ext_active

    ai_rep = evaluate_ai_generators(
        ai_recs,
        ai_probs,
        active_img_t,
        active_img_low,
        ffpp_real_records=[r for r in ffpp_recs if r.label == 0] if split_name == "test" else None,
        ffpp_real_probs=[p for r, p in zip(ffpp_recs, active_p, strict=True) if r.label == 0] if split_name == "test" else None,
    )

    for i, rec in enumerate(records):
        all_frame_rows.append([
            rec.split,
            rec.source,
            rec.generator,
            rec.compression,
            rec.manipulation_method,
            rec.video_id,
            rec.source_video_id,
            rec.frame_index,
            rec.pair_id,
            rec.label,
            p_sp[i],
            p_tta[i] if p_tta is not None else "",
            int(p_sp[i] >= 0.5),
            int((p_tta[i] if (dep_tta and p_tta is not None) else p_sp[i]) >= active_img_t),
            rec.image_path,
        ])
    for j, rec in enumerate(ext_records or []):
        p_ext_s = (ext_sp or [])[j]
        p_ext_t = ext_tta[j] if ext_tta is not None else None
        all_frame_rows.append([
            "test_external_ai",
            rec.source,
            rec.generator,
            "",
            rec.manipulation_method,
            rec.video_id,
            rec.source_video_id,
            rec.frame_index,
            "",
            rec.label,
            p_ext_s,
            p_ext_t if p_ext_t is not None else "",
            int(p_ext_s >= 0.5),
            int((p_ext_t if (dep_tta and p_ext_t is not None) else p_ext_s) >= active_img_t),
            rec.image_path,
        ])

    tta_vid_lookup = (
        {(v["compression"], v["manipulation_method"], v["video_id"]): v["mean_prob"] for v in vids_tta}
        if vids_tta is not None
        else {}
    )
    for v in vids_sp:
        vp_tta = tta_vid_lookup.get((v["compression"], v["manipulation_method"], v["video_id"]))
        vp_active = vp_tta if (dep_tta and vp_tta is not None) else v["mean_prob"]
        all_video_rows.append([
            v["split"],
            v["compression"],
            v["manipulation_method"],
            v["video_id"],
            v["source_video_id"],
            v["label"],
            v["num_frames"],
            v["mean_prob"],
            vp_tta if vp_tta is not None else "",
            int(v["mean_prob"] >= 0.5),
            int(vp_active >= active_vid_t),
        ])

    for method, mdata in manip_rep.items():
        for lvl in ("image", "video"):
            for scope, sdata in mdata[lvl].items():
                for tname in ("default_0.50", "calibrated_optimal"):
                    m = sdata[tname]
                    all_manip_rows.append([
                        split_name,
                        method,
                        lvl,
                        scope,
                        tname,
                        m["threshold"],
                        m["n"],
                        m["real_count"],
                        m["fake_count"],
                        m["roc_auc"],
                        m["pr_auc"],
                        m["eer"],
                        m["recall"],
                        m["specificity"],
                        m["balanced_accuracy"],
                        m["f1"],
                        m["fn"],
                        m["fp"],
                    ])

    for gen, gdata in ai_rep.items():
        ps = gdata["metrics"]["prob_stats"]
        for tname in ("default_0.50", "calibrated_optimal"):
            m = gdata["metrics"][tname]
            all_gen_rows.append([
                split_name,
                gen,
                tname,
                m["threshold"],
                gdata["n"],
                m["tp"],
                m["fn"],
                m["recall"],
                m["fnr"],
                ps.get("mean_prob"),
                ps.get("median_prob"),
                ps.get("q25_prob"),
                ps.get("q75_prob"),
            ])

    active_comp = comp_tta if (dep_tta and comp_tta is not None) else comp_sp
    roc_curves.append((f"{split_name} FF++ Image", [r.label for r in ffpp_recs], active_p))
    roc_curves.append((f"{split_name} FF++ c23", [r.label for r in ffpp_recs if r.compression == "c23"], [p for r, p in zip(ffpp_recs, active_p) if r.compression == "c23"]))
    roc_curves.append((f"{split_name} FF++ c40", [r.label for r in ffpp_recs if r.compression == "c40"], [p for r, p in zip(ffpp_recs, active_p) if r.compression == "c40"]))
    pr_curves.append((f"{split_name} FF++ Image", [r.label for r in ffpp_recs], active_p))
    cm_panels.append((f"{split_name} Default (0.50)", active_comp["image"]["overall"]["default_0.50"]["confusion_matrix"]))
    cm_panels.append((f"{split_name} Calibrated ({active_img_t:.2f})", active_comp["image"]["overall"]["calibrated_optimal"]["confusion_matrix"]))

    return {
        "status": "evaluated",
        "timing": timing,
        "ffpp": {"single_pass": comp_sp, "flip_tta": comp_tta},
        "manipulations": manip_rep,
        "ai_generators": ai_rep,
    }


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    run_evaluation(args)


if __name__ == "__main__":
    main()
