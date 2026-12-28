"""Offline-testable paired training entry point."""
import argparse
import json
import logging
import math
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory, NamedTemporaryFile
import time

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

from src.data.augmentations import get_val_transforms, training_views
from src.data.datasets import (seed_everything, seed_worker, HFDeepfakeDataset,
                               FFPPFrameDataset, PairedFaceDataset)
from src.data.labels import HF_STARTER
from src.models.compact_mevit import CompactMEViT, count_parameters
from src.training.losses import CompositeMEViTLoss

LOG = logging.getLogger(__name__)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--mode", required=True, choices=["smoke", "ffpp"])
    p.add_argument("--backbone", choices=["efficientnet_b4", "efficientnet_b2"], default="efficientnet_b4")
    for name, default in (("use_srm", True), ("pretrained", None), ("amp", True)):
        group = p.add_mutually_exclusive_group()
        group.add_argument("--" + name, action="store_true", dest=name)
        group.add_argument("--no_" + name.removeprefix("use_"), action="store_false", dest=name)
        p.set_defaults(**{name: default})
    for name, default in dict(epochs=None, batch_size=32, accum_steps=2, warmup_epochs=None,
                              patience=None, seed=42, max_samples=0, num_workers=2,
                              image_size=224, save_every=1).items():
        p.add_argument("--" + name, type=int, default=default)
    for name, default in dict(lr_backbone=3e-5, lr_head=1e-4, weight_decay=1e-4,
                              lambda_pdl=0.5, lambda_dal=0.5, min_lr=1e-6,
                              max_grad_norm=1., threshold=0.5).items():
        p.add_argument("--" + name, type=float, default=default)
    p.add_argument("--csv_path", type=Path)
    p.add_argument("--hf_dataset", default=HF_STARTER)
    p.add_argument("--hf_cache_dir", type=Path)
    p.add_argument("--output_dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    for flag in ("dry_run", "deterministic", "drop_last", "hf_crops"):
        p.add_argument("--" + flag, action="store_true")
    a = p.parse_args(argv)
    smoke = a.mode == "smoke"
    if a.epochs is None:
        a.epochs = 5 if smoke else 15
    if a.warmup_epochs is None:
        a.warmup_epochs = min(1 if smoke else 2, a.epochs - 1)
    if a.patience is None:
        a.patience = 0 if smoke else 4
    if a.dry_run and a.resume:
        p.error("Dry runs use temporary checkpoints")
    if a.dry_run:
        a.pretrained = False
    elif a.pretrained is None:
        a.pretrained = not a.resume
    if a.dry_run and a.device == "auto":
        a.device = "cpu"
    if not smoke and not a.dry_run and not (a.csv_path and a.csv_path.is_file()):
        p.error("ffpp requires an existing --csv_path manifest")
    if a.resume and not a.resume.is_file():
        p.error("--resume must point to a trusted local checkpoint")
    if smoke and a.hf_dataset != HF_STARTER:
        p.error("Unregistered HF dataset mapping")
    for name in ("epochs", "accum_steps", "save_every"):
        if getattr(a, name) <= 0:
            p.error(f"--{name} must be positive")
    for name in ("patience", "num_workers", "max_samples", "weight_decay", "lambda_pdl", "lambda_dal"):
        value = getattr(a, name)
        if not math.isfinite(value) or value < 0:
            p.error(f"--{name} must be finite and nonnegative")
    if a.batch_size < 2 or a.image_size != 224 or not 0 <= a.seed < 2**32:
        p.error("Need batch_size >= 2, image_size 224 and a uint32 seed")
    if not 0 <= a.warmup_epochs < a.epochs or not 0 <= a.threshold <= 1:
        p.error("Require 0 <= warmup_epochs < epochs and threshold in [0,1]")
    if not all(math.isfinite(v) and v > 0 for v in (a.lr_backbone, a.lr_head, a.min_lr, a.max_grad_norm)):
        p.error("Learning rates and gradient limit must be positive and finite")
    if a.min_lr > min(a.lr_head, a.lr_backbone):
        p.error("min_lr exceeds initial learning rate")
    return a


def set_seed(seed: int):
    generator = seed_everything(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return generator


def setup_device(args):
    cuda = args.device != "cpu" and torch.cuda.is_available()
    if args.device == "cuda" and not cuda:
        raise RuntimeError("CUDA requested but unavailable. Check the accelerator and CUDA PyTorch build.")
    device = torch.device("cuda" if cuda else "cpu")
    LOG.info("Device %s", device)
    if cuda:
        for i in range(torch.cuda.device_count()):
            LOG.info("GPU %d %s free/total MiB %s", i, torch.cuda.get_device_name(i),
                     [v // 2**20 for v in torch.cuda.mem_get_info(i)])
    return device


class BalancedBatchSampler(Sampler):
    """Shuffle per epoch. Cycle minority indices to cover the majority."""
    def __init__(self, labels, batch_size, seed=42, drop_last=False):
        self.groups = [[], []]
        for i, y in enumerate(labels):
            if y not in (0, 1):
                raise ValueError("Expected standardized binary labels")
            self.groups[int(y)].append(i)
        if not all(self.groups) or batch_size < 2:
            raise ValueError("Every batch needs REAL and FAKE and batch_size >= 2")
        self.size, self.seed, self.epoch = batch_size, seed, 0
        self.count = max(map(len, self.groups)) * 2
        if drop_last:
            self.count -= self.count % batch_size
        if not self.count:
            raise ValueError("drop_last would remove all training batches")

    def __len__(self):
        return math.ceil(self.count / self.size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        groups = [rng.sample(g, len(g)) for g in self.groups]
        for start in range(0, self.count, self.size):
            stop = min(start + self.size, self.count)
            if stop - start == 1:
                start -= 1
            batch = []
            for i in range(start, stop):
                group = groups[i % 2]
                batch.append(group[(i // 2) % len(group)])
            rng.shuffle(batch)
            yield batch


def _seed_loader_worker(worker_id):
    """Top-level Windows-spawn worker initializer, including ConcatDataset children."""
    seed_worker(worker_id)
    info = torch.utils.data.get_worker_info()
    if info is not None:
        seed = torch.initial_seed() % 2**32
        for idx, child in enumerate(getattr(info.dataset, "datasets", ()) or ()):
            transform = getattr(child, "transform", None)
            if hasattr(transform, "set_random_seed"):
                transform.set_random_seed((seed + idx) % 2**32)


def loaders(train, labels, val, a, device, generator):
    common = dict(num_workers=a.num_workers, worker_init_fn=_seed_loader_worker,
                  pin_memory=device.type == "cuda", generator=generator,
                  persistent_workers=a.num_workers > 0 and not a.deterministic)
    sampler = BalancedBatchSampler(labels, a.batch_size, a.seed, a.drop_last)
    return (DataLoader(train, batch_sampler=sampler, **common),
            DataLoader(val, batch_size=a.batch_size, shuffle=False, **common))


def unwrap(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def build_model(args, device):
    model = CompactMEViT(args.backbone, pretrained=args.pretrained, use_srm=args.use_srm)
    assert model.backbone_name == args.backbone and len(model.tail.encoder) == 7
    assert all(block.num_heads == 8 for block in model.tail.encoder[:-1])
    assert model.tail.cls_token.shape == (1, 1, 512) and model.tail.pos.shape == (1, 50, 512)
    assert model.rgb.blocks[-1] is not None and model.tail.head.out_features == 1
    if args.use_srm:
        assert model.tail.noise is not None
        filters = model.tail.noise[0].filters
        assert not filters.requires_grad and "tail.noise.0.filters" in dict(model.named_buffers())
    else:
        assert model.tail.noise is None
    LOG.info("Model %s SRM=%s %s", args.backbone, args.use_srm, count_parameters(model))
    model.to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    return model


def build_optimizer(model, args):
    base = unwrap(model)
    rgb = {id(p) for part in (base.rgb, base.tail.rgb_head) for p in part.parameters()}
    groups = [[], []]
    for p in base.parameters():
        if p.requires_grad:
            groups[int(id(p) not in rgb)].append(p)
    ids = [id(p) for group in groups for p in group]
    if not all(groups) or len(ids) != len(set(ids)) or set(ids) != {id(p) for p in base.parameters() if p.requires_grad}:
        raise ValueError("Invalid optimizer group coverage")
    return optim.AdamW([dict(params=groups[0], lr=args.lr_backbone),
                        dict(params=groups[1], lr=args.lr_head)], weight_decay=args.weight_decay)


def build_scheduler(optimizer, args):
    """Set both learning rates once per epoch, reaching the floor at the final epoch."""
    warm = args.warmup_epochs
    def factor(base):
        def schedule(i):
            if i < warm:
                return 0.1 + 0.9 * i / warm
            duration = args.epochs - warm - 1
            if duration <= 0:
                return 1.
            phase = min(1., (i - warm) / duration)
            floor = args.min_lr / base
            return floor + (1 - floor) * (1 + math.cos(math.pi * phase)) / 2
        return schedule
    return optim.lr_scheduler.LambdaLR(optimizer, [factor(g["lr"]) for g in optimizer.param_groups])


class CroppedHF(HFDeepfakeDataset):
    def _sample(self, index):
        image, label, domain = super()._sample(index)
        if hasattr(self, "boxes"):
            left, top, right, bottom = self.boxes[index]
            image = image[top:bottom, left:right]
        return image, label, domain


def _limit(ids, labels, n, seed):
    if not n or n >= len(ids):
        return list(ids)
    rng = random.Random(seed)
    pools = [[i for i in ids if labels[i] == y] for y in (0, 1)]
    for pool in pools:
        rng.shuffle(pool)
    half = min(n // 2, *map(len, pools))
    chosen = pools[0][:half] + pools[1][:half]
    extra = pools[0][half:] + pools[1][half:]
    rng.shuffle(extra)
    return chosen + extra[:n-len(chosen)]


def load_hf(a):
    if a.hf_dataset != HF_STARTER:
        raise ValueError("Unregistered HF dataset")
    try:
        from datasets import load_dataset, DownloadConfig
    except ImportError:
        raise RuntimeError("Smoke mode needs Hugging Face datasets from requirements_train.txt") from None
    cache_dir = str(a.hf_cache_dir) if a.hf_cache_dir is not None else None
    try:
        return load_dataset(HF_STARTER, cache_dir=cache_dir,
                            download_config=DownloadConfig(local_files_only=True), token=False)
    except Exception:
        pass
    token = (os.environ.get("HF_TOKEN") or "").strip()
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            secret = UserSecretsClient().get_secret("HF_TOKEN")
            token = secret.strip() if isinstance(secret, str) else ""
        except Exception:
            token = ""
    try:
        return load_dataset(HF_STARTER, cache_dir=cache_dir, token=token or False)
    except Exception:
        raise RuntimeError("HF load failed. Check access, cache and HF_TOKEN.") from None


def _hf_labels(split):
    names = getattr(split.features.get("label"), "names", None)
    if "image" not in split.features or not names or [s.lower().strip() for s in names] != ["fake", "real"]:
        raise ValueError("Expected HF image column and ClassLabel 0=Fake, 1=Real")
    LOG.info("HF columns %s label names Fake, Real, length %d", list(split.features), len(split))
    return list(split["label"])


def smoke_datasets(a, splits):
    from sklearn.model_selection import train_test_split
    from src.data.datasets import remap_hf_deepfake_label
    from src.data.face_crop import FaceCropper

    if a.hf_dataset != HF_STARTER:
        raise ValueError("Unregistered HF label convention")
    if "train" not in splits:
        raise ValueError("HF dataset must include a train split")
    LOG.info("Available splits %s", {k: len(v) for k, v in splits.items()})
    primary = splits["train"]
    raw = _hf_labels(primary)
    held = next((k for k in ("validation", "val", "test") if k in splits), None)
    if a.max_samples and a.max_samples < 4:
        raise ValueError("Need at least four sources for two stratified splits")
    if held:
        validation = splits[held]
        other = _hf_labels(validation)
        n = max(2, a.max_samples // 5) if a.max_samples else 0
        tr = _limit(range(len(raw)), raw, a.max_samples - n, a.seed)
        va = _limit(range(len(other)), other, n, a.seed)
    else:
        if set(splits) != {"train"}:
            raise ValueError("Unrecognized held-out split")
        validation = primary
        ids = _limit(range(len(raw)), raw, a.max_samples, a.seed)
        if len(ids) < 4:
            raise ValueError("Too few HF samples")
        tr, va = train_test_split(ids, test_size=max(2, math.ceil(len(ids)*0.2)),
                                  stratify=[raw[i] for i in ids], random_state=a.seed)
    val_tf = get_val_transforms(a.image_size)
    train, val = CroppedHF(primary.select(tr), transform=val_tf), CroppedHF(validation.select(va), transform=val_tf)
    labels = [remap_hf_deepfake_label(raw[i]) for i in tr]
    if not a.hf_crops:
        with FaceCropper() as cropper:
            for dataset in (train, val):
                keep, boxes = [], []
                for i in tqdm(range(len(dataset)), desc="Checking faces"):
                    image, _, _ = dataset._sample(i)
                    result = cropper.crop_face(image)
                    if result["face_detected"]:
                        keep.append(i)
                        boxes.append(result["bbox"])
                LOG.info("%s valid=%d rejected=%d", cropper.backend, len(keep), len(dataset)-len(keep))
                if not keep:
                    raise ValueError("No valid face crops in split")
                if dataset is train:
                    labels = [labels[i] for i in keep]
                dataset.split = dataset.split.select(keep)
                dataset.boxes = boxes
    return PairedFaceDataset(train, transform=training_views(a.seed)), labels, val


def read_manifest(path):
    """Validate all split identities before filtering, limiting or accessing pixels."""
    import csv
    from src.data.datasets import validate_source_disjoint_splits
    from src.data.labels import FFPP, binary_label

    path = Path(path)
    owners = {key: set() for key in ("train", "val", "test")}
    ident_splits, seen_files, pairs, generated = {}, set(), {}, []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"image_path", "label", "domain_id", "split", "video_id", "frame_index"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Require image_path,label,domain_id,split plus video_id and frame_index for safe pairing")
        for line, row in enumerate(reader, 2):
            row = {k: (v or "").strip() for k, v in row.items() if k}
            split = row["split"].lower()
            if split == "validation":
                split = "val"
            source = row.get("source", "").lower() or "ffpp"
            ai = source in {"ai_generated", "ai-generated"}
            if source not in {"ffpp", "faceforensics++", "ai_generated", "ai-generated"}:
                raise ValueError(f"Unsupported source on line {line}. Celeb-DF is reserved.")
            if split not in owners or row["domain_id"] not in ("0", "1"):
                raise ValueError(f"Invalid split or domain on line {line}")
            domain = int(row["domain_id"])
            if row.get("compression") and row["compression"].lower() != ("c23", "c40")[domain]:
                raise ValueError(f"Compression/domain mismatch on line {line}")
            value = row["label"]
            label = binary_label(FFPP, int(value) if value in ("0", "1") else value)
            video = row["video_id"]
            origin = row.get("source_video_id") or video
            frame = int(row["frame_index"])
            method = row.get("manipulation_method", "").lower()
            if not video or frame < 0 or (ai and (label != 1 or (split == "train" and domain != 0))):
                raise ValueError(f"Invalid video, AI label/domain or frame on line {line}")
            if not ai:
                owners[split].update((video, origin))
            for ident in (video, origin):
                if ident_splits.setdefault((ai, ident), split) != split:
                    raise ValueError("Source video crosses split boundaries")
            if not row["image_path"]:
                raise FileNotFoundError(f"Empty image_path on line {line}")
            file = (path.parent / row["image_path"]).resolve()
            if not file.is_file():
                raise FileNotFoundError(f"Missing frame on line {line}")
            if file in seen_files:
                raise ValueError("Duplicate frame path or split leakage")
            seen_files.add(file)
            record = (file, label, domain)
            key = (split, video, origin, method, frame, row.get("pair_id", ""))
            if ai:
                generated.append((key, record))
            else:
                pair = pairs.setdefault(key, {})
                if domain in pair:
                    raise ValueError("Duplicate compression domain for a video/frame key")
                pair[domain] = record
    validate_source_disjoint_splits(owners)
    return pairs, generated


class FrameValidation(Dataset):
    def __init__(self, records, transform=None):
        self.frames = FFPPFrameDataset([record for record, _ in records], transform=transform)
        self.videos = [video for _, video in records]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        return (*self.frames[index], self.videos[index])


def ffpp_datasets(a):
    pairs, generated = read_manifest(a.csv_path)
    train, val = [], []
    for key, pair in pairs.items():
        split, video, origin, method, frame, pid = key
        if split == "test":
            continue
        if set(pair) != {0, 1} or pair[0][1] != pair[1][1]:
            raise ValueError("Need matched c23/c40 frames with identical labels")
        if split == "train":
            train.append((pair[0], pair[1], (video, frame)))
        else:
            val.append((pair, (method or "default") + "/" + video))
    for key, record in generated:
        if key[0] == "train":
            train.append((record, None, (key[1], key[4])))
        elif key[0] == "val":
            val.append(({record[2]: record}, "ai_generated"))
    ids = _limit(range(len(train)), [r[0][1] for r in train], a.max_samples, a.seed)
    datasets, labels = [], []
    for synthetic in (False, True):
        subset = [train[i] for i in ids if (train[i][1] is None) == synthetic]
        if not subset:
            continue
        clean, compressed, keys = zip(*subset)
        views = training_views(a.seed)
        if synthetic:
            base = FFPPFrameDataset(clean, source="ai_generated")
            datasets.append(PairedFaceDataset(base, transform=views))
        else:
            datasets.append(PairedFaceDataset(FFPPFrameDataset(clean), FFPPFrameDataset(compressed),
                                              keys, keys, transform=views))
        labels.extend(r[1] for r in clean)
    if not datasets or not val:
        raise ValueError("Need nonempty train and validation records")
    ids = _limit(range(len(val)), [next(iter(r[0].values()))[1] for r in val], a.max_samples, a.seed)
    frames = [(frame, val[i][1]) for i in ids for frame in val[i][0].values()]
    train_dataset = datasets[0] if len(datasets) == 1 else torch.utils.data.ConcatDataset(datasets)
    return train_dataset, labels, FrameValidation(frames, transform=get_val_transforms(a.image_size))


def prepare_batch(batch, device):
    clean, compressed, labels = batch
    if clean.shape != compressed.shape or clean.shape != (len(labels), 3, 224, 224):
        raise ValueError("Need corresponding [N,3,224,224] paired views")
    images = torch.cat((clean, compressed))
    labels = labels.reshape(-1)
    if images.dtype != torch.float32 or not torch.isfinite(images).all() or not (0 <= images.min() <= images.max() <= 1):
        raise ValueError("Expected finite float32 RGB in [0,1]")
    if set(labels.tolist()) != {0, 1} or len(labels) * 2 != len(images):
        raise ValueError("Every source batch needs both binary classes")
    domains = torch.cat((torch.zeros_like(labels), torch.ones_like(labels))).long()
    return tuple(t.to(device, non_blocking=True) for t in (images, labels.repeat(2), domains))


def _memory(device):
    if device.type == "cuda":
        return max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 2**20
    return None


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, args, epoch):
    model.train()
    started = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    sums = dict(total=0., bce=0., pdl=0., dal=0.)
    seen = correct = steps = 0
    norms = []
    if not len(loader):
        raise ValueError("Empty training loader")
    for i, batch in enumerate(tqdm(loader, desc=f"Epoch {epoch}", leave=False)):
        x = y = d = logits = None
        try:
            x, y, d = prepare_batch(batch, device)
            if i == 0:
                LOG.info("Input %s %s [%.4g,%.4g], REAL/FAKE %d/%d, clean/compressed %d/%d",
                         tuple(x.shape), x.dtype, x.min(), x.max(), (y == 0).sum(), y.sum(), len(y)//2, len(y)//2)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                out = model(x, return_all=True)
            logits = out["logit"]
            total, metrics = criterion(logits, out["patch_tokens"], out["cls_token"], y, d)
            if not torch.isfinite(total):
                raise FloatingPointError("Nonfinite loss")
            window_start = i - i % args.accum_steps
            divisor = min(args.accum_steps, len(loader) - window_start)
            scaler.scale(total / divisor).backward()
            if i + 1 == window_start + divisor:
                scaler.unscale_(optimizer)
                params = [p for group in optimizer.param_groups for p in group["params"]]
                norm = nn.utils.clip_grad_norm_(
                    params, args.max_grad_norm, error_if_nonfinite=not scaler.is_enabled()
                )
                if math.isfinite(float(norm)):
                    norms.append(float(norm))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
            seen += len(y)
            correct += int(((logits.detach().float().flatten().sigmoid() >= args.threshold) == y).sum())
            for key in sums:
                sums[key] += metrics[key] * len(y)
        except (ValueError, FloatingPointError, RuntimeError) as error:
            optimizer.zero_grad(set_to_none=True)
            logit_diag = (
                f"logits finite={bool(torch.isfinite(logits).all())}"
                if isinstance(logits, torch.Tensor)
                else "logits=unavailable"
            )
            LOG.error(
                "Training step error at epoch=%d batch=%d (%s, amp=%s): %s",
                epoch, i + 1, logit_diag, scaler.is_enabled(), error,
            )
            raise RuntimeError(f"Epoch {epoch}, batch {i+1}: {error}") from error
    elapsed = time.monotonic() - started
    return dict(train_loss=sums["total"]/seen, train_bce=sums["bce"]/seen,
                train_pdl=sums["pdl"]/seen, train_dal=sums["dal"]/seen,
                train_accuracy=correct/seen,
                grad_norm=(sum(norms)/len(norms) if norms else 0.0),
                optimizer_steps=steps,
                train_duration_seconds=elapsed, views_per_second=seen/max(elapsed, 1e-9))


def compute_metrics(labels, probabilities, threshold=0.5):
    from sklearn.metrics import (roc_auc_score, confusion_matrix, accuracy_score,
                                 precision_recall_fscore_support)
    y, p = np.asarray(labels), np.asarray(probabilities)
    if y.ndim != 1 or p.shape != y.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Need aligned binary targets and probabilities")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not 0 <= threshold <= 1:
        raise ValueError("Threshold and probabilities must be finite and in [0,1]")
    pred = (p >= threshold).astype(int)
    matrix = confusion_matrix(y, pred, labels=[0, 1]) if len(y) else np.zeros((2, 2), int)
    tn, fp, fn, tp = map(int, matrix.ravel())
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return dict(n=len(y), roc_auc=float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
                accuracy=float(accuracy_score(y, pred)) if len(y) else None,
                precision=float(precision), recall=float(recall), f1=float(f1),
                confusion_matrix=matrix.tolist(), tp=tp, tn=tn, fp=fp, fn=fn)


def validation_metrics(labels, probabilities, domains, videos, threshold):
    from collections import defaultdict

    def subset(rows):
        return compute_metrics([r[0] for r in rows], [r[1] for r in rows], threshold)

    has_videos = bool(videos)
    video_ids = videos if has_videos else [None] * len(labels)
    rows = list(zip(labels, probabilities, domains, video_ids, strict=True))
    report = {}
    for level, domain in (("c23", 0), ("c40", 1)):
        selected = [r for r in rows if r[2] == domain and r[3] != "ai_generated"]
        frame = subset(selected)
        report[level] = frame
        report[level + "_auc"] = frame["roc_auc"]
        if has_videos:
            by_video = defaultdict(list)
            for y, prob, _, video in selected:
                by_video[video].append((y, prob))
            means = []
            for values in by_video.values():
                if len({y for y, _ in values}) != 1:
                    raise ValueError("Inconsistent video labels")
                means.append((values[0][0], float(np.mean([p for _, p in values]))))
            report[level + "_video"] = subset(means)
    ai = [r for r in rows if r[3] == "ai_generated"]
    if ai:
        report["ai_generated"] = subset(ai)
    scores = [report["c23_auc"], report["c40_auc"]]
    report["mean_val_auc"] = None if None in scores else sum(scores) / 2
    return report


@torch.inference_mode()
def validate_one_epoch(model, loader, device, args):
    model.eval()
    labels, scores, domains, videos = [], [], [], []
    loss = 0.
    for batch in tqdm(loader, desc="Validation", leave=False):
        images, y, d, *ids = batch
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=args.amp and device.type == "cuda"):
            logits, _ = model(images.to(device, non_blocking=True))
        logits = logits.float().flatten().cpu()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite validation logits")
        loss += nn.functional.binary_cross_entropy_with_logits(logits, y.float(), reduction="sum").item()
        labels.extend(y.tolist())
        scores.extend(logits.sigmoid().tolist())
        domains.extend(d.tolist())
        if ids:
            videos.extend(ids[0])
    if not labels:
        raise ValueError("Empty validation loader")
    keep = [i for i in range(len(labels)) if not videos or videos[i] != "ai_generated"]
    metrics = compute_metrics([labels[i] for i in keep], [scores[i] for i in keep], args.threshold)
    result = {"val_" + k: v for k, v in metrics.items()}
    result["confusion_matrix"] = metrics["confusion_matrix"]
    result["val_loss"] = loss / len(labels)
    if args.mode == "ffpp":
        result.update(validation_metrics(labels, scores, domains, videos, args.threshold))
    return result


def atomic_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as stream:
        tmp = Path(stream.name)
    try:
        if path.suffix == ".json":
            tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        else:
            torch.save(value, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def run_config(a):
    # Allow only numeric settings, flags and enumerated choices. Exclude paths and credentials.
    return {k: v for k, v in vars(a).items() if isinstance(v, (int, float, bool)) or
            k in ("mode", "backbone", "device")}


def architecture(a):
    return dict(backbone=a.backbone, use_srm=a.use_srm, image_size=a.image_size)


def early_stop(score, state, epoch, patience):
    improved = score is not None and math.isfinite(score) and (state["best_auc"] is None or score > state["best_auc"])
    if improved:
        state.update(best_auc=score, best_epoch=epoch, patience_counter=0)
    else:
        state["patience_counter"] += 1
    return improved, bool(patience and state["patience_counter"] >= patience)


def save_checkpoint(folder, model, optimizer, scheduler, scaler, epoch, state, a,
                    validation, history, generator, improved=False):
    weights = {k: v.detach().cpu() for k, v in unwrap(model).state_dict().items()}
    checkpoint = dict(model_state_dict=weights, optimizer_state_dict=optimizer.state_dict(),
                      scheduler_state_dict=scheduler.state_dict(), scaler_state_dict=scaler.state_dict(),
                      epoch=epoch, model_config=architecture(a), training_config=run_config(a),
                      validation_metrics=validation, history=history, **state,
                      rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                               torch=torch.get_rng_state(), loader=generator.get_state(),
                               cuda=torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else []))
    if improved:
        atomic_save(folder / "best_auc.pt", weights)
        atomic_save(folder / "best_auc_metadata.json", dict(model_config=architecture(a),
                    validation_metrics=validation, best_epoch=epoch, best_auc=state["best_auc"]))
    atomic_save(folder / "last_epoch.pt", checkpoint)
    atomic_save(folder / "training_history.json", history)
    if epoch % a.save_every == 0 and a.save_every > 1:
        atomic_save(folder / f"epoch_{epoch:03d}.pt", checkpoint)


def load_checkpoint(path, model, optimizer, scheduler, scaler, a, generator):
    # Full optimizer/RNG payloads are accepted only from trusted, local run files.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("model_config") != architecture(a):
        raise ValueError("Resume architecture mismatch (backbone, SRM or resolution)")
    previous = checkpoint["training_config"]
    if any(previous[k] != getattr(a, k) for k in ("mode", "lr_backbone", "lr_head", "warmup_epochs", "min_lr", "epochs")):
        raise ValueError("Resume requires the same mode and LR schedule")
    unwrap(model).load_state_dict(checkpoint["model_state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler.is_enabled() and checkpoint["scaler_state_dict"]:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    rng = checkpoint["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    generator.set_state(rng["loader"])
    if rng.get("cuda") and next(model.parameters()).is_cuda and len(rng["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(rng["cuda"])
    return checkpoint


def _components(model, args, device):
    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.amp)
    criterion = CompositeMEViTLoss(args.lambda_pdl, args.lambda_dal, chunk_size=256).to(device)
    return optimizer, scheduler, scaler, criterion


def initial_state():
    return dict(best_auc=None, best_epoch=None, patience_counter=0)


def dry_run(args, device, generator):
    from torch.utils.data import default_collate
    args.pretrained = False
    model = build_model(args, device)
    optimizer, scheduler, scaler, criterion = _components(model, args, device)
    views = training_views(args.seed)
    rng = np.random.default_rng(args.seed)
    n_sources = min(max(2, args.batch_size), 4)
    batch = default_collate([(*views(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)), float(i % 2))
                             for i in range(n_sources)])
    sample = unwrap(model).tail.head.weight
    initial = sample.detach().clone()
    stats = train_one_epoch(model, [batch], criterion, optimizer, scaler, device, args, 1)
    if torch.equal(initial, sample) or not all(math.isfinite(v) for v in stats.values()):
        raise RuntimeError("Synthetic step failed to update classifier or produced invalid metrics")
    scheduler.step()
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        state = dict(best_auc=0.75, best_epoch=1, patience_counter=0)
        save_checkpoint(folder, model, optimizer, scheduler, scaler, 1, state,
                        args, {"val_roc_auc": 0.75}, [dict(epoch=1, **stats)], generator, improved=True)
        if not (folder / "best_auc.pt").is_file() or not (folder / "best_auc_metadata.json").is_file():
            raise RuntimeError("Dry run did not save best_auc artifacts")
        expected = sample.detach().clone()
        with torch.no_grad():
            sample.zero_()
        optimizer.state.clear()
        restored = load_checkpoint(folder / "last_epoch.pt", model, optimizer, scheduler, scaler, args, generator)
        if not torch.equal(sample, expected) or restored["epoch"] != 1 or not optimizer.state:
            raise RuntimeError("Temporary checkpoint failed to restore")
    summary = (
        f"Dry-run PASS | backbone={args.backbone} use_srm={args.use_srm} device={device.type} "
        f"loss={stats['train_loss']:.4f} bce={stats['train_bce']:.4f} "
        f"pdl={stats['train_pdl']:.4f} dal={stats['train_dal']:.4f}"
    )
    LOG.info(summary)
    print(summary)
    return stats


def fit(args, model, train, val, device, generator, folder):
    optimizer, scheduler, scaler, criterion = _components(model, args, device)
    state, history, start = initial_state(), [], 1
    if args.resume:
        restored = load_checkpoint(args.resume, model, optimizer, scheduler, scaler, args, generator)
        state = {k: restored[k] for k in state}
        history = restored["history"]
        start = restored["epoch"] + 1
        if [h["epoch"] for h in history] != list(range(1, start)):
            raise ValueError("Resume history has duplicate or missing epochs")
        if not (folder / "run_config.json").is_file():
            atomic_save(folder / "run_config.json", run_config(args))
        atomic_save(folder / "training_history.json", history)
        del restored
    else:
        atomic_save(folder / "run_config.json", run_config(args))
    for epoch in range(start, args.epochs + 1):
        begin = time.monotonic()
        if device.type == "cuda":
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
        train.batch_sampler.epoch = epoch - 1
        if args.num_workers == 0:
            # Reproducible per-epoch workerless streams also survive interruption.
            children = getattr(train.dataset, "datasets", [train.dataset])
            for i, dataset in enumerate(children):
                dataset.transform.set_random_seed((args.seed + epoch + i) % 2**32)
        backbone_lr, head_lr = [group["lr"] for group in optimizer.param_groups]
        stats = train_one_epoch(model, train, criterion, optimizer, scaler, device, args, epoch)
        metrics = validate_one_epoch(model, val, device, args)
        score = metrics["mean_val_auc" if args.mode == "ffpp" else "val_roc_auc"]
        improved, stop = early_stop(score, state, epoch, args.patience)
        scheduler.step()
        elapsed = time.monotonic() - begin
        record = dict(epoch=epoch, backbone=args.backbone, use_srm=args.use_srm,
                      **stats, **metrics, backbone_lr=backbone_lr, head_lr=head_lr,
                      epoch_duration_seconds=elapsed, peak_gpu_memory_mb=_memory(device),
                      threshold=args.threshold, **state)
        history.append(record)
        save_checkpoint(folder, model, optimizer, scheduler, scaler, epoch, state,
                        args, metrics, history, generator, improved)
        LOG.info("Epoch %d/%d loss %.5f validation BCE %.5f AUC %s best %s LR %g/%g %.1fs ETA %.1f min",
                 epoch, args.epochs, stats["train_loss"], metrics["val_loss"], score,
                 state["best_auc"], backbone_lr, head_lr, elapsed, elapsed*(args.epochs-epoch)/60)
        if score is None:
            LOG.warning("Undefined selection AUC. Check validation classes for each required compression.")
        if elapsed > 35*60 and args.backbone == "efficientnet_b4":
            LOG.warning("B4 epoch exceeded 35 minutes. Consider a separate efficientnet_b2 run.")
        if stop:
            LOG.info("Patience exhausted after %d epochs without improvement", args.patience)
            break
    return history


def resolve_output_dir(args):
    run_name = f"{args.mode}_{args.backbone.split('_')[-1]}{'_rgb' if not args.use_srm else ''}"
    if args.output_dir == Path("checkpoints"):
        if args.resume and args.resume.resolve().parent.parent == Path("checkpoints").resolve():
            return args.resume.parent
        return args.output_dir / run_name
    return args.output_dir


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    device = setup_device(args)
    generator = set_seed(args.seed)
    if args.dry_run:
        try:
            torch.set_num_threads(min(4, torch.get_num_threads()))
            dry_run(args, device, generator)
        except Exception:
            LOG.error("Dry-run FAIL")
            print("Dry-run FAIL")
            raise
        return
    folder = resolve_output_dir(args)
    if not args.resume and folder.exists() and any(p.name != ".gitkeep" for p in folder.iterdir()):
        raise FileExistsError("Run directory already populated. Choose a fresh --output_dir or --resume.")
    LOG.info("Source batch %d, views %d, effective sources %d, effective views %d. CORAL uses %d per domain",
             args.batch_size, 2*args.batch_size, args.batch_size*args.accum_steps,
             2*args.batch_size*args.accum_steps, args.batch_size)
    data = smoke_datasets(args, load_hf(args)) if args.mode == "smoke" else ffpp_datasets(args)
    train, val = loaders(*data, args, device, generator)
    LOG.info("Train sources %d, validation frames %d, batches %d", len(train.dataset), len(val.dataset), len(train))
    fit(args, build_model(args, device), train, val, device, generator, folder)


if __name__ == "__main__":
    main()
