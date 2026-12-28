"""Training datasets and source-safe splits. No constructor downloads datasets."""
import math
from numbers import Integral, Real
from pathlib import Path, PurePosixPath
import random
import re

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, get_worker_info

from .augmentations import get_val_transforms, training_views
from .labels import HF_STARTER, FFPP, binary_label, batch_labels
from .validation import binary_value, validate_rgb_uint8


def create_video_level_splits(video_ids: list[str], train_ratio: float = 0.70,
                              val_ratio: float = 0.15, seed: int = 42) -> dict[str, set[str]]:
    """Deterministic custom splits. n=1: train only; n=2: train/test, empty val.

    For n>=3 reserve at least one item per split. Ratios then approximate desired
    proportions at small n. Empty input is rejected, never an empty train split.
    """
    if isinstance(video_ids, (str, bytes)):
        raise ValueError("video_ids must be a collection of nonempty strings")
    ids = list(video_ids)
    if not ids or any(not isinstance(v, str) or not v.strip() for v in ids):
        raise ValueError("video_ids must contain nonempty strings")
    for ratio in (train_ratio, val_ratio):
        if isinstance(ratio, bool) or not isinstance(ratio, Real) or not math.isfinite(ratio) or not 0 < ratio < 1:
            raise ValueError("Split ratios must be finite and within (0,1)")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be less than 1")
    unique = sorted(set(ids))
    random.Random(seed).shuffle(unique)
    n = len(unique)
    if n < 3:
        n_train, n_val = 1, 0
    else:
        n_train = min(max(1, int(n * train_ratio)), n - 2)
        n_val = min(max(1, int(n * val_ratio)), n - n_train - 1)
    return dict(train=set(unique[:n_train]), val=set(unique[n_train:n_train+n_val]),
                test=set(unique[n_train+n_val:]))


def ffpp_source_ids(video_id: str) -> frozenset[str]:
    """Parse numeric FF++ video IDs or frames under a numeric video directory.

    Frame filenames are not source IDs. Ambiguous layouts must supply canonical
    video IDs rather than relying on guesses about frame-name prefixes.
    """
    if not isinstance(video_id, str) or not video_id.strip():
        raise ValueError("Expected a nonempty FF++ video reference")
    path = PurePosixPath(video_id.replace("\\", "/"))
    if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        candidates = reversed(path.parts[:-1])
    else:
        candidates = [path.stem]
    for candidate in candidates:
        if re.fullmatch(r"\d+(?:_\d+)?", candidate):
            return frozenset(candidate.split("_"))
    raise ValueError(f"Cannot identify FF++ source IDs for {video_id!r}; supply its canonical video ID")


def group_ffpp_sources(video_ids) -> list[set[str]]:
    if isinstance(video_ids, (str, bytes)):
        raise ValueError("FF++ video IDs must be a collection")
    ids = list(video_ids)
    if not ids:
        raise ValueError("FF++ video IDs must not be empty")
    parents = {}
    def find(value):
        parents.setdefault(value, value)
        if parents[value] != value:
            parents[value] = find(parents[value])
        return parents[value]
    references = {}
    for video_id in ids:
        sources = sorted(ffpp_source_ids(video_id))
        references[video_id] = sources
        for source in sources[1:]:
            left, right = find(sources[0]), find(source)
            parents[max(left, right)] = min(left, right)
        find(sources[0])
    groups = {}
    for video_id, sources in references.items():
        groups.setdefault(find(sources[0]), set()).add(video_id)
    return [groups[key] for key in sorted(groups)]


def validate_source_disjoint_splits(splits) -> None:
    if set(splits) != {"train", "val", "test"}:
        raise ValueError("Expected train, val and test splits")
    owners = {}
    for name, references in splits.items():
        for reference in references:
            for source in ffpp_source_ids(reference):
                if source in owners and owners[source] != name:
                    raise ValueError(f"FF++ source {source} overlaps {owners[source]} and {name}")
                owners[source] = name


def create_ffpp_splits(video_ids, train_ratio=0.70, val_ratio=0.15, seed=42,
                       official_splits=None) -> dict[str, set[str]]:
    """Use supplied official definitions, or custom connected-source group splits.

    Official values may contain canonical video strings or two-source ID pairs.
    Missing sources or cross-split relationships raise errors. Custom results
    are NOT claimed to reproduce the official benchmark split.
    """
    groups = group_ffpp_sources(video_ids)
    if official_splits is not None:
        if set(official_splits) != {"train", "val", "test"}:
            raise ValueError("Official definitions need train, val and test")
        normalized = {}
        for name, entries in official_splits.items():
            if isinstance(entries, (str, bytes)):
                raise ValueError("Official split entries must be sequences of IDs or pairs")
            normalized[name] = [entry if isinstance(entry, str) else "_".join(entry) for entry in entries]
        validate_source_disjoint_splits(normalized)
        assigned = {source: name for name, refs in normalized.items()
                    for ref in refs for source in ffpp_source_ids(ref)}
        result = dict(train=set(), val=set(), test=set())
        for group in groups:
            sources = {s for ref in group for s in ffpp_source_ids(ref)}
            if any(source not in assigned for source in sources):
                raise ValueError("Official definitions are missing a source in the requested videos")
            targets = {assigned[s] for s in sources}
            if len(targets) != 1:
                raise ValueError("Related FF++ sources cross official split boundaries")
            result[targets.pop()].update(group)
    else:
        keys = [str(i) for i in range(len(groups))]
        assignment = create_video_level_splits(keys, train_ratio, val_ratio, seed)
        result = {name: set().union(*(groups[int(i)] for i in indices)) if indices else set()
                  for name, indices in assignment.items()}
    validate_source_disjoint_splits(result)
    return result


def remap_hf_deepfake_label(raw_label: int) -> int:
    return binary_label(HF_STARTER, raw_label)


def standardize_training_labels(labels, *, sources, labels_are_standardized=False):
    """Explicit opt-in avoids re-inverting labels produced by dataset wrappers."""
    if not isinstance(labels_are_standardized, bool):
        raise ValueError("labels_are_standardized must be boolean")
    if not labels_are_standardized:
        return batch_labels(sources, labels)
    values = labels.tolist() if hasattr(labels, "tolist") else list(labels)
    return [binary_value(value) for value in values]


def _rgb(image):
    if isinstance(image, Image.Image):
        return np.ascontiguousarray(np.asarray(image.convert("RGB")))
    if isinstance(image, np.ndarray) and image.dtype == np.uint8:
        if image.ndim == 2 or (image.ndim == 3 and image.shape[-1] == 4):
            return np.ascontiguousarray(np.asarray(Image.fromarray(image).convert("RGB")))
    return np.ascontiguousarray(validate_rgb_uint8(image))


def _validate_tensor(tensor):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32 or tensor.ndim != 3 or tensor.shape[0] != 3 or min(tensor.shape[1:]) <= 0:
        raise ValueError("Transform must return a float32 CHW RGB tensor")
    if not torch.isfinite(tensor).all() or tensor.min() < 0 or tensor.max() > 1:
        raise ValueError("Transform output must be finite within [0,1]; no external ImageNet normalization")
    return tensor.contiguous()


def _tensor(image, transform):
    result = transform(image=image)
    return _validate_tensor(result["image"] if isinstance(result, dict) else result)


class HFDeepfakeDataset(Dataset):
    source = HF_STARTER
    labels_are_standardized = True

    def __init__(self, split, transform=None, image_column="image", label_column="label"):
        if len(split) == 0:
            raise ValueError("HF dataset split must not be empty")
        self.split = split
        self.transform = transform if transform is not None else get_val_transforms()
        self.image_column, self.label_column = image_column, label_column

    def __len__(self):
        return len(self.split)

    def _sample(self, index):
        record = self.split[index]
        return _rgb(record[self.image_column]), float(remap_hf_deepfake_label(record[self.label_column])), 0

    def __getitem__(self, index):
        image, label, domain = self._sample(index)
        return _tensor(image, self.transform), label, domain


class FFPPFrameDataset(Dataset):
    labels_are_standardized = True

    def __init__(self, records, transform=None, source=FFPP):
        self.records = list(records)
        if not self.records:
            raise ValueError("Frame dataset must not be empty")
        self.source = source
        self.transform = transform if transform is not None else get_val_transforms()
        for path, label, domain in self.records:
            if not isinstance(path, (str, Path)):
                raise TypeError("Image paths must be str or pathlib.Path")
            binary_value(label)
            binary_value(domain, "compression domain")
            if source == "ai_generated" and label != 1:
                raise ValueError("AI-generated faces must have FAKE label 1")

    def __len__(self):
        return len(self.records)

    def _sample(self, index):
        path, label, domain = self.records[index]
        with Image.open(path) as image:
            rgb = _rgb(image)
        return rgb, float(binary_value(label)), binary_value(domain, "compression domain")

    def __getitem__(self, index):
        image, label, domain = self._sample(index)
        return _tensor(image, self.transform), label, domain


class PairedFaceDataset(Dataset):
    """Return clean, compressed, standardized label for the existing train_step.

    Real c23/c40 pairs require matching explicit (video_id, frame_index) keys.
    A single base dataset generates a JPEG partner while retaining the source.
    """
    labels_are_standardized = True

    def __init__(self, dataset, compressed_dataset=None, pair_ids=None,
                 compressed_pair_ids=None, transform=None):
        if not len(dataset) or not hasattr(dataset, "_sample"):
            raise ValueError("Expected a nonempty compatible base dataset")
        self.dataset, self.compressed_dataset = dataset, compressed_dataset
        self.source = dataset.source
        self.transform = transform if transform is not None else training_views()
        self.pair_ids = tuple(pair_ids) if pair_ids is not None else None
        if compressed_dataset is not None:
            if not hasattr(compressed_dataset, "_sample") or len(compressed_dataset) != len(dataset):
                raise ValueError("Clean/compressed datasets must have equal lengths")
            if self.source != compressed_dataset.source:
                raise ValueError("Clean/compressed datasets must share the same source")
            if self.pair_ids is None or compressed_pair_ids is None:
                raise ValueError("Real pairs require explicit video/frame correspondence keys")
            other = tuple(compressed_pair_ids)
            if len(self.pair_ids) != len(dataset) or self.pair_ids != other:
                raise ValueError("Clean/compressed video/frame correspondence is inconsistent")
            for key in self.pair_ids:
                if (not isinstance(key, tuple) or len(key) != 2 or not isinstance(key[0], str)
                        or not key[0] or isinstance(key[1], bool) or not isinstance(key[1], Integral) or key[1] < 0):
                    raise ValueError("Pair keys must be (video_id, nonnegative frame_index) tuples")
        elif self.pair_ids is not None and len(self.pair_ids) != len(dataset):
            raise ValueError("Expected one correspondence key per source image")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label, domain = self.dataset._sample(index)
        if domain != 0:
            raise ValueError("Clean partner must use compression domain 0")
        if self.compressed_dataset is None:
            clean, compressed = self.transform(image)
        else:
            partner, other_label, other_domain = self.compressed_dataset._sample(index)
            if label != other_label or other_domain != 1:
                raise ValueError("Real pairs need equal labels and clean/compressed domains 0/1")
            clean, compressed = self.transform(image, compressed_image=partner)
        # Both are validated with the same range/layout contract as ordinary datasets.
        for tensor in (clean, compressed):
            _validate_tensor(tensor)
        return clean, compressed, label


def seed_everything(seed=42):
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer within [0,2**32)")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def _seed_transform(dataset, seed):
    transform = getattr(dataset, "transform", None)
    if hasattr(transform, "set_random_seed"):
        transform.set_random_seed(seed)
    for name in ("dataset", "compressed_dataset"):
        child = getattr(dataset, name, None)
        if child is not None:
            _seed_transform(child, seed)


def seed_worker(worker_id):
    """Top-level function suitable for Windows spawn DataLoader workers."""
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    info = get_worker_info()
    if info is not None:
        _seed_transform(info.dataset, seed)
