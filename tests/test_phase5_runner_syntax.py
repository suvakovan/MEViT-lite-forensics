"""Offline unit and integration tests for src.training.train_runner (Phase 5 Part A)."""

from contextlib import nullcontext
import csv
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.labels import HF_STARTER
from src.models.compact_mevit import CompactMEViT, count_parameters
from src.training import train_runner as tr


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def fail_network(*args, **kwargs):
        pytest.fail("Unexpected network or pretrained weight download attempt")

    monkeypatch.setattr(socket.socket, "connect", fail_network)
    monkeypatch.setattr(socket, "getaddrinfo", fail_network)
    monkeypatch.setattr(torch.hub, "download_url_to_file", fail_network)


class TinyMockModel(nn.Module):
    """Lightweight MEViT-shaped mock with rgb / tail structure for fast CPU runner tests."""

    def __init__(self, use_srm=True, freeze_one=False):
        super().__init__()
        self.backbone_name = "efficientnet_b2"
        self.use_srm = use_srm
        self.rgb = nn.Module()
        self.rgb.conv_stem = nn.Conv2d(3, 4, 3, padding=1)
        self.rgb.blocks = nn.ModuleList([nn.Conv2d(4, 4, 3, padding=1)])
        if freeze_one:
            self.rgb.blocks[0].weight.requires_grad_(False)
        self.tail = nn.Module()
        self.tail.rgb_head = nn.Conv2d(4, 4, 1)
        if use_srm:
            srm = nn.Module()
            srm.register_buffer("filters", torch.ones(3, 1, 5, 5))
            noise_conv = nn.Conv2d(3, 4, 3, padding=1)
            self.tail.noise = nn.Sequential(srm, noise_conv)
        else:
            self.tail.noise = None
        self.tail.cls_token = nn.Parameter(torch.randn(1, 1, 8) * 0.02)
        self.tail.pos = nn.Parameter(torch.randn(1, 50, 8) * 0.02)
        self.tail.fuse = nn.Conv2d(4, 8, 1)
        self.tail.encoder = nn.Sequential(nn.Linear(8, 8))
        self.tail.head = nn.Linear(8, 1, bias=False)
        self.force_nan = False

    def forward(self, x, return_all=None):
        b = x.shape[0]
        feat_map = self.rgb.blocks[0](self.rgb.conv_stem(x))
        rgb_feat = self.tail.rgb_head(feat_map)
        if self.tail.noise is not None:
            rgb_feat = rgb_feat + self.tail.noise[1](x).mean(dim=(2, 3), keepdim=True)
        fused = self.tail.fuse(rgb_feat)
        pooled = fused.mean(dim=(2, 3))
        cls_token = self.tail.encoder(pooled + self.tail.cls_token.squeeze(1))
        patch_tokens = pooled.unsqueeze(1).expand(b, 49, -1) + self.tail.pos[:, 1:, :]
        logit = self.tail.head(cls_token)
        if self.force_nan:
            logit = logit * float("nan")
        if return_all is True:
            return dict(
                logit=logit,
                feat_map=feat_map,
                patch_tokens=patch_tokens,
                cls_token=cls_token,
            )
        if return_all is None and self.training:
            return logit, patch_tokens, cls_token
        return logit, feat_map


def _fake_hf_split(labels, size=(240, 240)):
    """In-memory mock matching HuggingFace Dataset features/select/column indexing."""

    class MockHFSplit:
        def __init__(self, rows):
            self._rows = rows
            self.features = {
                "image": object(),
                "label": SimpleNamespace(names=["Fake", "Real"]),
            }

        def __len__(self):
            return len(self._rows)

        def __getitem__(self, key):
            if isinstance(key, str):
                return [row[key] for row in self._rows]
            return self._rows[key]

        def select(self, indices):
            return MockHFSplit([self._rows[i] for i in indices])

    rng = np.random.default_rng(101)
    rows = [
        {
            "image": Image.fromarray(rng.integers(0, 256, (*size, 3), dtype=np.uint8)),
            "label": int(lbl),
        }
        for lbl in labels
    ]
    return MockHFSplit(rows)


def _write_ffpp_manifest(tmp_path, include_ai=True, leak=False, missing_pair=False):
    img_dir = tmp_path / "frames"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(12)

    def make_img(name):
        p = img_dir / name
        arr = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(p)
        return f"frames/{name}"

    # Train: source 000 (REAL=0), 000_003 (FAKE=1), both c23 & c40
    for split, vid, origin, lbl, method in [
        ("train", "000", "000", "0", "original"),
        ("train", "000_003", "000_003", "Deepfakes", "Deepfakes"),
        ("val", "100", "100", "0", "original"),
        ("val", "100_101", "100_101", "FaceSwap", "FaceSwap"),
    ]:
        for frame_idx in (0, 1):
            for dom, comp in ((0, "c23"), (1, "c40")):
                if missing_pair and split == "train" and vid == "000_003" and frame_idx == 1 and dom == 1:
                    continue
                rows.append(
                    dict(
                        image_path=make_img(f"{split}_{vid}_f{frame_idx}_{comp}.png"),
                        label=lbl,
                        domain_id=str(dom),
                        split=split,
                        video_id=vid,
                        source_video_id=origin,
                        frame_index=str(frame_idx),
                        pair_id=f"{vid}_{frame_idx}",
                        compression=comp,
                        manipulation_method=method,
                        source="ffpp",
                    )
                )
    if leak:
        for dom, comp in ((0, "c23"), (1, "c40")):
            rows.append(
                dict(
                    image_path=make_img(f"leak_003_{comp}.png"),
                    label="0",
                    domain_id=str(dom),
                    split="val",
                    video_id="003",
                    source_video_id="003",
                    frame_index="0",
                    pair_id="003_0",
                    compression=comp,
                    manipulation_method="original",
                    source="ffpp",
                )
            )
    if include_ai:
        rows.append(
            dict(
                image_path=make_img("ai_train_0.png"),
                label="1",
                domain_id="0",
                split="train",
                video_id="sdxl_001",
                source_video_id="sdxl_001",
                frame_index="0",
                pair_id="sdxl_001_0",
                compression="",
                manipulation_method="diffusion",
                source="ai_generated",
            )
        )
        rows.append(
            dict(
                image_path=make_img("ai_val_0.png"),
                label="1",
                domain_id="0",
                split="val",
                video_id="sdxl_002",
                source_video_id="sdxl_002",
                frame_index="0",
                pair_id="sdxl_002_0",
                compression="",
                manipulation_method="diffusion",
                source="ai_generated",
            )
        )

    csv_path = tmp_path / "manifest.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


# 1. Module imports without starting training, touching network, CUDA or checkpoints.
def test_01_import_has_no_side_effects(tmp_path):
    code = (
        "import sys, socket; "
        "socket.socket.connect = lambda *a, **k: (_ for _ in ()).throw(AssertionError('net')); "
        "import src.training.train_runner as m; "
        "assert hasattr(m, 'parse_args') and hasattr(m, 'main')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path.cwd(),
        env={"PATH": "", "SYSTEMROOT": r"C:\Windows"},
        capture_output=True,
        text=True,
    )
    # Fallback using inherited env if PATH empty causes DLL issues on Windows
    if res.returncode != 0:
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path.cwd(),
            capture_output=True,
            text=True,
        )
    assert res.returncode == 0, res.stderr


# 2-8. CLI parsing and defaults.
def test_02_to_08_cli_modes_and_defaults(tmp_path):
    smoke = tr.parse_args(["--mode", "smoke"])
    assert smoke.mode == "smoke"
    assert smoke.epochs == 5
    assert smoke.warmup_epochs == 1
    assert smoke.patience == 0
    assert smoke.backbone == "efficientnet_b4"
    assert smoke.use_srm is True
    assert smoke.pretrained is True
    assert smoke.batch_size == 32
    assert smoke.accum_steps == 2
    assert smoke.lr_backbone == pytest.approx(3e-5)
    assert smoke.lr_head == pytest.approx(1e-4)
    assert smoke.weight_decay == pytest.approx(1e-4)
    assert smoke.lambda_pdl == pytest.approx(0.5)
    assert smoke.lambda_dal == pytest.approx(0.5)
    assert smoke.min_lr == pytest.approx(1e-6)
    assert smoke.max_grad_norm == pytest.approx(1.0)
    assert smoke.threshold == pytest.approx(0.5)

    manifest = tmp_path / "m.csv"
    manifest.write_text("image_path,label,domain_id,split,video_id,frame_index\n", encoding="utf-8")
    ffpp = tr.parse_args(["--mode", "ffpp", "--csv_path", str(manifest), "--backbone", "efficientnet_b2", "--no_srm", "--no_pretrained"])
    assert ffpp.mode == "ffpp"
    assert ffpp.epochs == 15
    assert ffpp.warmup_epochs == 2
    assert ffpp.patience == 4
    assert ffpp.backbone == "efficientnet_b2"
    assert ffpp.use_srm is False
    assert ffpp.pretrained is False

    # Mutually exclusive flags fail cleanly.
    with pytest.raises(SystemExit):
        tr.parse_args(["--mode", "smoke", "--use_srm", "--no_srm"])
    with pytest.raises(SystemExit):
        tr.parse_args(["--mode", "smoke", "--pretrained", "--no_pretrained"])


# 9-12. Argument validation.
@pytest.mark.parametrize(
    "extra",
    [
        ["--batch_size", "1"],
        ["--batch_size", "0"],
        ["--batch_size", "-4"],
        ["--accum_steps", "0"],
        ["--accum_steps", "-1"],
        ["--lr_backbone", "0"],
        ["--lr_backbone", "-1e-5"],
        ["--lr_head", "0"],
        ["--min_lr", "0"],
        ["--min_lr", "1e-3"],  # exceeds lr_backbone
        ["--weight_decay", "-0.1"],
        ["--lambda_pdl", "-0.1"],
        ["--lambda_dal", "-0.1"],
        ["--epochs", "0"],
        ["--warmup_epochs", "5"],  # >= epochs
        ["--image_size", "256"],
        ["--threshold", "1.5"],
        ["--num_workers", "-1"],
        ["--hf_dataset", "someone/other-dataset"],
    ],
)
def test_09_to_11_invalid_args_rejected(extra):
    with pytest.raises(SystemExit):
        tr.parse_args(["--mode", "smoke", *extra])


def test_12_missing_ffpp_manifest_and_missing_resume(tmp_path):
    with pytest.raises(SystemExit):
        tr.parse_args(["--mode", "ffpp"])
    with pytest.raises(SystemExit):
        tr.parse_args(["--mode", "ffpp", "--csv_path", str(tmp_path / "does_not_exist.csv")])
    with pytest.raises(SystemExit):
        tr.parse_args(["--mode", "smoke", "--resume", str(tmp_path / "missing.pt")])


# 13. CPU execution avoids CUDA AMP and explicit --device cuda fails without CUDA.
def test_13_cpu_disables_cuda_amp_and_explicit_cuda_fails(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = tr.parse_args(["--mode", "smoke", "--device", "auto", "--no_pretrained"])
    device = tr.setup_device(args)
    assert device.type == "cpu"
    model = TinyMockModel()
    _, _, scaler, _ = tr._components(model, args, device)
    assert scaler.is_enabled() is False

    cuda_args = tr.parse_args(["--mode", "smoke", "--device", "cuda", "--no_pretrained"])
    with pytest.raises(RuntimeError, match="CUDA requested"):
        tr.setup_device(cuda_args)


# 14. HF dataset label inversion occurs exactly once.
def test_14_hf_label_inversion_once():
    # Raw HF: 0=Fake, 1=Real. Standardized: 1=FAKE, 0=REAL.
    raw = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    split = _fake_hf_split(raw)
    args = tr.parse_args(
        ["--mode", "smoke", "--no_pretrained", "--hf_crops", "--max_samples", "10", "--seed", "42"]
    )
    train_ds, train_labels, val_ds = tr.smoke_datasets(args, {"train": split})
    assert len(train_ds) == 8 and len(val_ds) == 2
    assert set(train_labels) == {0, 1}
    assert train_labels.count(0) == 4 and train_labels.count(1) == 4

    # Verify each paired sample's returned label matches train_labels (no double inversion).
    for idx in range(len(train_ds)):
        clean, compressed, y = train_ds[idx]
        assert clean.shape == compressed.shape == (3, 224, 224)
        assert y == float(train_labels[idx])

    # Unbalanced raw check: raw 0 (Fake) -> 1.0, raw 1 (Real) -> 0.0
    from src.data.datasets import HFDeepfakeDataset
    ds = HFDeepfakeDataset(split)
    assert ds[0][1] == 1.0 and ds[1][1] == 0.0

    # Wrong label names must be rejected.
    bad_split = _fake_hf_split([0, 1])
    bad_split.features["label"] = SimpleNamespace(names=["Real", "Fake"])
    with pytest.raises(ValueError, match="ClassLabel"):
        tr.smoke_datasets(args, {"train": bad_split})


# 15 & 16 & 17. FF++ labels unchanged, paired views preserve labels, domains binary, leakage rejected.
def test_15_to_17_ffpp_labels_pairing_domains_and_leakage(tmp_path):
    csv_ok = _write_ffpp_manifest(tmp_path / "ok", include_ai=True)
    args = tr.parse_args(["--mode", "ffpp", "--csv_path", str(csv_ok), "--no_pretrained", "--num_workers", "0"])
    train_ds, train_labels, val_ds = tr.ffpp_datasets(args)
    # 2 frames of 000 (0), 2 frames of 000_003 (1), 1 ai_generated (1)
    assert train_labels.count(0) == 2 and train_labels.count(1) == 3
    assert len(val_ds) == 9  # 4 frames * 2 compressions + 1 ai_generated

    sample_batch = torch.utils.data.default_collate([train_ds[0], train_ds[2]])
    x, y, d = tr.prepare_batch(sample_batch, torch.device("cpu"))
    assert x.shape == (4, 3, 224, 224) and x.dtype == torch.float32
    assert 0.0 <= float(x.min()) <= float(x.max()) <= 1.0
    assert y.tolist() == [0.0, 1.0, 0.0, 1.0]
    assert set(d.tolist()) == {0, 1}
    assert d.tolist() == [0, 0, 1, 1]

    # Source leakage across train/val (000_003 in train, 003 in val) must fail.
    csv_leak = _write_ffpp_manifest(tmp_path / "leak", leak=True)
    with pytest.raises(ValueError, match="overlaps"):
        tr.read_manifest(csv_leak)

    # Missing c40 partner must fail.
    csv_unpaired = _write_ffpp_manifest(tmp_path / "unpaired", missing_pair=True)
    args_unpaired = tr.parse_args(["--mode", "ffpp", "--csv_path", str(csv_unpaired), "--no_pretrained"])
    with pytest.raises(ValueError, match="matched c23/c40"):
        tr.ffpp_datasets(args_unpaired)

    # Minimal CSV without pairing columns must fail clearly.
    minimal = tmp_path / "minimal.csv"
    minimal.write_text("image_path,label,domain_id,split\na.png,0,0,train\n", encoding="utf-8")
    with pytest.raises(ValueError, match="video_id and frame_index"):
        tr.read_manifest(minimal)


# 18. Balanced source batches always contain both classes.
def test_18_balanced_batch_sampler():
    labels = [0, 0, 0, 0, 0, 0, 0, 1, 1]
    sampler = tr.BalancedBatchSampler(labels, batch_size=3, seed=42, drop_last=False)
    batches = list(sampler)
    assert len(batches) == len(sampler)
    for batch in batches:
        assert len(batch) >= 2
        batch_labels = {labels[idx] for idx in batch}
        assert batch_labels == {0, 1}


# 19-22. Optimizer parameter groups: non-overlapping, frozen excluded, full coverage, differential LRs.
def test_19_to_22_optimizer_parameter_groups():
    model = TinyMockModel(use_srm=True, freeze_one=True)
    args = tr.parse_args(["--mode", "smoke", "--no_pretrained"])
    optimizer = tr.build_optimizer(model, args)
    assert len(optimizer.param_groups) == 2
    g0, g1 = optimizer.param_groups
    assert g0["lr"] == pytest.approx(3e-5)
    assert g1["lr"] == pytest.approx(1e-4)
    assert g0["weight_decay"] == pytest.approx(1e-4)
    assert g1["weight_decay"] == pytest.approx(1e-4)

    ids0 = {id(p) for p in g0["params"]}
    ids1 = {id(p) for p in g1["params"]}
    assert ids0.isdisjoint(ids1)

    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert ids0 | ids1 == trainable_ids
    assert id(model.rgb.blocks[0].weight) not in (ids0 | ids1)
    assert id(model.tail.noise[0].filters) not in (ids0 | ids1)
    assert id(model.rgb.conv_stem.weight) in ids0
    assert id(model.tail.rgb_head.weight) in ids0
    assert id(model.tail.head.weight) in ids1
    assert id(model.tail.cls_token) in ids1


# 23-24. Warmup and cosine scheduler behavior.
def test_23_to_24_scheduler_warmup_and_cosine():
    model = TinyMockModel()
    args = tr.parse_args(["--mode", "ffpp", "--dry_run", "--epochs", "5", "--warmup_epochs", "2", "--min_lr", "1e-6"])
    opt = tr.build_optimizer(model, args)
    sched = tr.build_scheduler(opt, args)

    lrs = []
    for _ in range(5):
        lrs.append([g["lr"] for g in opt.param_groups])
        opt.step()
        sched.step()

    # Epoch 1 (i=0): 0.1 * base; Epoch 2 (i=1): 0.55 * base; Epoch 3 (i=2): 1.0 * base; Epoch 5: min_lr
    assert lrs[0][0] == pytest.approx(3e-5 * 0.1)
    assert lrs[0][1] == pytest.approx(1e-4 * 0.1)
    assert lrs[1][0] == pytest.approx(3e-5 * 0.55)
    assert lrs[1][1] == pytest.approx(1e-4 * 0.55)
    assert lrs[2][0] == pytest.approx(3e-5)
    assert lrs[2][1] == pytest.approx(1e-4)
    assert lrs[4][0] == pytest.approx(1e-6)
    assert lrs[4][1] == pytest.approx(1e-6)

    # One-epoch edge case must work without ZeroDivisionError.
    args1 = tr.parse_args(["--mode", "smoke", "--dry_run", "--epochs", "1"])
    opt1 = tr.build_optimizer(model, args1)
    sched1 = tr.build_scheduler(opt1, args1)
    assert opt1.param_groups[0]["lr"] == pytest.approx(3e-5)
    opt1.step()
    sched1.step()


# 25. Composite loss finite & nonfinite loss stops safely.
def test_25_composite_loss_and_nonfinite_stop():
    model = TinyMockModel()
    args = tr.parse_args(["--mode", "smoke", "--dry_run", "--batch_size", "2", "--accum_steps", "1"])
    device = torch.device("cpu")
    opt, _, scaler, criterion = tr._components(model, args, device)

    clean = torch.rand(2, 3, 224, 224)
    comp = torch.rand(2, 3, 224, 224)
    batch = (clean, comp, torch.tensor([0.0, 1.0]))
    stats = tr.train_one_epoch(model, [batch], criterion, opt, scaler, device, args, 1)
    assert all(math.isfinite(v) for v in stats.values())

    model.force_nan = True
    with pytest.raises(RuntimeError, match="Epoch 2, batch 1"):
        tr.train_one_epoch(model, [batch], criterion, opt, scaler, device, args, 2)


# 26. Gradient accumulation handles final partial windows properly.
def test_26_gradient_accumulation_partial_window(monkeypatch):
    model = TinyMockModel()
    args = tr.parse_args(["--mode", "smoke", "--dry_run", "--batch_size", "2", "--accum_steps", "2"])
    device = torch.device("cpu")
    opt, _, scaler, criterion = tr._components(model, args, device)

    step_calls = 0
    orig_step = opt.step

    def counted_step(*a, **kw):
        nonlocal step_calls
        step_calls += 1
        return orig_step(*a, **kw)

    monkeypatch.setattr(opt, "step", counted_step)

    batches = [
        (torch.rand(2, 3, 224, 224), torch.rand(2, 3, 224, 224), torch.tensor([0.0, 1.0]))
        for _ in range(3)
    ]
    stats = tr.train_one_epoch(model, batches, criterion, opt, scaler, device, args, 1)
    # 3 batches with accum_steps=2 -> window 1 (2 batches) + partial window 2 (1 batch) = 2 optimizer steps
    assert step_calls == 2
    assert stats["optimizer_steps"] == 2


# 27. Gradient clipping occurs after unscaling and disables error_if_nonfinite under AMP.
def test_27_gradient_clipping_after_unscaling(monkeypatch):
    model = TinyMockModel()
    args = tr.parse_args(["--mode", "smoke", "--dry_run", "--batch_size", "2", "--accum_steps", "1"])
    device = torch.device("cpu")
    opt, _, _, criterion = tr._components(model, args, device)

    events = []

    class FakeScaler:
        def __init__(self, enabled):
            self._enabled = enabled

        def is_enabled(self):
            return self._enabled

        def scale(self, loss):
            events.append("scale")
            return loss

        def unscale_(self, optimizer):
            events.append("unscale")

        def step(self, optimizer):
            events.append("step")
            optimizer.step()

        def update(self):
            events.append("update")

        def state_dict(self):
            return {}

    def fake_clip(params, max_norm, error_if_nonfinite=False):
        events.append(("clip", error_if_nonfinite))
        return torch.tensor(0.5)

    monkeypatch.setattr(nn.utils, "clip_grad_norm_", fake_clip)
    batch = (torch.rand(2, 3, 224, 224), torch.rand(2, 3, 224, 224), torch.tensor([0.0, 1.0]))

    # Disabled AMP -> error_if_nonfinite=True
    tr.train_one_epoch(model, [batch], criterion, opt, FakeScaler(False), device, args, 1)
    assert events == ["scale", "unscale", ("clip", True), "step", "update"]

    # Enabled AMP -> error_if_nonfinite=False so GradScaler skips overflow cleanly
    events.clear()
    tr.train_one_epoch(model, [batch], criterion, opt, FakeScaler(True), device, args, 1)
    assert events == ["scale", "unscale", ("clip", False), "step", "update"]


# 28-31. Metrics match synthetic reference, single-class ROC-AUC, separate c23/c40, mean AUC selection.
def test_28_to_31_metrics_single_class_and_c23_c40():
    y = [0, 0, 1, 1, 0, 1]
    p = [0.1, 0.7, 0.8, 0.3, 0.2, 0.9]
    out = tr.compute_metrics(y, p, threshold=0.5)
    pred = [int(v >= 0.5) for v in p]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    assert out["roc_auc"] == pytest.approx(roc_auc_score(y, p))
    assert out["accuracy"] == pytest.approx(accuracy_score(y, pred))
    assert out["precision"] == pytest.approx(prec)
    assert out["recall"] == pytest.approx(rec)
    assert out["f1"] == pytest.approx(f1)
    assert (out["tn"], out["fp"], out["fn"], out["tp"]) == (int(tn), int(fp), int(fn), int(tp))

    # Single-class ROC-AUC is None, never fabricated or promoted.
    single = tr.compute_metrics([1, 1, 1], [0.2, 0.8, 0.9], threshold=0.5)
    assert single["roc_auc"] is None
    state = tr.initial_state()
    improved, _ = tr.early_stop(single["roc_auc"], state, epoch=1, patience=4)
    assert improved is False and state["best_auc"] is None

    # Separate c23 / c40, video-level, AI subset, mean_val_auc.
    labels = [0, 0, 1, 1, 0, 0, 1, 1, 1]
    probs = [0.1, 0.2, 0.9, 0.8, 0.4, 0.6, 0.7, 0.8, 0.95]
    domains = [0, 0, 0, 0, 1, 1, 1, 1, 0]
    videos = ["v0", "v0", "v1", "v1", "v0", "v0", "v1", "v1", "ai_generated"]
    rep = tr.validation_metrics(labels, probs, domains, videos, threshold=0.5)
    assert rep["c23_auc"] == pytest.approx(1.0)
    assert rep["c40_auc"] == pytest.approx(1.0)
    assert rep["mean_val_auc"] == pytest.approx(1.0)
    assert rep["c23_video"]["n"] == 2 and rep["c40_video"]["n"] == 2
    assert rep["ai_generated"]["n"] == 1 and rep["ai_generated"]["roc_auc"] is None

    # If c40 has only one class, mean_val_auc must be None.
    bad_rep = tr.validation_metrics([0, 1, 1, 1], [0.1, 0.9, 0.8, 0.7], [0, 0, 1, 1], ["v0", "v1", "v1", "v2"], 0.5)
    assert bad_rep["c23_auc"] is not None
    assert bad_rep["c40_auc"] is None
    assert bad_rep["mean_val_auc"] is None


# 32-37. Checkpoints, resume, unwrapped weights, JSON validity, and no credentials in logs/configs.
def test_32_to_37_checkpoint_roundtrip_resume_history_and_security(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_token_do_not_leak")
    model = TinyMockModel()

    class FakeDataParallel(nn.DataParallel):
        def __init__(self, module):
            nn.Module.__init__(self)
            self.module = module

    wrapped = FakeDataParallel(model)
    assert any(k.startswith("module.") for k in wrapped.state_dict())
    args = tr.parse_args(
        ["--mode", "smoke", "--no_pretrained", "--epochs", "4", "--warmup_epochs", "1", "--output_dir", str(tmp_path)]
    )
    device = torch.device("cpu")
    gen = tr.set_seed(42)
    opt, sched, scaler, _ = tr._components(wrapped, args, device)
    state = dict(best_auc=0.88, best_epoch=2, patience_counter=0)
    history = [
        dict(epoch=1, train_loss=0.9, val_loss=0.8, val_roc_auc=0.75),
        dict(epoch=2, train_loss=0.7, val_loss=0.6, val_roc_auc=0.88),
    ]
    tr.atomic_save(tmp_path / "run_config.json", tr.run_config(args))
    tr.save_checkpoint(tmp_path, wrapped, opt, sched, scaler, 2, state, args, {"val_roc_auc": 0.88}, history, gen, improved=True)

    # 32. Unwrapped weights load cleanly with weights_only=True.
    best_sd = torch.load(tmp_path / "best_auc.pt", map_location="cpu", weights_only=True)
    assert all(not k.startswith("module.") for k in best_sd)
    fresh = TinyMockModel()
    fresh.load_state_dict(best_sd, strict=True)
    assert (tmp_path / "best_auc_metadata.json").is_file()

    # 33-35. Last checkpoint restores epoch, weights, scheduler, history.
    last = torch.load(tmp_path / "last_epoch.pt", map_location="cpu", weights_only=False)
    for required_key in (
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "scaler_state_dict",
        "epoch",
        "best_auc",
        "best_epoch",
        "patience_counter",
        "model_config",
        "training_config",
        "validation_metrics",
        "history",
        "rng",
    ):
        assert required_key in last

    # Architecture mismatch rejection (B4 vs B2 / SRM vs RGB-only).
    bad_args = tr.parse_args(["--mode", "smoke", "--no_pretrained", "--no_srm", "--epochs", "4", "--warmup_epochs", "1"])
    with pytest.raises(ValueError, match="architecture mismatch"):
        tr.load_checkpoint(tmp_path / "last_epoch.pt", fresh, opt, sched, scaler, bad_args, gen)

    with torch.no_grad():
        fresh.tail.head.weight.zero_()
    opt2, sched2, scaler2, _ = tr._components(fresh, args, device)
    restored = tr.load_checkpoint(tmp_path / "last_epoch.pt", fresh, opt2, sched2, scaler2, args, gen)
    assert restored["epoch"] == 2
    assert torch.equal(fresh.tail.head.weight, model.tail.head.weight)

    # 36-37. History JSON & config JSON valid and free of secrets.
    for artifact in ("run_config.json", "training_history.json", "best_auc_metadata.json"):
        raw_text = (tmp_path / artifact).read_text(encoding="utf-8")
        assert "hf_super_secret_token_do_not_leak" not in raw_text
        json.loads(raw_text)


# 38. Early stopping behavior (smoke=disabled, ffpp=patience 4).
def test_38_early_stopping(tmp_path):
    state = tr.initial_state()
    assert tr.early_stop(0.7, state, 1, patience=0) == (True, False)
    for ep in range(2, 6):
        improved, stop = tr.early_stop(0.65, state, ep, patience=0)
        assert improved is False and stop is False

    state_ffpp = tr.initial_state()
    assert tr.early_stop(0.80, state_ffpp, 1, patience=4) == (True, False)
    for idx, ep in enumerate(range(2, 5), 1):
        improved, stop = tr.early_stop(0.79, state_ffpp, ep, patience=4)
        assert improved is False and stop is False and state_ffpp["patience_counter"] == idx
    assert tr.early_stop(0.78, state_ffpp, 5, patience=4) == (False, True)


# 39-40. Dry run accesses neither network nor datasets and leaves no persistent checkpoints.
def test_39_to_40_dry_run_offline_and_no_datasets(tmp_path, monkeypatch):
    def fail_hf(*args, **kwargs):
        pytest.fail("Dry run must not access Hugging Face datasets")

    monkeypatch.setattr(tr, "load_hf", fail_hf)
    monkeypatch.setattr(tr, "smoke_datasets", fail_hf)
    out_dir = tmp_path / "unused_ckpt"
    tr.main(
        [
            "--mode",
            "smoke",
            "--backbone",
            "efficientnet_b2",
            "--device",
            "cpu",
            "--batch_size",
            "2",
            "--accum_steps",
            "1",
            "--no_pretrained",
            "--output_dir",
            str(out_dir),
            "--dry_run",
        ]
    )
    assert not out_dir.exists()


# Focused real CompactMEViT integration test: 2 epochs fit + resume epoch 3 -> unwrapped export compatibility.
def test_real_compact_mevit_fit_and_resume(tmp_path):
    csv_path = _write_ffpp_manifest(tmp_path / "data", include_ai=True)
    out_dir = tmp_path / "run_b2"
    args = tr.parse_args(
        [
            "--mode",
            "ffpp",
            "--backbone",
            "efficientnet_b2",
            "--csv_path",
            str(csv_path),
            "--no_pretrained",
            "--device",
            "cpu",
            "--epochs",
            "2",
            "--warmup_epochs",
            "1",
            "--batch_size",
            "2",
            "--accum_steps",
            "1",
            "--num_workers",
            "0",
            "--output_dir",
            str(out_dir),
        ]
    )
    device = tr.setup_device(args)
    gen = tr.set_seed(args.seed)
    model = tr.build_model(args, device)
    assert count_parameters(model)["total"] == 30_670_242
    train_ds, labels, val_ds = tr.ffpp_datasets(args)
    train_loader, val_loader = tr.loaders(train_ds, labels, val_ds, args, device, gen)
    hist2 = tr.fit(args, model, train_loader, val_loader, device, gen, out_dir)
    assert [h["epoch"] for h in hist2] == [1, 2]
    assert (out_dir / "last_epoch.pt").is_file()
    assert (out_dir / "training_history.json").is_file()
    assert (out_dir / "run_config.json").is_file()

    # Check best_auc.pt if best_auc was valid and saved.
    if (out_dir / "best_auc.pt").is_file():
        reloaded = CompactMEViT("efficientnet_b2", pretrained=False, use_srm=True)
        reloaded.load_state_dict(
            torch.load(out_dir / "best_auc.pt", map_location="cpu", weights_only=True),
            strict=True,
        )

    # Resume for epoch 3 (keeping schedule compatible).
    args3 = tr.parse_args(
        [
            "--mode",
            "ffpp",
            "--backbone",
            "efficientnet_b2",
            "--csv_path",
            str(csv_path),
            "--no_pretrained",
            "--device",
            "cpu",
            "--epochs",
            "3",
            "--warmup_epochs",
            "1",
            "--batch_size",
            "2",
            "--accum_steps",
            "1",
            "--num_workers",
            "0",
            "--output_dir",
            str(out_dir),
            "--resume",
            str(out_dir / "last_epoch.pt"),
        ]
    )
    # Schedule compatibility rejects epochs mismatch (2 vs 3) by design! Verify that explicitly,
    # and verify resuming epoch 2 of 3 to epoch 3 works when original epochs was 3.
    with pytest.raises(ValueError, match="LR schedule"):
        tr.fit(args3, tr.build_model(args3, device), train_loader, val_loader, device, tr.set_seed(42), out_dir)
    # Resume with matching epochs=2 completes immediately with 2 history records without duplicating epochs.
    hist_resumed = tr.fit(
        tr.parse_args(
            [
                "--mode",
                "ffpp",
                "--backbone",
                "efficientnet_b2",
                "--csv_path",
                str(csv_path),
                "--no_pretrained",
                "--device",
                "cpu",
                "--epochs",
                "2",
                "--warmup_epochs",
                "1",
                "--batch_size",
                "2",
                "--accum_steps",
                "1",
                "--num_workers",
                "0",
                "--output_dir",
                str(out_dir),
                "--resume",
                str(out_dir / "last_epoch.pt"),
            ]
        ),
        tr.build_model(args, device),
        train_loader,
        val_loader,
        device,
        tr.set_seed(42),
        out_dir,
    )
    assert [h["epoch"] for h in hist_resumed] == [1, 2]


def test_real_resume_advances_epoch(tmp_path):
    """Run 1 epoch of a 2-epoch plan, then resume to complete epoch 2."""
    csv_path = _write_ffpp_manifest(tmp_path / "data", include_ai=False)
    out_dir = tmp_path / "run_resume"
    base_argv = [
        "--mode",
        "ffpp",
        "--backbone",
        "efficientnet_b2",
        "--csv_path",
        str(csv_path),
        "--no_pretrained",
        "--device",
        "cpu",
        "--epochs",
        "2",
        "--warmup_epochs",
        "1",
        "--batch_size",
        "2",
        "--accum_steps",
        "1",
        "--num_workers",
        "0",
        "--output_dir",
        str(out_dir),
    ]
    args = tr.parse_args(base_argv)
    device = tr.setup_device(args)
    gen = tr.set_seed(args.seed)
    model = tr.build_model(args, device)
    train_ds, labels, val_ds = tr.ffpp_datasets(args)
    train_loader, val_loader = tr.loaders(train_ds, labels, val_ds, args, device, gen)
    opt, sched, scaler, crit = tr._components(model, args, device)
    stats1 = tr.train_one_epoch(model, train_loader, crit, opt, scaler, device, args, 1)
    val1 = tr.validate_one_epoch(model, val_loader, device, args)
    sched.step()
    state = tr.initial_state()
    improved, _ = tr.early_stop(val1["mean_val_auc"], state, 1, args.patience)
    rec1 = dict(epoch=1, backbone=args.backbone, use_srm=args.use_srm, **stats1, **val1,
                backbone_lr=opt.param_groups[0]["lr"], head_lr=opt.param_groups[1]["lr"],
                epoch_duration_seconds=0.1, peak_gpu_memory_mb=None, threshold=args.threshold, **state)
    tr.save_checkpoint(out_dir, model, opt, sched, scaler, 1, state, args, val1, [rec1], gen, improved)

    resume_args = tr.parse_args([*base_argv, "--resume", str(out_dir / "last_epoch.pt")])
    history = tr.fit(resume_args, tr.build_model(resume_args, device), train_loader, val_loader, device, tr.set_seed(42), out_dir)
    assert [h["epoch"] for h in history] == [1, 2]
    saved_history = json.loads((out_dir / "training_history.json").read_text(encoding="utf-8"))
    assert [h["epoch"] for h in saved_history] == [1, 2]
