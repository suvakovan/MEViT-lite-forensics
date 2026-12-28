import math
from numbers import Real

import timm
import torch
from torch import nn
from .srm_layer import SRMLayer


def stage(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.GELU()
    )


class Block(nn.Module):
    """Explicit attention keeps batch dimensions dynamic during legacy ONNX export."""

    def __init__(self, embed_dim=512, num_heads=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.embed_dim = embed_dim
        hidden = int(embed_dim * mlp_ratio)
        self.qkv = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 3 * embed_dim))
        self.drop = nn.Dropout(dropout)
        self.project = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.Dropout(dropout))
        self.mlp = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        qkv = self.qkv(x).reshape(-1, 50, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        attention = (q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)).softmax(-1)
        mixed = (self.drop(attention) @ v).transpose(1, 2).reshape(-1, 50, self.embed_dim)
        x = x + self.project(mixed)
        return x + self.mlp(x)


class CompactMEViT(nn.Module):
    """Input float RGB [B,3,224,224] in [0,1]. Outputs fake logits and final block maps in evaluation mode."""

    def __init__(self, backbone_name=None, pretrained=False, use_srm=True,
                 embed_dim=512, vit_depth=6, num_heads=8, mlp_ratio=4.0,
                 dropout=0.1, srm_channels=128, *, backbone=None):
        super().__init__()
        if backbone_name is not None and backbone is not None and backbone_name != backbone:
            raise ValueError("Conflicting backbone and backbone_name")
        if backbone_name is not None:
            backbone = backbone_name
        if backbone is None:
            backbone = "efficientnet_b4"
        for name, value in (("embed_dim", embed_dim), ("vit_depth", vit_depth),
                            ("num_heads", num_heads), ("srm_channels", srm_channels)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        for name, value in (("dropout", dropout), ("mlp_ratio", mlp_ratio)):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not 0 <= dropout < 1 or mlp_ratio <= 0 or int(embed_dim * mlp_ratio) < 1:
            raise ValueError("Require dropout in [0,1) and a positive MLP width")
        if not isinstance(use_srm, bool) or not isinstance(pretrained, bool):
            raise ValueError("use_srm and pretrained must be boolean")
        self.backbone_name = backbone
        self.use_srm = use_srm
        if backbone not in ("efficientnet_b4", "efficientnet_b2"):
            raise ValueError("Choose efficientnet_b4 or efficientnet_b2")
        self.rgb = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0, global_pool=""
        )
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )
        self.tail = ClassificationTail(self.rgb, use_srm, embed_dim, vit_depth,
                                       num_heads, mlp_ratio, dropout, srm_channels)

    def forward(self, x: torch.Tensor, return_all: bool | None = None):
        if return_all is not None and not isinstance(return_all, bool):
            raise ValueError("return_all must be bool or None")
        net = self.rgb
        stem = net.bn1(net.conv_stem((x - self.mean) / self.std))
        feat_map = net.blocks(stem)
        logit, patches, cls = self.tail(x, feat_map)
        if return_all is True:
            return dict(logit=logit, feat_map=feat_map, patch_tokens=patches, cls_token=cls)
        if return_all is None and self.training:
            return logit, patches, cls
        return logit, feat_map


class SRMNoiseBranch(nn.Sequential):
    """Keep numeric child names for legacy tail.noise.* checkpoints."""

    def __init__(self, srm_channels=128):
        super().__init__(
            SRMLayer(),
            stage(3, 32, 2),
            stage(32, 64, 2),
            stage(64, srm_channels, 2),
            nn.AvgPool2d(4),
        )


class ClassificationTail(nn.Module):
    """Everything downstream of the final EfficientNet block, including the parallel SRM branch."""

    def __init__(self, rgb, use_srm=True, embed_dim=512, vit_depth=6,
                 num_heads=8, mlp_ratio=4.0, dropout=0.1, srm_channels=128):
        super().__init__()
        self.rgb_head = nn.Sequential(rgb.conv_head, rgb.bn2)
        # Transfer ownership so pretrained parameters are registered exactly once.
        rgb.conv_head = nn.Identity()
        rgb.bn2 = nn.Identity()
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.noise = SRMNoiseBranch(srm_channels) if use_srm else None
        self.fuse = nn.Sequential(
            nn.Conv2d(rgb.num_features + (srm_channels if use_srm else 0), 640, 1),
            nn.GELU(),
            stage(640, embed_dim, 1),
        )
        self.pos = nn.Parameter(torch.randn(1, 50, embed_dim) * 0.02)
        self.encoder = nn.Sequential(
            *(Block(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(vit_depth)),
            nn.LayerNorm(embed_dim),
        )
        self.head = nn.Linear(embed_dim, 1, bias=False)

    def forward(self, x, feat_map):
        features = self.rgb_head(feat_map)
        if self.noise is not None:
            features = torch.cat((features, self.noise(x)), dim=1)
        fused = self.fuse(features)
        patches = fused.flatten(2).transpose(1, 2)
        sequence = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), patches), 1)
        tokens = self.encoder(sequence + self.pos)
        cls = tokens[:, 0]
        return self.head(cls), tokens[:, 1:], cls



def count_parameters(model: nn.Module) -> dict:
    """Module.parameters deduplicates shared parameters and excludes buffers."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return dict(total=total, trainable=trainable, frozen=total - trainable,
                total_millions=total / 1_000_000)


def parameter_breakdown(model: CompactMEViT) -> dict[str, int]:
    tail = model.tail
    groups = dict(backbone=model.rgb, rgb_head=tail.rgb_head, noise=tail.noise,
                  fusion=tail.fuse, encoder=tail.encoder, head=tail.head)
    counts = {name: count_parameters(module)["total"] if module is not None else 0
              for name, module in groups.items()}
    return dict(**counts, cls_token=tail.cls_token.numel(), pos=tail.pos.numel())
