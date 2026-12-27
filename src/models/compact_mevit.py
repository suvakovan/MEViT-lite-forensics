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

    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 1536))
        self.drop = nn.Dropout(0.1)
        self.project = nn.Sequential(nn.Linear(512, 512), nn.Dropout(0.1))
        self.mlp = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 2048),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(2048, 512),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        q, k, v = self.qkv(x).reshape(-1, 50, 3, 8, 64).permute(2, 0, 3, 1, 4).unbind()
        attention = (q @ k.transpose(-2, -1) / 8).softmax(-1)
        mixed = (self.drop(attention) @ v).transpose(1, 2).reshape(-1, 50, 512)
        x = x + self.project(mixed)
        return x + self.mlp(x)


class CompactMEViT(nn.Module):
    """Input float RGB [B,3,224,224] in [0,1]. Outputs fake logits and final block maps in evaluation mode."""

    def __init__(self, backbone="efficientnet_b4", pretrained=False):
        super().__init__()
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
        self.tail = ClassificationTail(self.rgb)

    def forward(self, x):
        net = self.rgb
        stem = net.bn1(net.conv_stem((x - self.mean) / self.std))
        feat_map = net.blocks(stem)
        logit, patches, cls = self.tail(x, feat_map)
        if self.training:
            return logit, patches, cls
        return logit, feat_map


class ClassificationTail(nn.Module):
    """Everything downstream of the final EfficientNet block, including the parallel SRM branch."""

    def __init__(self, rgb):
        super().__init__()
        self.rgb_head = nn.Sequential(rgb.conv_head, rgb.bn2)
        # Transfer ownership so pretrained parameters are registered exactly once.
        rgb.conv_head = nn.Identity()
        rgb.bn2 = nn.Identity()
        self.cls_token = nn.Parameter(torch.randn(1, 1, 512) * 0.02)
        self.noise = nn.Sequential(
            SRMLayer(),
            stage(3, 32, 2),
            stage(32, 64, 2),
            stage(64, 128, 2),
            nn.AvgPool2d(4),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(rgb.num_features + 128, 640, 1),
            nn.GELU(),
            stage(640, 512, 1),
        )
        self.pos = nn.Parameter(torch.randn(1, 50, 512) * 0.02)
        self.encoder = nn.Sequential(*(Block() for _ in range(6)), nn.LayerNorm(512))
        self.head = nn.Linear(512, 1, bias=False)

    def forward(self, x, feat_map):
        fused = self.fuse(torch.cat((self.rgb_head(feat_map), self.noise(x)), dim=1))
        patches = fused.flatten(2).transpose(1, 2)
        sequence = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), patches), 1)
        tokens = self.encoder(sequence + self.pos)
        cls = tokens[:, 0]
        return self.head(cls), tokens[:, 1:], cls
