import torch
from torch import nn
from torch.nn import functional as F


class SRMLayer(nn.Module):
    """Fixed high-pass filters on the channel mean in 8-bit intensity units."""

    def __init__(self):
        super().__init__()
        kernels = torch.tensor(
            [
                [
                    [0, 0, 0, 0, 0],
                    [0, -1, 2, -1, 0],
                    [0, 2, -4, 2, 0],
                    [0, -1, 2, -1, 0],
                    [0, 0, 0, 0, 0],
                ],
                [
                    [-1, 2, -2, 2, -1],
                    [2, -6, 8, -6, 2],
                    [-2, 8, -12, 8, -2],
                    [2, -6, 8, -6, 2],
                    [-1, 2, -2, 2, -1],
                ],
                [
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 1, -2, 1, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                ],
            ],
            dtype=torch.float32,
        )
        self.register_buffer(
            "filters", kernels[:, None] / torch.tensor([4, 12, 2])[:, None, None, None]
        )
        self.clip = nn.Hardtanh(-3, 3)

    def forward(self, rgb):
        # Low precision can turn a constant field into a spurious residual.
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            gray = rgb.float().mean(1, keepdim=True) * 255.0
            padded = F.pad(gray, (2,) * 4, mode="reflect")
            return self.clip(F.conv2d(padded, self.filters))


SRMFilterLayer = SRMLayer
