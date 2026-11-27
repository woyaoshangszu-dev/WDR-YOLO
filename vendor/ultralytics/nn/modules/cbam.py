# Convolutional Block Attention Module (CBAM), ECCV 2018
# https://arxiv.org/abs/1807.06521
import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv


class ChannelAtt(nn.Module):
    """CBAM channel attention: shared MLP on avg+max pooled features."""

    def __init__(self, c1, reduction=16):
        super().__init__()
        c_ = max(c1 // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(c1, c_, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_, c1, 1, bias=False),
        )

    def forward(self, x):
        avg = self.mlp(x.mean((2, 3), keepdim=True))
        mx = self.mlp(x.amax((2, 3), keepdim=True))
        return (avg + mx).sigmoid()


class SpatialAtt(nn.Module):
    """CBAM spatial attention: 7x7 conv on avg+max channel statistics."""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg = x.mean(1, keepdim=True)
        mx = x.amax(1, keepdim=True)
        return self.conv(torch.cat([avg, mx], 1)).sigmoid()


class CBAM(nn.Module):
    """CBAM: channel attention then spatial attention."""

    def __init__(self, c1, reduction=16, kernel_size=7):
        super().__init__()
        self.channel = ChannelAtt(c1, reduction)
        self.spatial = SpatialAtt(kernel_size)

    def forward(self, x):
        return self.spatial(x * self.channel(x))


class Bottleneck_CBAM(nn.Module):
    """Standard bottleneck with CBAM attention applied on the fused feature."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5, reduction=16):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.att = CBAM(c2, reduction)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        y = self.att(y)
        return x + y if self.add else y


class C2f_CBAM(nn.Module):
    """CSP bottleneck with CBAM attention."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, reduction=16):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            Bottleneck_CBAM(self.c, self.c, shortcut, g, k=(3, 3), e=1.0, reduction=reduction) for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
