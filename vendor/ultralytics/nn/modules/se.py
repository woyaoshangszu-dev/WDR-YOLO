# Squeeze-and-Excitation (SE), CVPR 2018
# https://arxiv.org/abs/1709.01507
import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv


class SE(nn.Module):
    """Channel attention: global avg-pool -> FC reduce -> FC expand -> sigmoid."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        c_ = max(channels // reduction, 8)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, c_, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c_, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        w = self.fc(self.avgpool(x).view(b, c)).view(b, c, 1, 1)
        return x * w


class Bottleneck_SE(nn.Module):
    """Standard bottleneck with SE attention applied on the fused feature."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5, reduction=16):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.att = SE(c2, reduction)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        y = self.att(y)
        return x + y if self.add else y


class C2f_SE(nn.Module):
    """CSP bottleneck with Squeeze-and-Excitation attention."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, reduction=16):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            Bottleneck_SE(self.c, self.c, shortcut, g, k=(3, 3), e=1.0, reduction=reduction) for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
