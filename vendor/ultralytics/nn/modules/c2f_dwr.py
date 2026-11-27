"""C2f with lightweight dilation-wise residual inner blocks."""
import torch
import torch.nn as nn

from .block import C2f
from .conv import Conv


class DWRBlock(nn.Module):
    """Extract region features, then filter channel groups at dilation 1/3/5."""

    def __init__(self, channels: int):
        super().__init__()
        if channels < 4:
            raise ValueError("DWRBlock requires at least four channels")
        widths = (channels // 2, channels // 4, channels - channels // 2 - channels // 4)
        self.region = Conv(channels, channels, 3)
        self.widths = widths
        self.branches = nn.ModuleList(
            Conv(width, width, 3, g=width, d=rate)
            for width, rate in zip(widths, (1, 3, 5))
        )
        self.fuse = Conv(channels, channels, 1, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = self.region(x).split(self.widths, dim=1)
        y = self.fuse(torch.cat([branch(part) for branch, part in zip(self.branches, parts)], dim=1))
        return x + y


class C2f_DWR(C2f):
    """Keep C2f topology and replace its inner bottlenecks with DWR blocks."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        if g != 1:
            raise ValueError("C2f_DWR currently supports g=1 only")
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(DWRBlock(self.c) for _ in range(n))
