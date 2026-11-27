"""Efficient Channel Attention (ECA-Net, CVPR 2020)."""

import torch
import torch.nn as nn

from ultralytics.nn.modules.block import C2f


class ECA(nn.Module):
    """Apply lightweight local cross-channel attention without channel reduction."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("ECA kernel_size must be odd")
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.pool(x).squeeze(-1).transpose(-1, -2)
        weights = self.gate(self.conv(weights)).transpose(-1, -2).unsqueeze(-1)
        return x * weights


class C2f_ECA(C2f):
    """C2f followed by ECA while retaining the original C2f parameter names."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5, kernel_size=3):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.eca = ECA(c2, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.eca(super().forward(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        return self.eca(super().forward_split(x))
