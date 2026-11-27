"""Ordinary depthwise residual controls for the paper (no wavelet transform)."""
import torch
from torch import nn
from .block import C2f


class C2f_DWResidual(C2f):
    """One 3x3 depthwise branch, with the same outer alpha initialization as WT."""
    branches = 1

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.dw_controls = nn.ModuleList([
            nn.Conv2d(c2, c2, 3, padding=1, groups=c2, bias=True)
            for _ in range(self.branches)
        ])
        self.dw_scales = nn.ParameterList([
            nn.Parameter(torch.full((1, c2, 1, 1), 1.0 if i == 0 else 0.1))
            for i in range(self.branches)
        ])
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def enhance(self, y):
        return y + self.alpha * sum(conv(y) * scale for conv, scale in zip(self.dw_controls, self.dw_scales))

    def forward(self, x):
        return self.enhance(super().forward(x))

    def forward_split(self, x):
        return self.enhance(super().forward_split(x))


class C2f_DWMatchedResidual(C2f_DWResidual):
    """Five ordinary parallel DW paths: exactly matches WT trainable parameter count.

    WT has C-channel base + 4C-channel subband convolutions/scales. Five C-channel
    paths have the same 55*C + 1 extra parameters (3x3 kernels, bias, scales, alpha).
    This is parameter-matched, NOT FLOPs/receptive-field matched: all paths run at
    full resolution and their sum is still a linear spatial convolution.
    """
    branches = 5
