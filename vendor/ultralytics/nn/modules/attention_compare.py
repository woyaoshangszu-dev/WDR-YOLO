"""Output attention wrappers used for a controlled ECA/SE/CBAM comparison."""
import torch
import torch.nn as nn

from .block import C2f
from .wtconv_residual import C2f_WTConvResidual


class ECAOutput(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        weight = self.conv(self.pool(x).squeeze(-1).transpose(1, 2))
        return x * weight.transpose(1, 2).unsqueeze(-1).sigmoid()


class SEOutput(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.pool(x))


class CBAMOutput(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        channel = (self.channel_mlp(x.mean((2, 3), keepdim=True)) +
                   self.channel_mlp(x.amax((2, 3), keepdim=True))).sigmoid()
        y = x * channel
        spatial = self.spatial(torch.cat((y.mean(1, keepdim=True), y.amax(1, keepdim=True)), 1)).sigmoid()
        return y * spatial


class _C2fOutputAttention(C2f):
    attention_cls = None

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, reduction=16):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.attention = self._make_attention(c2, reduction)

    def _make_attention(self, channels, reduction):
        return self.attention_cls(channels, reduction)

    def forward(self, x):
        return self.attention(super().forward(x))

    def forward_split(self, x):
        return self.attention(super().forward_split(x))


class C2f_ECACompare(_C2fOutputAttention):
    attention_cls = ECAOutput

    def _make_attention(self, channels, reduction):
        return ECAOutput(channels, kernel_size=3)


class C2f_SECompare(_C2fOutputAttention):
    attention_cls = SEOutput


class C2f_CBAMCompare(_C2fOutputAttention):
    attention_cls = CBAMOutput


class _WTConvOutputAttention(C2f_WTConvResidual):
    attention_cls = None

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, reduction=16):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.attention = self._make_attention(c2, reduction)

    def _make_attention(self, channels, reduction):
        return self.attention_cls(channels, reduction)

    def forward(self, x):
        return self.attention(super().forward(x))

    def forward_split(self, x):
        return self.attention(super().forward_split(x))


class C2f_WTConvECA(_WTConvOutputAttention):
    attention_cls = ECAOutput

    def _make_attention(self, channels, reduction):
        return ECAOutput(channels, kernel_size=3)


class C2f_WTConvSE(_WTConvOutputAttention):
    attention_cls = SEOutput


class C2f_WTConvCBAM(_WTConvOutputAttention):
    attention_cls = CBAMOutput
