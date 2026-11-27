"""One-level Haar wavelet depthwise convolution and a residual C2f extension."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.block import C2f


class HaarWTConv2d(nn.Module):
    """Depthwise spatial and one-level Haar frequency paths, with fixed wavelet filters."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd")
        lo = torch.tensor([1.0, 1.0]) / 2**0.5
        hi = torch.tensor([1.0, -1.0]) / 2**0.5
        filters = torch.stack([torch.outer(a, b) for a in (lo, hi) for b in (lo, hi)])
        # Grouped convolution orders four frequency bands per input channel.
        self.register_buffer("filters", filters[:, None].repeat(channels, 1, 1, 1))
        self.base = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size // 2, groups=channels)
        self.wavelet = nn.Conv2d(
            4 * channels, 4 * channels, kernel_size, padding=kernel_size // 2, groups=4 * channels
        )
        self.base_scale = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.wavelet_scale = nn.Parameter(torch.ones(1, 4 * channels, 1, 1) * 0.1)
        self.channels = channels


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        padded = F.pad(x, (0, width % 2, 0, height % 2))
        bands = F.conv2d(padded, self.filters, stride=2, groups=self.channels)
        bands = self.wavelet(bands) * self.wavelet_scale
        reconstructed = F.conv_transpose2d(bands, self.filters, stride=2, groups=self.channels)
        return self.base(x) * self.base_scale + reconstructed[..., :height, :width]


class C2f_WTConvResidual(C2f):
    """Keep the original C2f path and enhance its output with a gated Haar WTConv branch."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.wt = HaarWTConv2d(c2)
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = super().forward(x)
        return y + self.alpha * self.wt(y)

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        y = super().forward_split(x)
        return y + self.alpha * self.wt(y)


class HaarWTConv2dMultiLevel(nn.Module):
    """Multilevel version of HaarWTConv2d, recursively decomposing the LL band."""

    def __init__(self, channels: int, levels: int, kernel_size: int = 3):
        super().__init__()
        if levels < 2:
            raise ValueError("Use HaarWTConv2d for a single level")
        lo = torch.tensor([1.0, 1.0]) / 2**0.5
        hi = torch.tensor([1.0, -1.0]) / 2**0.5
        filters = torch.stack([torch.outer(a, b) for a in (lo, hi) for b in (lo, hi)])
        self.register_buffer("filters", filters[:, None].repeat(channels, 1, 1, 1))
        self.base = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size // 2, groups=channels)
        self.base_scale = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.wavelets = nn.ModuleList(
            nn.Conv2d(4 * channels, 4 * channels, kernel_size, padding=kernel_size // 2, groups=4 * channels)
            for _ in range(levels)
        )
        self.wavelet_scales = nn.ParameterList(
            nn.Parameter(torch.ones(1, 4 * channels, 1, 1) * 0.1) for _ in range(levels)
        )
        self.channels = channels
        self.subband_layout = "per_channel_LL_LH_HL_HH_v2"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Preserve the meaning of old serialized checkpoints for inspection.
        # New experiments use the corrected per-channel grouping below.
        if not hasattr(self, "subband_layout"):
            return self._forward_legacy(x)
        current = x
        processed = []
        sizes = []
        for conv, scale in zip(self.wavelets, self.wavelet_scales):
            height, width = current.shape[-2:]
            padded = F.pad(current, (0, width % 2, 0, height % 2))
            packed = F.conv2d(padded, self.filters, stride=2, groups=self.channels)
            batch, _, h, w = packed.shape
            bands = packed.reshape(batch, self.channels, 4, h, w)
            current = bands[:, :, 0, :, :]  # LL of every input channel, before convolution.
            processed.append((conv(packed) * scale).reshape(batch, self.channels, 4, h, w))
            sizes.append((height, width))
        reconstruction = None
        for bands, (height, width) in zip(reversed(processed), reversed(sizes)):
            low = bands[:, :, 0, :, :]
            if reconstruction is not None:
                low = low + reconstruction
            packed = torch.cat((low.unsqueeze(2), bands[:, :, 1:, :, :]), dim=2)
            batch, _, _, h, w = packed.shape
            reconstruction = F.conv_transpose2d(
                packed.reshape(batch, 4 * self.channels, h, w),
                self.filters, stride=2, groups=self.channels
            )[..., :height, :width]
        return self.base(x) * self.base_scale + reconstruction

    def _forward_legacy(self, x: torch.Tensor) -> torch.Tensor:
        """Legacy experimental layout; not suitable for wavelet-depth comparisons."""
        current = x
        processed = []
        sizes = []
        for conv, scale in zip(self.wavelets, self.wavelet_scales):
            height, width = current.shape[-2:]
            padded = F.pad(current, (0, width % 2, 0, height % 2))
            bands = F.conv2d(padded, self.filters, stride=2, groups=self.channels)
            processed.append(conv(bands) * scale)
            sizes.append((height, width))
            current = bands[:, : self.channels]  # Recursively decompose the unprocessed LL band.
        reconstruction = None
        for bands, (height, width) in zip(reversed(processed), reversed(sizes)):
            if reconstruction is not None:
                bands = torch.cat((bands[:, : self.channels] + reconstruction,
                                   bands[:, self.channels :]), dim=1)
            reconstruction = F.conv_transpose2d(
                bands, self.filters, stride=2, groups=self.channels
            )[..., :height, :width]
        return self.base(x) * self.base_scale + reconstruction


class C2f_WTConvResidual2(C2f_WTConvResidual):
    """Same C2f residual placement, replacing only one-level WTConv with two levels."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.wt = HaarWTConv2dMultiLevel(c2, levels=2)


class C2f_WTConvResidual3(C2f_WTConvResidual2):
    """Three-level Haar branch at the same C2f output location."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.wt = HaarWTConv2dMultiLevel(c2, levels=3)


class C2f_WTConvResidual4(C2f_WTConvResidual2):
    """Four-level Haar branch at the same C2f output location."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.wt = HaarWTConv2dMultiLevel(c2, levels=4)
