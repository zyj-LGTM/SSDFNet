# -*- coding: utf-8 -*-
"""SSDFNet model component. Legacy NRDM identifiers refer to the manuscript ASDM."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def group_norm_for_channels(channels: int) -> nn.GroupNorm:
    """General-purpose GroupNorm chooser for regular (spatial > 1) feature maps."""
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


# Backward-compatible alias (kept private-looking name used elsewhere in this file).
_make_group_norm = group_norm_for_channels


def norm_after_global_pool(channels: int) -> nn.Module:
    """Normalize pooled features across channels even for a single image."""
    if channels < 2:
        return nn.Identity()
    return nn.GroupNorm(1, channels)


class ASPP(nn.Module):
    """Atrous spatial pyramid pooling with a batch-size-safe global branch."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.branch_1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.branch_d6 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=6, dilation=6, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.branch_d12 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=12, dilation=12, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.global_norm = norm_after_global_pool(out_channels)
        self.global_relu = nn.ReLU(inplace=True)
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels * 4, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f0 = self.branch_1x1(x)
        f1 = self.branch_d6(x)
        f2 = self.branch_d12(x)
        fp = self.global_pool(x)
        fp = self.global_relu(self.global_norm(self.global_conv(fp)))
        fp = F.interpolate(fp, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([f0, f1, f2, fp], dim=1))


class RobustMorphConv(nn.Module):
    """Learnable morphological residual response based on dilation and erosion."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2
        self.tau = nn.Parameter(torch.full((channels,), 0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = F.pad(x, (self.padding, self.padding, self.padding, self.padding), mode="reflect")
        dilation = F.max_pool2d(xp, self.kernel_size, stride=1)
        erosion = -F.max_pool2d(-xp, self.kernel_size, stride=1)
        alpha = torch.sigmoid(self.tau).view(1, -1, 1, 1)
        return alpha * (dilation - erosion)


class MultiPatchMRM(nn.Module):
    """Multi-patch morphology residual module used by the encoder and decoder."""

    def __init__(self, in_channels: int, out_channels: int, patch_divisions: int = 2):
        super().__init__()
        if patch_divisions < 1:
            raise ValueError("patch_divisions must be >= 1")
        self.patch_divisions = int(patch_divisions)
        mid_channels = max(out_channels // 2, 1)
        self.pre = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.morph = RobustMorphConv(mid_channels)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid_channels, mid_channels, 1, bias=True),
            nn.Sigmoid(),
        )
        self.post = nn.Sequential(
            nn.Conv2d(mid_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, 1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )

    def _process_patch(self, patch: torch.Tensor) -> torch.Tensor:
        f = self.pre(patch)
        f = f + self.morph(f)
        return f * self.gate(f)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # torch.chunk keeps all pixels when H/W are not perfectly divisible.
        row_chunks = torch.chunk(x, self.patch_divisions, dim=2)
        processed_rows = []
        for row in row_chunks:
            col_chunks = torch.chunk(row, self.patch_divisions, dim=3)
            processed_rows.append(torch.cat([self._process_patch(p) for p in col_chunks], dim=3))
        out = torch.cat(processed_rows, dim=2)
        return self.post(out) + self.shortcut(x)
