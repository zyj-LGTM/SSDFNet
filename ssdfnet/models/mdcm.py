# -*- coding: utf-8 -*-
"""SSDFNet model component. Legacy NRDM identifiers refer to the manuscript ASDM."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import norm_after_global_pool


class MultiScaleDifferenceContextModule(nn.Module):
    """5-branch parallel dilated-conv receptive-field pyramid with residual gating."""

    def __init__(self, channels: int, dilations: tuple[int, ...] = (1, 2, 4, 8)):
        super().__init__()
        if channels % len(dilations) != 0:
            raise ValueError(f"channels ({channels}) must be divisible by len(dilations) ({len(dilations)})")
        b_ch = channels // len(dilations)

        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, b_ch, 3, padding=d, dilation=d, bias=False),
                    nn.BatchNorm2d(b_ch),
                    nn.ReLU(True),
                )
                for d in dilations
            ]
        )
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, b_ch, 1, bias=False),
            norm_after_global_pool(b_ch),  # safe for batch=1 AND small b_ch at 1x1 spatial
            nn.ReLU(True),
        )

        total_ch = b_ch * (len(dilations) + 1)
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(total_ch, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        # Start with a zero contribution from the context branches.
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        feats = [branch(x) for branch in self.branches]
        fg = F.interpolate(self.global_branch(x), size=(h, w), mode="nearest")
        feats.append(fg)
        out = self.fusion_conv(torch.cat(feats, dim=1))
        return F.relu(x + self.gamma * out, inplace=True)
