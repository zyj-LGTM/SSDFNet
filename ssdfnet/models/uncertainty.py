# -*- coding: utf-8 -*-
"""SSDFNet model component. Legacy NRDM identifiers refer to the manuscript ASDM."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import group_norm_for_channels


class UncertaintyHead(nn.Module):
    def __init__(self, decoder_channels: int, num_scales: int = 4, bands: int = 4, hidden: int | None = None, log_var_range: float = 4.0):
        super().__init__()
        self.num_scales = int(num_scales)
        self.bands = int(bands)
        self.log_var_range = float(log_var_range)
        in_ch = decoder_channels + self.num_scales + self.bands
        hidden = hidden or max(decoder_channels // 2, 16)

        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1, bias=False),
            group_norm_for_channels(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            group_norm_for_channels(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1, bias=True),
        )

    def forward(
        self,
        decoder_feat: torch.Tensor,
        disagreement_maps: list[torch.Tensor],
        confidence: torch.Tensor | None,
    ) -> torch.Tensor:
        """Returns a bounded log-loss scale map [B, 1, H, W] (log_var_range caps |value|)."""
        size = decoder_feat.shape[-2:]
        aligned = [F.interpolate(d, size=size, mode="bilinear", align_corners=False) for d in disagreement_maps]
        if len(aligned) != self.num_scales:
            raise ValueError(f"Expected {self.num_scales} disagreement maps, got {len(aligned)}")

        if confidence is not None:
            conf_aligned = F.interpolate(confidence, size=size, mode="bilinear", align_corners=False)
        else:
            conf_aligned = torch.zeros(decoder_feat.size(0), self.bands, *size, device=decoder_feat.device, dtype=decoder_feat.dtype)

        x = torch.cat([decoder_feat, *aligned, conf_aligned], dim=1)
        raw = self.net(x)
        # Bounded output: keeps exp(-log_var) numerically stable in the loss
        # (see losses/hybrid_loss.py) without needing a hard clamp (which
        # would zero the gradient outside the clamped range).
        return torch.tanh(raw) * self.log_var_range
