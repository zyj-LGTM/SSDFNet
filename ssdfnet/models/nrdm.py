# -*- coding: utf-8 -*-
"""SSDFNet model component. Legacy NRDM identifiers refer to the manuscript ASDM."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def group_norm_for(channels: int) -> nn.GroupNorm:
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


class SpatialGradient(nn.Module):
    """Per-band Sobel gradient magnitude (fixed, non-learnable, depthwise)."""

    def __init__(self, channels: int):
        super().__init__()
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(x, self.sobel_x, padding=1, groups=self.channels)
        gy = F.conv2d(x, self.sobel_y, padding=1, groups=self.channels)
        return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)


class NoiseRobustDifferenceModule(nn.Module):
    """NRDM: produces a single, denoised per-band bi-temporal difference.

    Inputs are normalized reflectance tensors in [0, 1].

    Statistical cues:
      d_signed = pre - post                              (keeps direction)
      d_abs    = |pre - post|                             (raw magnitude)
      d_rel    = d_abs / (|pre| + |post| + eps)            (gain-normalized)
      d_local  = |avg_k(pre) - avg_k(post)|                (local-context change)
      d_noise  = |d_abs - d_local|                         (isolated/speckle proxy)
      spatial_grad = Sobel(d_signed)                       (edge sharpness)

    Optional fire-related cues:
      nir_drop, red_rise, ndvi_drop  (only if `nir_idx`/`red_idx` are given
      and the module has >= max(nir_idx, red_idx)+1 bands)

    The confidence gate draws on ASDA++ and NAFD. It blends d_abs with
    d_local before adding a bounded residual.
    """

    def __init__(
        self,
        bands: int = 4,
        hidden: int = 32,
        local_kernel: int = 5,
        nir_idx: int | None = 3,
        red_idx: int | None = 0,
        eps: float = 1e-4,
    ):
        super().__init__()
        if local_kernel % 2 == 0:
            raise ValueError("local_kernel must be odd")
        self.bands = int(bands)
        self.local_kernel = int(local_kernel)
        self.eps = float(eps)
        self.nir_idx = nir_idx if (nir_idx is not None and nir_idx < bands) else None
        self.red_idx = red_idx if (red_idx is not None and red_idx < bands) else None
        self.use_physics_prior = self.nir_idx is not None and self.red_idx is not None

        self.spatial_grad = SpatialGradient(self.bands)

        # cue channel count: d_abs + d_signed + d_rel + d_local + d_noise + spatial_grad
        cue_ch = self.bands * 6
        if self.use_physics_prior:
            cue_ch += 3  # nir_drop, red_rise, ndvi_drop (single-channel each)

        self.gate = nn.Sequential(
            nn.Conv2d(cue_ch, hidden, 3, padding=1, bias=False),
            group_norm_for(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            group_norm_for(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, self.bands, 1, bias=True),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(cue_ch, hidden, 3, padding=1, bias=False),
            group_norm_for(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=max(hidden // 8, 1), bias=False),
            group_norm_for(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, self.bands, 1, bias=True),
        )
        # Learnable, conservatively-initialized strength for the residual term.
        self.refine_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def _physics_cues(self, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        nir_pre, nir_post = pre[:, self.nir_idx : self.nir_idx + 1], post[:, self.nir_idx : self.nir_idx + 1]
        red_pre, red_post = pre[:, self.red_idx : self.red_idx + 1], post[:, self.red_idx : self.red_idx + 1]
        eps = 1e-6
        nir_drop = torch.clamp(F.relu(nir_pre - nir_post), 0.0, 1.0)
        red_rise = torch.clamp(F.relu(red_post - red_pre), 0.0, 1.0)
        ndvi_pre = (nir_pre - red_pre) / (nir_pre + red_pre + eps)
        ndvi_post = (nir_post - red_post) / (nir_post + red_post + eps)
        ndvi_drop = torch.clamp(F.relu(ndvi_pre - ndvi_post), 0.0, 1.0)
        return torch.cat([nir_drop, red_rise, ndvi_drop], dim=1)

    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          robust_diff: [B, bands, H, W] denoised per-band difference in [0, 1]
          confidence:  [B, bands, H, W] learned trust gate in [0, 1]
                       (high -> keep sharp d_abs; low -> lean on d_local)
        """
        if pre.shape != post.shape:
            raise ValueError(f"pre/post shape mismatch: {pre.shape} vs {post.shape}")
        if pre.shape[1] != self.bands:
            raise ValueError(f"Expected {self.bands} bands, got {pre.shape[1]}")

        d_signed = pre - post
        d_abs = torch.abs(d_signed)
        d_rel = d_abs / (torch.abs(pre) + torch.abs(post) + self.eps)
        pad = self.local_kernel // 2
        pre_local = F.avg_pool2d(pre, self.local_kernel, stride=1, padding=pad)
        post_local = F.avg_pool2d(post, self.local_kernel, stride=1, padding=pad)
        d_local = torch.abs(pre_local - post_local)
        d_noise = torch.abs(d_abs - d_local)
        grad = self.spatial_grad(d_signed)

        cue_parts = [d_abs, d_signed, d_rel, d_local, d_noise, grad]
        if self.use_physics_prior:
            cue_parts.append(self._physics_cues(pre, post))
        cue = torch.cat(cue_parts, dim=1)

        conf = self.gate(cue)
        refined = torch.tanh(self.refine(cue))

        robust = conf * d_abs + (1.0 - conf) * d_local
        robust = robust + torch.tanh(self.refine_scale) * refined
        robust = robust.clamp(0.0, 1.0)
        return robust, conf
