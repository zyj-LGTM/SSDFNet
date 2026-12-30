# -*- coding: utf-8 -*-
"""SSDFNet model component. Legacy NRDM identifiers refer to the manuscript ASDM."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _align(source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if source.shape[-2:] != reference.shape[-2:]:
        source = F.interpolate(source, size=reference.shape[-2:], mode="bilinear", align_corners=False)
    return source


class HierarchicalContextGuidedFusion(nn.Module):
    """HCGF (default fusion mode): hierarchical, coarse-to-fine, context-guided fusion.

    Coarse-scale fused context (from scale k+1, already upsampled by the
    caller) acts as a top-down prior at scale k. Semantic/spectral disagreement
    (measured by normalized-feature L1 distance) drives a spatial gate; a
    separate channel gate is derived from global pooled statistics. The
    spectral feature is gated (not simply concatenated) before being added
    back onto the semantic feature, followed by a residual depthwise-separable
    refinement. All contributions are scaled by learnable, sigmoid-bounded
    scalars initialized small, so training starts close to "semantic-only"
    and gradually learns how much to trust the spectral/coarse-context terms.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.channels = int(channels)
        hidden = max(channels // 8, 16)

        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels * 3, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, 1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
            nn.Sigmoid(),
        )
        self.context_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.spectral_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.context_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.refine_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def forward(
        self,
        semantic: torch.Tensor,
        spectral: torch.Tensor,
        coarse_context: torch.Tensor | None = None,
    ):
        spectral = _align(spectral, semantic)
        if spectral.shape[1] != self.channels or semantic.shape[1] != self.channels:
            raise ValueError("HCGF expects semantic/spectral channels to match the configured channels")

        sem_n = F.normalize(semantic, dim=1, eps=1e-6)
        spc_n = F.normalize(spectral, dim=1, eps=1e-6)
        disagreement = torch.abs(sem_n - spc_n)
        disagreement_map = disagreement.mean(dim=1, keepdim=True)  # [B,1,H,W], reused below AND exposed to caller
        s_gate = self.spatial_gate(torch.cat([semantic, spectral, disagreement], dim=1))
        c_gate = self.channel_gate(torch.cat([semantic, spectral], dim=1))
        spc_filtered = spectral * s_gate * c_gate

        base = semantic + torch.sigmoid(self.spectral_scale) * spc_filtered
        if coarse_context is not None:
            ctx = _align(coarse_context, semantic)
            if ctx.shape[1] != self.channels:
                raise ValueError(f"HCGF coarse context has {ctx.shape[1]} channels, expected {self.channels}")
            ctx = ctx * self.context_gate(ctx)
            base = base + torch.sigmoid(self.context_scale) * ctx

        refined = self.refine(base)
        fused = base + torch.sigmoid(self.refine_scale) * refined
        return fused, disagreement_map


def build_fusion(mode: str, channels: int) -> nn.Module:
    if mode != "hcgf":
        raise ValueError("SSDFNet uses hierarchical context-guided fusion (hcgf).")
    return HierarchicalContextGuidedFusion(channels)
