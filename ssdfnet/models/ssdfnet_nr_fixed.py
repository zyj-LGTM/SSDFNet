# -*- coding: utf-8 -*-
"""SSDFNet model component. Legacy NRDM identifiers refer to the manuscript ASDM."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import ASPP, MultiPatchMRM
from .nrdm import NoiseRobustDifferenceModule
from .mdcm import MultiScaleDifferenceContextModule
from .fusion import build_fusion
from .uncertainty import UncertaintyHead


class DiffStem(nn.Module):
    """Lifts the (denoised) per-band difference to `base_channels` at full resolution."""

    def __init__(self, bands: int, base_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(bands, base_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SpectralDiffEncoder(nn.Module):
    """Four-scale encoder over an already-`base_channels`-wide difference feature."""

    def __init__(self, base_channels: int = 64):
        super().__init__()
        self.stage1 = self._block(base_channels, base_channels)
        self.stage2 = self._block(base_channels, base_channels * 2)
        self.stage3 = self._block(base_channels * 2, base_channels * 4)
        self.stage4 = self._block(base_channels * 4, base_channels * 8)
        self.pool = nn.MaxPool2d(2)

    @staticmethod
    def _block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, feat0: torch.Tensor):
        f1 = self.stage1(feat0)
        f2 = self.stage2(self.pool(f1))
        f3 = self.stage3(self.pool(f2))
        f4 = self.stage4(self.pool(f3))
        return f1, f2, f3, f4


class SSDFNetNRFixed(nn.Module):
    """SSDFNet for burned-area mapping from paired RGB+NIR images."""

    def __init__(
        self,
        in_channels: int = 8,
        out_channels: int = 1,
        patch_divisions: int = 2,
        base_channels: int = 64,
        nir_idx: int | None = 3,
        red_idx: int | None = 0,
        fusion_mode: str = "hcgf",
        use_nrdm: bool = True,
        use_mdcm: bool = True,
        use_boundary_head: bool = True,
        use_uncertainty: bool = True,
        use_deep_supervision: bool = True,
    ):
        super().__init__()
        if in_channels % 2 != 0:
            raise ValueError("in_channels must be even (stacked pre+post bands)")
        self.bands_per_time = in_channels // 2
        self.fusion_mode = fusion_mode
        self.use_nrdm = bool(use_nrdm)
        self.use_mdcm = bool(use_mdcm)
        self.use_boundary_head = bool(use_boundary_head)
        self.use_uncertainty = bool(use_uncertainty)
        self.use_deep_supervision = bool(use_deep_supervision)

        channels = (base_channels, base_channels * 2, base_channels * 4, base_channels * 8)

        # --- Semantic (bi-temporal) stream ---
        self.encoder1 = MultiPatchMRM(in_channels, channels[0], patch_divisions)
        self.encoder2 = MultiPatchMRM(channels[0], channels[1], patch_divisions)
        self.encoder3 = MultiPatchMRM(channels[1], channels[2], patch_divisions)
        self.encoder4 = MultiPatchMRM(channels[2], channels[3], patch_divisions)

        # --- Difference stream ---
        if self.use_nrdm:
            self.nrdm = NoiseRobustDifferenceModule(bands=self.bands_per_time, nir_idx=nir_idx, red_idx=red_idx)
        else:
            self.nrdm = None  # ablation: fall back to plain |pre - post|
        self.diff_stem = DiffStem(self.bands_per_time, base_channels)
        self.mdcm = MultiScaleDifferenceContextModule(base_channels) if self.use_mdcm else None
        self.spectral_encoder = SpectralDiffEncoder(base_channels)

        # --- Hierarchical multi-scale fusion ---
        self.fusion4 = build_fusion(fusion_mode, channels[3])
        self.fusion3 = build_fusion(fusion_mode, channels[2])
        self.fusion2 = build_fusion(fusion_mode, channels[1])
        self.fusion1 = build_fusion(fusion_mode, channels[0])
        # Top-down 1x1 adapters so coarse fused context matches the next-finer
        # scale's channel count before being passed down as `coarse_context`.
        self.ctx43 = nn.Conv2d(channels[3], channels[2], 1, bias=False)
        self.ctx32 = nn.Conv2d(channels[2], channels[1], 1, bias=False)
        self.ctx21 = nn.Conv2d(channels[1], channels[0], 1, bias=False)

        # --- Deep global context + decoder ---
        self.bottleneck = ASPP(channels[3], channels[3])
        self.up3 = nn.ConvTranspose2d(channels[3], channels[2], 2, 2)
        self.decoder3 = MultiPatchMRM(channels[2] * 2, channels[2], patch_divisions)
        self.up2 = nn.ConvTranspose2d(channels[2], channels[1], 2, 2)
        self.decoder2 = MultiPatchMRM(channels[1] * 2, channels[1], patch_divisions)
        self.up1 = nn.ConvTranspose2d(channels[1], channels[0], 2, 2)
        self.decoder1 = MultiPatchMRM(channels[0] * 2, channels[0], patch_divisions)
        self.final = nn.Conv2d(channels[0], out_channels, 1)

        if self.use_deep_supervision:
            self.aux_head3 = nn.Conv2d(channels[2], out_channels, 1)  # 1/4 resolution
            self.aux_head2 = nn.Conv2d(channels[1], out_channels, 1)  # 1/2 resolution
        else:
            self.aux_head3 = None
            self.aux_head2 = None

        if self.use_boundary_head:
            self.boundary_head = nn.Sequential(
                nn.Conv2d(channels[0], 16, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 1, kernel_size=1, bias=True),
            )
        else:
            self.boundary_head = None

        if self.use_uncertainty:
            self.uncertainty_head = UncertaintyHead(decoder_channels=channels[0], num_scales=4, bands=self.bands_per_time)
        else:
            self.uncertainty_head = None

    def _difference_features(self, x: torch.Tensor):
        bands = self.bands_per_time
        pre, post = x[:, :bands], x[:, bands:]
        if self.use_nrdm:
            robust_diff, confidence = self.nrdm(pre, post)
        else:
            robust_diff = torch.abs(pre - post)
            confidence = None
        feat0 = self.diff_stem(robust_diff)
        if self.use_mdcm:
            feat0 = self.mdcm(feat0)
        sp1, sp2, sp3, sp4 = self.spectral_encoder(feat0)
        return (sp1, sp2, sp3, sp4), confidence, robust_diff

    def _shared_forward(self, x: torch.Tensor):
        (sp1, sp2, sp3, sp4), confidence, robust_diff = self._difference_features(x)

        s1 = self.encoder1(x)
        s2 = self.encoder2(F.max_pool2d(s1, 2))
        s3 = self.encoder3(F.max_pool2d(s2, 2))
        s4 = self.encoder4(F.max_pool2d(s3, 2))

        f4, dis4 = self.fusion4(s4, sp4, None)
        c3 = F.interpolate(self.ctx43(f4), size=s3.shape[-2:], mode="bilinear", align_corners=False)
        f3, dis3 = self.fusion3(s3, sp3, c3)
        c2 = F.interpolate(self.ctx32(f3), size=s2.shape[-2:], mode="bilinear", align_corners=False)
        f2, dis2 = self.fusion2(s2, sp2, c2)
        c1 = F.interpolate(self.ctx21(f2), size=s1.shape[-2:], mode="bilinear", align_corners=False)
        f1, dis1 = self.fusion1(s1, sp1, c1)

        bottleneck = self.bottleneck(F.max_pool2d(f4, 2))
        d3 = self.decoder3(
            torch.cat([F.interpolate(self.up3(bottleneck), size=f3.shape[-2:], mode="bilinear", align_corners=False), f3], dim=1)
        )
        d2 = self.decoder2(
            torch.cat([F.interpolate(self.up2(d3), size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1)
        )
        d1 = self.decoder1(
            torch.cat([F.interpolate(self.up1(d2), size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], dim=1)
        )
        logits = self.final(d1)
        disagreements = [dis1, dis2, dis3, dis4]
        return logits, d1, d2, d3, confidence, robust_diff, disagreements

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward pass for validation and full-scene inference."""
        logits, _, _, _, _, _, _ = self._shared_forward(x)
        return logits

    def forward_train(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Extended forward pass exposing auxiliary tensors needed by the loss."""
        logits, d1, d2, d3, confidence, robust_diff, disagreements = self._shared_forward(x)
        aux_dict: dict = {"robust_diff": robust_diff}
        if confidence is not None:
            aux_dict["confidence"] = confidence
        if self.boundary_head is not None:
            aux_dict["edge_logits"] = self.boundary_head(d1)
        if self.uncertainty_head is not None:
            aux_dict["log_var"] = self.uncertainty_head(d1, disagreements, confidence)
        if self.use_deep_supervision:
            aux_dict["deep_supervision"] = {"d3": self.aux_head3(d3), "d2": self.aux_head2(d2)}
        return logits, aux_dict
