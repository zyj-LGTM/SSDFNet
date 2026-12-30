# -*- coding: utf-8 -*-
"""Joint loss for SSDFNet."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(
    logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor | None = None, eps: float = 1e-6
) -> torch.Tensor:
    if valid_mask is not None:
        logits = torch.where(valid_mask.bool(), logits, torch.zeros_like(logits))
        targets = torch.where(valid_mask.bool(), targets, torch.zeros_like(targets))
    probs = torch.sigmoid(logits)
    if valid_mask is not None:
        probs = probs * valid_mask
        targets = targets * valid_mask
    probs_flat = probs.view(probs.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)
    intersection = (probs_flat * targets_flat).sum(dim=1)
    union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
    return (1.0 - (2.0 * intersection + eps) / (union + eps)).mean()


class SobelBoundaryLoss(nn.Module):
    """Measures L1 distance between predicted and ground-truth spatial boundaries.

    When valid_mask is provided, boundary loss is evaluated strictly on valid_interior
    (where the entire 3x3 neighborhood is valid) to prevent border artifacts and
    guarantee that modifying invalid pixels causes zero boundary loss change.
    """

    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ones_filter = torch.ones((1, 1, 3, 3), dtype=torch.float32)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)
        self.register_buffer("ones_filter", ones_filter)

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if valid_mask is not None:
            logits = torch.where(valid_mask.bool(), logits, torch.zeros_like(logits))
            targets = torch.where(valid_mask.bool(), targets, torch.zeros_like(targets))
        probs = torch.sigmoid(logits)
        sobel_x = self.sobel_x.to(device=logits.device, dtype=logits.dtype)
        sobel_y = self.sobel_y.to(device=logits.device, dtype=logits.dtype)
        px = F.conv2d(probs, sobel_x, padding=1)
        py = F.conv2d(probs, sobel_y, padding=1)
        p_edge = torch.sqrt(px ** 2 + py ** 2 + 1e-6)

        targets_f = targets.to(device=logits.device, dtype=logits.dtype)
        if valid_mask is not None:
            targets_f = targets_f * valid_mask

        tx = F.conv2d(targets_f, sobel_x, padding=1)
        ty = F.conv2d(targets_f, sobel_y, padding=1)
        t_edge = torch.sqrt(tx ** 2 + ty ** 2 + 1e-6)

        l1_diff = torch.abs(p_edge - t_edge)

        if valid_mask is not None:
            ones_f = self.ones_filter.to(device=valid_mask.device, dtype=valid_mask.dtype)
            valid_interior = (F.conv2d(valid_mask, ones_f, padding=1) >= 8.99).float()
            vi_sum = valid_interior.sum()
            if vi_sum > 0:
                return (l1_diff * valid_interior).sum() / vi_sum
            return 0.0 * logits.sum()

        return l1_diff.mean()


class HybridPaperLoss(nn.Module):
    """Unified loss: (auto/fixed pos_weight) BCE + Dice + Boundary + soft Physics."""

    def __init__(
        self,
        pos_weight_mode: str = "auto",
        pos_weight: float = 1.5,
        max_pos_weight: float = 3.0,
        dice_weight: float = 1.0,
        boundary_weight: float = 0.3,
        physics_weight: float = 0.15,
        edge_weight: float = 0.2,
        uncertainty_weight: float = 0.10,
        deep_supervision_weight: float = 0.4,
        bands_per_time: int = 4,
        nir_idx: int | None = 3,
        red_idx: int | None = 0,
    ):
        super().__init__()
        if pos_weight_mode not in ("auto", "fixed"):
            raise ValueError("pos_weight_mode must be 'auto' or 'fixed'")
        self.pos_weight_mode = pos_weight_mode
        self.max_pos_weight = float(max_pos_weight)
        self.dice_weight = dice_weight
        self.boundary_weight = boundary_weight
        self.physics_weight = physics_weight
        self.edge_weight = edge_weight
        self.uncertainty_weight = float(uncertainty_weight)
        self.deep_supervision_weight = float(deep_supervision_weight)
        self.bands_per_time = int(bands_per_time)
        self.nir_idx = nir_idx
        self.red_idx = red_idx

        self.register_buffer("fixed_pos_weight", torch.tensor([float(pos_weight)]))
        self.boundary_loss = SobelBoundaryLoss()

    def _bce(
        self, logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if valid_mask is not None:
            v_sum = valid_mask.sum()
            if v_sum == 0:
                return 0.0 * logits.sum()
            if self.pos_weight_mode == "fixed":
                pw = self.fixed_pos_weight.to(device=logits.device, dtype=logits.dtype)
            else:
                with torch.no_grad():
                    pos_frac = ((targets * valid_mask).sum() / (v_sum + 1e-6)).clamp(min=1e-3, max=0.999)
                    pw = ((1.0 - pos_frac) / pos_frac).clamp(max=self.max_pos_weight)
            bce_raw = F.binary_cross_entropy_with_logits(logits, targets * valid_mask, pos_weight=pw, reduction="none")
            return (bce_raw * valid_mask).sum() / (v_sum + 1e-6)

        if self.pos_weight_mode == "fixed":
            pw = self.fixed_pos_weight.to(device=logits.device, dtype=logits.dtype)
            return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)
        with torch.no_grad():
            pos_frac = targets.mean().clamp(min=1e-3, max=0.999)
            pw = ((1.0 - pos_frac) / pos_frac).clamp(max=self.max_pos_weight)
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)

    def _physics_penalty(
        self, logits: torch.Tensor, imgs: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        if self.nir_idx is None or self.red_idx is None:
            return None
        b = self.bands_per_time
        eps = 1e-6
        if valid_mask is not None:
            # Clean imgs in invalid pixels and eliminate NaNs to prevent any influence from invalid areas
            imgs = torch.nan_to_num(imgs * valid_mask, nan=0.0)
        nir_pre = imgs[:, self.nir_idx : self.nir_idx + 1]
        nir_post = imgs[:, b + self.nir_idx : b + self.nir_idx + 1]
        red_pre = imgs[:, self.red_idx : self.red_idx + 1]
        red_post = imgs[:, b + self.red_idx : b + self.red_idx + 1]

        nir_drop = F.relu(nir_pre - nir_post)
        red_rise = F.relu(red_post - red_pre)
        ndvi_pre = (nir_pre - red_pre) / (nir_pre + red_pre + eps)
        ndvi_post = (nir_post - red_post) / (nir_post + red_post + eps)
        ndvi_drop = F.relu(ndvi_pre - ndvi_post)

        evidence = (nir_drop + red_rise + ndvi_drop) / 3.0
        lack_of_evidence = 1.0 - torch.clamp(evidence * 5.0, 0.0, 1.0)

        probs = torch.sigmoid(logits)
        phys_raw = probs * lack_of_evidence
        if valid_mask is not None:
            v_sum = valid_mask.sum()
            if v_sum > 0:
                return (phys_raw * valid_mask).sum() / v_sum
            return 0.0 * logits.sum()
        return phys_raw.mean()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        imgs: torch.Tensor | None = None,
        aux_dict: dict | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if valid_mask is not None:
            valid_mask = valid_mask.to(device=logits.device, dtype=logits.dtype)
            logits = torch.where(valid_mask.bool(), logits, torch.zeros_like(logits))
            targets = torch.where(valid_mask.bool(), targets, torch.zeros_like(targets))
            if aux_dict is not None:
                aux_dict = dict(aux_dict)
                for key in ['edge_logits', 'log_var']:
                    if key in aux_dict:
                        value = aux_dict[key]
                        aux_dict[key] = torch.where(valid_mask.bool(), value, torch.zeros_like(value))
            v_sum = valid_mask.sum()
            if v_sum == 0:
                zero_loss = 0.0 * logits.sum()
                if aux_dict is not None:
                    for v in aux_dict.values():
                        if isinstance(v, torch.Tensor):
                            zero_loss = zero_loss + 0.0 * v.sum()
                        elif isinstance(v, dict):
                            for sub_v in v.values():
                                if isinstance(sub_v, torch.Tensor):
                                    zero_loss = zero_loss + 0.0 * sub_v.sum()
                return zero_loss
            targets_clean = targets * valid_mask
        else:
            targets_clean = targets

        loss_bce = self._bce(logits, targets_clean, valid_mask=valid_mask)
        loss_dice = soft_dice_loss(logits, targets_clean, valid_mask=valid_mask)
        loss_bound = self.boundary_loss(logits, targets_clean, valid_mask=valid_mask)

        loss = loss_bce + self.dice_weight * loss_dice + self.boundary_weight * loss_bound

        if aux_dict is not None and "edge_logits" in aux_dict and self.edge_weight > 0:
            targets_f = targets_clean.to(device=logits.device, dtype=logits.dtype)
            sx = self.boundary_loss.sobel_x.to(device=logits.device, dtype=logits.dtype)
            sy = self.boundary_loss.sobel_y.to(device=logits.device, dtype=logits.dtype)
            tx = F.conv2d(targets_f, sx, padding=1)
            ty = F.conv2d(targets_f, sy, padding=1)
            t_edge = (torch.sqrt(tx ** 2 + ty ** 2 + 1e-6) > 0.1).float()
            if valid_mask is not None:
                ones_f = self.boundary_loss.ones_filter.to(device=valid_mask.device, dtype=valid_mask.dtype)
                valid_interior = (F.conv2d(valid_mask, ones_f, padding=1) >= 8.99).float()
                vi_sum = valid_interior.sum()
                if vi_sum > 0:
                    edge_raw = F.binary_cross_entropy_with_logits(aux_dict["edge_logits"], t_edge, reduction="none")
                    edge_loss = (edge_raw * valid_interior).sum() / vi_sum
                else:
                    edge_loss = 0.0 * aux_dict["edge_logits"].sum()
            else:
                edge_loss = F.binary_cross_entropy_with_logits(aux_dict["edge_logits"], t_edge)
            loss = loss + self.edge_weight * edge_loss

        if self.physics_weight > 0 and imgs is not None:
            phys_penalty = self._physics_penalty(logits, imgs, valid_mask=valid_mask)
            if phys_penalty is not None:
                loss = loss + self.physics_weight * phys_penalty

        if aux_dict is not None and "log_var" in aux_dict and self.uncertainty_weight > 0:
            log_var = aux_dict["log_var"]
            bce_per_pixel = F.binary_cross_entropy_with_logits(logits.detach(), targets_clean, reduction="none")
            precision = torch.exp(-log_var)
            unc_raw = precision * bce_per_pixel + log_var
            if valid_mask is not None:
                loss_uncertainty = (unc_raw * valid_mask).sum() / (valid_mask.sum() + 1e-6)
            else:
                loss_uncertainty = unc_raw.mean()
            loss = loss + self.uncertainty_weight * loss_uncertainty

        if aux_dict is not None and "deep_supervision" in aux_dict and self.deep_supervision_weight > 0:
            ds = aux_dict["deep_supervision"]
            scale_weights = {"d3": 0.4, "d2": 0.7}
            ds_loss = 0.0
            for key, aux_logits in ds.items():
                out_shape = aux_logits.shape[-2:]
                if valid_mask is not None:
                    valid_ds = F.adaptive_avg_pool2d(valid_mask, out_shape)
                    valid_ds_bin = (valid_ds >= 0.5).float()
                    aux_logits = torch.where(valid_ds_bin.bool(), aux_logits, torch.zeros_like(aux_logits))
                    v_ds_sum = valid_ds_bin.sum()
                    if v_ds_sum > 0:
                        # Normalize target downsampling by valid pixel weight to prevent invalid-zero dilution
                        target_ds = (F.adaptive_avg_pool2d(targets_clean, out_shape) / (valid_ds + 1e-6)).clamp(0.0, 1.0)
                        target_ds = target_ds * valid_ds_bin
                        bce_ds = F.binary_cross_entropy_with_logits(aux_logits, target_ds, reduction="none")
                        bce_ds_term = (bce_ds * valid_ds_bin).sum() / v_ds_sum
                        dice_ds_term = soft_dice_loss(aux_logits, target_ds, valid_mask=valid_ds_bin)
                        head_loss = bce_ds_term + dice_ds_term
                    else:
                        head_loss = 0.0 * aux_logits.sum()
                else:
                    target_ds = F.adaptive_avg_pool2d(targets_clean, out_shape)
                    head_loss = F.binary_cross_entropy_with_logits(aux_logits, target_ds) + soft_dice_loss(aux_logits, target_ds)
                ds_loss = ds_loss + scale_weights.get(key, 0.5) * head_loss
            loss = loss + self.deep_supervision_weight * ds_loss
        return loss
