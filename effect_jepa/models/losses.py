"""Paired counterfactual Effect-JEPA loss suite.

Combines:
    1. L_pred: single-branch masked Huber latent prediction (compatible with real single-log data).
    2. L_effect: pairwise cross-branch latent delta matching inside co-visible regions, with
       optional deadzone calibrated by the ``maintain`` vs. ``maintain_repeat`` noise floor.
    3. L_contrast: within-scene 5-way action-effect InfoNCE to prevent action-averaging collapse.
    4. L_sparsity: gentle L1 sparsity prior on ``delta_effect`` to preserve static/unrelated cells.
"""
from __future__ import annotations

import itertools
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import LossConfig


def _masked_smooth_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, beta: float = 0.5) -> torch.Tensor:
    """Compute element-wise Smooth-L1 averaged strictly over ``mask`` (True = valid)."""
    diff = F.smooth_l1_loss(pred, target, reduction="none", beta=beta).mean(dim=-1)  # [..., S]
    w = mask.to(dtype=diff.dtype)
    denom = w.sum().clamp(min=1.0)
    return (diff * w).sum() / denom


class EffectJEPALoss(nn.Module):
    def __init__(self, cfg: LossConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        z_pred: torch.Tensor,
        z_target: torch.Tensor,
        vis_mask: torch.Tensor,
        delta_effect: Optional[torch.Tensor] = None,
        z_repeat_target: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute total loss and diagnostic breakdown.

        Shapes:
            z_pred, z_target: ``[B, M, T, S, D]``
            vis_mask: ``[B, M, T, S]`` (bool)
            delta_effect: optional ``[B, M, T, S, D]``
            z_repeat_target: optional ``[B, T, S, D]`` (aligned with branch 0 ``maintain``)
        """
        b, m, t_fut, s, d = z_pred.shape
        target_sg = z_target.detach()

        # 1. Standard single-branch latent prediction loss
        loss_pred = _masked_smooth_l1(z_pred, target_sg, vis_mask)

        device = z_pred.device
        zero = torch.zeros((), device=device, dtype=z_pred.dtype)
        loss_effect = zero
        loss_contrast = zero
        loss_sparsity = zero
        match_acc = zero

        # Optional per-cell repeat noise deadzone from maintain vs. maintain_repeat
        repeat_eps: Optional[torch.Tensor] = None
        if z_repeat_target is not None and self.cfg.repeat_deadzone_scale > 0.0:
            rep_diff = (target_sg[:, 0] - z_repeat_target.detach()).abs()  # [B, T, S, D]
            repeat_eps = self.cfg.repeat_deadzone_scale * rep_diff

        # 2. Paired counterfactual effect matching across all unordered branch pairs (i, j)
        if self.cfg.paired_supervision and self.cfg.lambda_effect > 0.0 and m >= 2:
            pair_losses = []
            for i, j in itertools.combinations(range(m), 2):
                pred_delta = z_pred[:, i] - z_pred[:, j]
                tgt_delta = target_sg[:, i] - target_sg[:, j]
                if repeat_eps is not None:
                    tgt_delta = torch.sign(tgt_delta) * F.relu(tgt_delta.abs() - repeat_eps)
                if self.cfg.use_covisibility_mask:
                    pair_mask = vis_mask[:, i] & vis_mask[:, j]
                else:
                    pair_mask = torch.ones_like(vis_mask[:, i], dtype=torch.bool)
                pair_losses.append(_masked_smooth_l1(pred_delta, tgt_delta, pair_mask))
            loss_effect = torch.stack(pair_losses).mean()

        # 3. Within-scene 5-way action-effect InfoNCE (cancels shared static scene identity)
        if self.cfg.paired_supervision and m >= 2:
            # Co-visible mask across all M branches (fall back to per-branch vis if empty)
            all_vis = vis_mask.all(dim=1, keepdim=True)  # [B, 1, T, S]
            use_mask = torch.where(all_vis.any(dim=-1, keepdim=True), all_vis.expand_as(vis_mask), vis_mask)
            w = use_mask.unsqueeze(-1).to(dtype=z_pred.dtype)
            denom = w.sum(dim=(2, 3)).clamp(min=1.0)  # [B, M, 1]

            pred_centered = z_pred - z_pred.mean(dim=1, keepdim=True)
            tgt_centered = target_sg - target_sg.mean(dim=1, keepdim=True)
            # Pool over spatial+temporal axes preserving sign of effects via per-step concat
            pred_vec = ((pred_centered * w).sum(dim=3) / w.sum(dim=3).clamp(min=1.0)).reshape(b, m, t_fut * d)
            tgt_vec = ((tgt_centered * w).sum(dim=3) / w.sum(dim=3).clamp(min=1.0)).reshape(b, m, t_fut * d)

            # Fallback global feature normalization
            pred_norm = F.normalize(pred_vec.float(), dim=-1, eps=1e-6)
            tgt_norm = F.normalize(tgt_vec.float(), dim=-1, eps=1e-6)
            logits = torch.bmm(pred_norm, tgt_norm.transpose(1, 2)) / max(self.cfg.contrast_temperature, 1e-3)
            labels = torch.arange(m, device=device).unsqueeze(0).expand(b, m)

            if self.cfg.lambda_contrast > 0.0:
                ce_fwd = F.cross_entropy(logits.reshape(b * m, m), labels.reshape(b * m))
                ce_bwd = F.cross_entropy(logits.transpose(1, 2).reshape(b * m, m), labels.reshape(b * m))
                loss_contrast = 0.5 * (ce_fwd + ce_bwd)
            match_acc = (logits.argmax(dim=-1) == labels).float().mean()
            del denom

        # 4. Gentle L1 sparsity on Delta_effect (encourages causal locality on static/unrelated cells)
        if delta_effect is not None and self.cfg.lambda_sparsity > 0.0:
            w = vis_mask.to(dtype=delta_effect.dtype)
            loss_sparsity = (delta_effect.abs().mean(dim=-1) * w).sum() / w.sum().clamp(min=1.0)

        total = (
            self.cfg.lambda_pred * loss_pred
            + self.cfg.lambda_effect * loss_effect
            + self.cfg.lambda_contrast * loss_contrast
            + self.cfg.lambda_sparsity * loss_sparsity
        )
        return {
            "loss": total,
            "loss_pred": loss_pred.detach(),
            "loss_effect": loss_effect.detach(),
            "loss_contrast": loss_contrast.detach(),
            "loss_sparsity": loss_sparsity.detach(),
            "match_acc_5way": match_acc.detach(),
        }
