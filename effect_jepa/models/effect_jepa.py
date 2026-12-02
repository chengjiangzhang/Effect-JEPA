"""Top-level Effect-JEPA model tying frozen visual features, EMA spatial lifting, and predictor."""
from __future__ import annotations

import copy
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..config import ExperimentConfig
from ..data.actions import ACTION_STEP_DIM
from .canonical_lift import build_spatial_lifter
from .predictor import ActionConditionedPredictor


class EffectJEPA(nn.Module):
    """Action-Conditioned Counterfactual Latent World Model in canonical ``ego(t0)`` space.

    Uses an EMA ``target_lifter`` (following I-JEPA / V-JEPA) together with non-affine
    LayerNorm outputs to strictly prevent representation collapse even in single-branch
    ablations without contrastive loss.
    """

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.lifter = build_spatial_lifter(in_dim=cfg.backbone.feature_dim, model_cfg=cfg.model)
        self.target_lifter = copy.deepcopy(self.lifter)
        for param in self.target_lifter.parameters():
            param.requires_grad_(False)

        self.predictor = ActionConditionedPredictor(
            latent_dim=cfg.model.latent_dim,
            action_dim=ACTION_STEP_DIM,
            grid_shape=self.lifter.grid_shape,
            history_steps=cfg.data.history_steps,
            future_steps=cfg.data.future_steps,
            predictor_mode=cfg.model.predictor_mode,
            pred_cfg=cfg.model.predictor,
        )

    @torch.no_grad()
    def update_target_lifter(self, momentum: float = 0.996) -> None:
        """EMA update of stop-gradient target lifter parameters."""
        m = float(momentum)
        for p_online, p_target in zip(self.lifter.parameters(), self.target_lifter.parameters()):
            p_target.data.mul_(m).add_(p_online.data, alpha=1.0 - m)

    def lift_history(
        self,
        history_features: torch.Tensor,
        intrinsics: torch.Tensor,
        history_ego0_to_camera: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Lift shared 2 s history features ``[B, T_hist, 6, Hf, Wf, D_in]`` -> ``[B, T_hist, S, D]``."""
        return self.lifter(history_features, intrinsics, history_ego0_to_camera)

    @torch.no_grad()
    def lift_future_targets(
        self,
        future_features: torch.Tensor,
        intrinsics: torch.Tensor,
        future_ego0_to_camera: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Stop-gradient EMA lifting of ``M`` future branch targets ``[B, M, T_fut, 6, Hf, Wf, D_in]``."""
        b, m, t_fut, v, hf, wf, d_in = future_features.shape
        flat_feat = future_features.reshape(b * m, t_fut, v, hf, wf, d_in)
        flat_k = intrinsics.unsqueeze(1).expand(b, m, v, 3, 3).reshape(b * m, v, 3, 3)
        flat_e2c = future_ego0_to_camera.reshape(b * m, t_fut, v, 4, 4)
        z_tgt, vis = self.target_lifter(flat_feat, flat_k, flat_e2c)
        return z_tgt.reshape(b, m, t_fut, -1, self.cfg.model.latent_dim), vis.reshape(b, m, t_fut, -1)

    def forward_paired(
        self,
        batch: Dict[str, Any],
        protocol: Optional[str] = None,
        factual_branch_idx: int = 0,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Run full paired scene forward pass under Protocol A (planning) or Protocol B (abduction)."""
        proto = protocol or self.cfg.model.protocol_mode
        hist_tokens, hist_vis = self.lift_history(
            batch["history_features"],
            batch["intrinsics"],
            batch["history_ego0_to_camera"],
        )

        z_target = None
        vis_mask = None
        if "future_features" in batch:
            z_target, vis_mask = self.lift_future_targets(
                batch["future_features"],
                batch["intrinsics"],
                batch["future_ego0_to_camera"],
            )

        z_repeat_target = None
        if "repeat_future_features" in batch and "repeat_ego0_to_camera" in batch:
            with torch.no_grad():
                z_repeat_target, _ = self.target_lifter(
                    batch["repeat_future_features"],
                    batch["intrinsics"],
                    batch["repeat_ego0_to_camera"],
                )

        factual_target = None
        factual_action = None
        if proto == "protocol_b":
            if z_target is None:
                raise ValueError("Protocol B requires factual branch future_features")
            factual_target = z_target[:, factual_branch_idx]
            factual_action = batch["actions"][:, factual_branch_idx]

        pred_out = self.predictor(
            hist_tokens=hist_tokens,
            actions=batch["actions"],
            factual_target=factual_target,
            factual_action=factual_action,
        )
        return {
            "z_pred": pred_out["z_pred"],
            "z_base": pred_out["z_base"],
            "delta_effect": pred_out["delta_effect"],
            "z_target": z_target,
            "vis_mask": vis_mask,
            "hist_vis": hist_vis,
            "z_repeat_target": z_repeat_target,
        }
