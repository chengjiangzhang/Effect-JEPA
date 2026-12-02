"""Stage-2 frozen-latent probe / readout head for L1-L4 evaluation and policy ranking.

Decodes structured physical consequences strictly from frozen predicted latents ``z_pred``
and ``t0``-known initial states (never seeing future GT), enabling apples-to-apples
comparison across Effect-JEPA, single-branch JEPA, camera-frame JEPA, and Residual Reuse.
"""
from __future__ import annotations

import itertools
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ReadoutConfig
from ..data.schema import FUTURE_STEPS, SAMPLE_DT_S


class LatentReadoutHead(nn.Module):
    """Lightweight probe decoding ego trajectories, agent trajectories, collisions, and safety scores."""

    def __init__(
        self,
        latent_dim: int,
        future_steps: int = FUTURE_STEPS,
        history_steps: int = 5,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.future_steps = int(future_steps)

        # Ego query cross-attends to predicted spatial tokens at each future step
        self.ego_hist_enc = nn.Sequential(
            nn.Linear(history_steps * 4, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.ego_attn = nn.MultiheadAttention(latent_dim, num_heads, batch_first=True)
        self.ego_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, 4),  # [x, y, vx, vy] in ego(t0)
        )

        # Agent queries initialized from t0 state [x, y, vx, vy, is_ped, valid] cross-attend to z_pred
        self.agent_t0_enc = nn.Sequential(
            nn.Linear(6, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.agent_attn = nn.MultiheadAttention(latent_dim, num_heads, batch_first=True)
        self.agent_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, 4),  # residual over constant-velocity anchor [dx, dy, dvx, dvy]
        )

        # Branch-level collision probability and scalar safety cost predictor
        self.safety_head = nn.Sequential(
            nn.LayerNorm(latent_dim * 2 + 4),
            nn.Linear(latent_dim * 2 + 4, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, 2),  # [collision_logit, safety_cost_pred]
        )

        # Register future step time grid [1, 1, 1, T_fut, 1] for constant-velocity anchor
        times = torch.arange(1, future_steps + 1, dtype=torch.float32) * SAMPLE_DT_S
        self.register_buffer("future_times_s", times.view(1, 1, 1, future_steps, 1), persistent=False)

    def forward(
        self,
        z_pred: torch.Tensor,
        ego_hist_xyv: torch.Tensor,
        agent_t0_state: torch.Tensor,
        agent_valid_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Decode ``z_pred [B, M, T_fut, S, D]`` into physical L1-L4 predictions."""
        b, m, t_fut, s, d = z_pred.shape
        z = z_pred.detach()  # Always keep JEPA backbone frozen in Stage-2 readout!
        z_flat = z.reshape(b * m * t_fut, s, d)

        # 1. Ego trajectory readout
        ego_q = self.ego_hist_enc(ego_hist_xyv.reshape(b, -1))  # [B, D]
        ego_q_exp = ego_q[:, None, None, None, :].expand(b, m, t_fut, 1, d).reshape(b * m * t_fut, 1, d)
        ego_ctx, _ = self.ego_attn(ego_q_exp, z_flat, z_flat, need_weights=False)
        ego_ctx = ego_ctx.squeeze(1)  # [B*M*T, D]
        ego_pred_xyv = self.ego_head(ego_ctx).reshape(b, m, t_fut, 4)

        # 2. Agent trajectory readout (residual over constant-velocity baseline from t0)
        k_agents = agent_t0_state.shape[1]
        ag_q = self.agent_t0_enc(agent_t0_state)  # [B, K, D]
        ag_q_exp = ag_q[:, None, None, :, :].expand(b, m, t_fut, k_agents, d).reshape(b * m * t_fut, k_agents, d)
        ag_ctx, _ = self.agent_attn(ag_q_exp, z_flat, z_flat, need_weights=False)  # [B*M*T, K, D]
        ag_delta = self.agent_head(ag_ctx).reshape(b, m, t_fut, k_agents, 4).permute(0, 1, 3, 2, 4)  # [B, M, K, T, 4]

        t_grid = self.future_times_s.to(device=z.device, dtype=z.dtype)  # [1, 1, 1, T, 1]
        pos0 = agent_t0_state[:, None, :, None, :2]  # [B, 1, K, 1, 2]
        vel0 = agent_t0_state[:, None, :, None, 2:4]  # [B, 1, K, 1, 2]
        cv_anchor = torch.cat([pos0 + vel0 * t_grid, vel0.expand(-1, 1, -1, t_fut, -1)], dim=-1)  # [B, 1, K, T, 4]
        agent_pred_xyv = cv_anchor + ag_delta

        # 3. Branch-level collision & safety score readout
        ego_ctx_bm = ego_ctx.reshape(b, m, t_fut, d).mean(dim=2)  # [B, M, D]
        ag_ctx_bmtk = ag_ctx.reshape(b, m, t_fut, k_agents, d)
        ag_w = agent_valid_mask[:, None, None, :, None].to(dtype=z.dtype)
        ag_pool = (ag_ctx_bmtk * ag_w).sum(dim=3) / ag_w.sum(dim=3).clamp(min=1.0)
        ag_ctx_bm = ag_pool.mean(dim=2)  # [B, M, D]
        ego_summary = ego_pred_xyv.mean(dim=2)  # [B, M, 4]

        safety_in = torch.cat([ego_ctx_bm, ag_ctx_bm, ego_summary], dim=-1)
        safety_out = self.safety_head(safety_in)  # [B, M, 2]
        return {
            "ego_fut_xyv": ego_pred_xyv,
            "agent_fut_xyv": agent_pred_xyv,
            "collision_logit": safety_out[..., 0],
            "safety_cost": safety_out[..., 1],
        }


class ReadoutLoss(nn.Module):
    """Supervises ego trajectory, agent trajectories, collision risk, and within-scene safety ranking."""

    def __init__(self, cfg: ReadoutConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(self, preds: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        loss_ego = F.smooth_l1_loss(preds["ego_fut_xyv"], batch["ego_fut_xyv"])

        valid = batch["agent_valid_mask"][:, None, :, None, None].to(dtype=preds["agent_fut_xyv"].dtype)
        ag_err = F.smooth_l1_loss(preds["agent_fut_xyv"], batch["agent_fut_xyv"], reduction="none")
        loss_agents = (ag_err * valid).sum() / (valid.sum() * 4.0 * preds["agent_fut_xyv"].shape[3]).clamp(min=1.0)

        loss_col = F.binary_cross_entropy_with_logits(preds["collision_logit"], batch["branch_collision"])

        # Pairwise ranking loss on safety_cost (lower GT cost = safer -> should have lower predicted cost)
        gt_cost = batch["branch_safety_cost"]  # [B, M]
        pred_cost = preds["safety_cost"]  # [B, M]
        m = gt_cost.shape[1]
        rank_losses = []
        for i, j in itertools.combinations(range(m), 2):
            diff_gt = gt_cost[:, i] - gt_cost[:, j]
            diff_pred = pred_cost[:, i] - pred_cost[:, j]
            valid_pair = diff_gt.abs() > 0.05
            if valid_pair.any():
                target_sign = torch.sign(diff_gt[valid_pair])
                rank_losses.append(F.softplus(-target_sign * diff_pred[valid_pair]).mean())
        if rank_losses:
            loss_rank = torch.stack(rank_losses).mean()
        else:
            loss_rank = F.smooth_l1_loss(pred_cost, gt_cost)

        total = (
            self.cfg.lambda_ego * loss_ego
            + self.cfg.lambda_agents * loss_agents
            + self.cfg.lambda_collision * loss_col
            + self.cfg.lambda_safety_rank * loss_rank
        )
        return {
            "loss": total,
            "loss_ego": loss_ego.detach(),
            "loss_agents": loss_agents.detach(),
            "loss_collision": loss_col.detach(),
            "loss_safety_rank": loss_rank.detach(),
        }
