"""Action-conditioned spatiotemporal JEPA predictor with Base+Effect decomposition & Protocol B Abduction.

Architecture highlights:
    1. Spatial patch-2 compression on 2D BEV grids keeps factorized spatial+temporal self-attention
       lightweight (fits 1x24GB GPU even with 5 paired branches per scene).
    2. ``base_plus_effect`` mode strictly separates action-independent scene evolution
       ``Z_base(H)`` from sparse action-induced effect ``Delta_effect(H, a)``, zero-initialized
       so the model starts from an invariant baseline.
    3. Optional Protocol B Abduction encoder ingests a factual branch ``(a_0, Z_0)`` to infer
       unobserved NPC style (``yielding/normal/assertive``) when predicting counterfactual branches.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..config import PredictorConfig


class AdaLNZeroBlock(nn.Module):
    """Factorized spatial + temporal transformer block with optional AdaLN-Zero action conditioning."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1, cond_dim: int = 0) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.norm_spatial = nn.LayerNorm(dim, elementwise_affine=(cond_dim == 0))
        self.attn_spatial = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.norm_temporal = nn.LayerNorm(dim, elementwise_affine=(cond_dim == 0))
        self.attn_temporal = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=(cond_dim == 0))
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

        if self.cond_dim > 0:
            self.ada_mlp = nn.Sequential(nn.SiLU(), nn.Linear(self.cond_dim, 9 * dim))
            nn.init.zeros_(self.ada_mlp[-1].weight)
            nn.init.zeros_(self.ada_mlp[-1].bias)
        else:
            self.ada_mlp = None

    def _modulate(self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale) + shift

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``x`` has shape ``[B, T, S, D]``; optional ``cond`` has shape ``[B, T, cond_dim]``."""
        b, t, s, d = x.shape
        if self.ada_mlp is not None:
            if cond is None:
                raise ValueError("Condition tensor required when cond_dim > 0")
            mod = self.ada_mlp(cond).unsqueeze(2)  # [B, T, 1, 9*D]
            sh_s, sc_s, g_s, sh_t, sc_t, g_t, sh_m, sc_m, g_m = mod.chunk(9, dim=-1)
        else:
            sh_s = sc_s = sh_t = sc_t = sh_m = sc_m = None
            g_s = g_t = g_m = None

        # 1. Spatial self-attention per timestamp
        h = self.norm_spatial(x)
        if sh_s is not None:
            h = self._modulate(h, sh_s, sc_s)
        h_s = h.reshape(b * t, s, d)
        attn_s, _ = self.attn_spatial(h_s, h_s, h_s, need_weights=False)
        attn_s = attn_s.reshape(b, t, s, d)
        x = x + (g_s * attn_s if g_s is not None else attn_s)

        # 2. Temporal self-attention per spatial cell
        h = self.norm_temporal(x)
        if sh_t is not None:
            h = self._modulate(h, sh_t, sc_t)
        h_t = h.permute(0, 2, 1, 3).reshape(b * s, t, d)
        attn_t, _ = self.attn_temporal(h_t, h_t, h_t, need_weights=False)
        attn_t = attn_t.reshape(b, s, t, d).permute(0, 2, 1, 3)
        x = x + (g_t * attn_t if g_t is not None else attn_t)

        # 3. Feedforward MLP
        h = self.norm_mlp(x)
        if sh_m is not None:
            h = self._modulate(h, sh_m, sc_m)
        m = self.mlp(h)
        x = x + (g_m * m if g_m is not None else m)
        return x


class SpatialCompressor(nn.Module):
    """2x spatial downsample/upsample for 2D token grids so attention stays compact."""

    def __init__(self, dim: int, grid_shape: Tuple[int, int]) -> None:
        super().__init__()
        self.gx, self.gy = int(grid_shape[0]), int(grid_shape[1])
        self.use_downsample = (self.gx % 2 == 0 and self.gy % 2 == 0 and self.gx * self.gy > 256)
        if self.use_downsample:
            self.cx, self.cy = self.gx // 2, self.gy // 2
            self.down = nn.Conv2d(dim, dim, kernel_size=2, stride=2)
            self.up = nn.ConvTranspose2d(dim, dim, kernel_size=2, stride=2)
        else:
            self.cx, self.cy = self.gx, self.gy
            self.down = None
            self.up = None
        self.num_compressed = self.cx * self.cy

    def compress(self, tokens: torch.Tensor) -> torch.Tensor:
        if not self.use_downsample:
            return tokens
        b, t, s, d = tokens.shape
        x = tokens.reshape(b * t, self.gx, self.gy, d).permute(0, 3, 1, 2)
        x = self.down(x)
        return x.permute(0, 2, 3, 1).reshape(b, t, self.num_compressed, d)

    def decompress(self, tokens: torch.Tensor) -> torch.Tensor:
        if not self.use_downsample:
            return tokens
        b, t, _, d = tokens.shape
        x = tokens.reshape(b * t, self.cx, self.cy, d).permute(0, 3, 1, 2)
        x = self.up(x)
        return x.permute(0, 2, 3, 1).reshape(b, t, self.gx * self.gy, d)


class ActionConditionedPredictor(nn.Module):
    """Predicts future canonical latent grids given history latents, actions, and optional factual context."""

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        grid_shape: Tuple[int, int],
        history_steps: int,
        future_steps: int,
        predictor_mode: str,
        pred_cfg: PredictorConfig,
    ) -> None:
        super().__init__()
        if predictor_mode not in ("base_plus_effect", "monolithic"):
            raise ValueError(f"Unsupported predictor_mode={predictor_mode!r}")

        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.history_steps = int(history_steps)
        self.future_steps = int(future_steps)
        self.predictor_mode = predictor_mode
        self.abduction_enabled = bool(pred_cfg.abduction_context)

        self.compressor = SpatialCompressor(latent_dim, grid_shape)
        s_mid = self.compressor.num_compressed
        self.s_mid = s_mid

        self.spatial_pos = nn.Parameter(torch.zeros(1, 1, s_mid, latent_dim))
        self.hist_time_pos = nn.Parameter(torch.zeros(1, history_steps, 1, latent_dim))
        self.fut_time_pos = nn.Parameter(torch.zeros(1, future_steps, 1, latent_dim))
        nn.init.normal_(self.spatial_pos, std=0.02)
        nn.init.normal_(self.hist_time_pos, std=0.02)
        nn.init.normal_(self.fut_time_pos, std=0.02)

        # Shared history encoder (maps history steps into compact context)
        self.hist_blocks = nn.ModuleList(
            [
                AdaLNZeroBlock(latent_dim, pred_cfg.num_heads, pred_cfg.mlp_ratio, pred_cfg.dropout, cond_dim=0)
                for _ in range(2)
            ]
        )
        self.hist_to_fut = nn.Linear(history_steps * latent_dim, future_steps * latent_dim)

        # Action encoder per future step
        cond_dim = int(pred_cfg.action_hidden_dim)
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        # Optional Protocol B Abduction encoder: infers latent style/disturbance from a factual branch
        if self.abduction_enabled:
            self.abduction_proj = nn.Sequential(
                nn.LayerNorm(latent_dim * 2),
                nn.Linear(latent_dim * 2, latent_dim),
                nn.GELU(),
                nn.Linear(latent_dim, latent_dim),
            )
            self.abduction_cond = nn.Sequential(
                nn.Linear(latent_dim + cond_dim, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )
            self.abduction_gate = nn.Parameter(torch.zeros(1))
        else:
            self.abduction_proj = None
            self.abduction_cond = None
            self.abduction_gate = None

        depth = int(pred_cfg.depth)
        if self.predictor_mode == "base_plus_effect":
            base_depth = max(2, depth // 2)
            effect_depth = max(2, depth - base_depth)
            self.base_blocks = nn.ModuleList(
                [
                    AdaLNZeroBlock(latent_dim, pred_cfg.num_heads, pred_cfg.mlp_ratio, pred_cfg.dropout, cond_dim=0)
                    for _ in range(base_depth)
                ]
            )
            self.base_head = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, latent_dim))

            self.effect_blocks = nn.ModuleList(
                [
                    AdaLNZeroBlock(latent_dim, pred_cfg.num_heads, pred_cfg.mlp_ratio, pred_cfg.dropout, cond_dim=cond_dim)
                    for _ in range(effect_depth)
                ]
            )
            self.effect_head = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, latent_dim))
            # Zero-init effect output so initial predictions start cleanly at Z_base
            nn.init.zeros_(self.effect_head[-1].weight)
            nn.init.zeros_(self.effect_head[-1].bias)
            self.mono_blocks = None
            self.mono_head = None
        else:
            self.base_blocks = None
            self.base_head = None
            self.effect_blocks = None
            self.effect_head = None
            self.mono_blocks = nn.ModuleList(
                [
                    AdaLNZeroBlock(latent_dim, pred_cfg.num_heads, pred_cfg.mlp_ratio, pred_cfg.dropout, cond_dim=cond_dim)
                    for _ in range(depth)
                ]
            )
            self.mono_head = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, latent_dim))

    def _encode_history_to_future_seed(self, hist_tokens: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, T_hist, S_full, D]`` into compressed future seed ``[B, T_fut, S_mid, D]``."""
        b = hist_tokens.shape[0]
        h = self.compressor.compress(hist_tokens) + self.spatial_pos + self.hist_time_pos
        for blk in self.hist_blocks:
            h = blk(h)
        # Project per spatial cell across temporal axis
        h_flat = h.permute(0, 2, 1, 3).reshape(b, self.s_mid, self.history_steps * self.latent_dim)
        fut_seed = self.hist_to_fut(h_flat).reshape(b, self.s_mid, self.future_steps, self.latent_dim)
        return fut_seed.permute(0, 2, 1, 3) + self.spatial_pos + self.fut_time_pos

    def forward(
        self,
        hist_tokens: torch.Tensor,
        actions: torch.Tensor,
        factual_target: Optional[torch.Tensor] = None,
        factual_action: Optional[torch.Tensor] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Predict all ``M`` paired branches simultaneously.

        Args:
            hist_tokens: ``[B, T_hist, S, D]`` shared scene history latents.
            actions: ``[B, M, T_fut, action_dim]`` leakage-free action tensors.
            factual_target: Optional ``[B, T_fut, S, D]`` for Protocol B abduction.
            factual_action: Optional ``[B, T_fut, action_dim]`` for Protocol B abduction.
        """
        b, m, t_fut, _ = actions.shape
        fut_seed = self._encode_history_to_future_seed(hist_tokens)  # [B, T_fut, S_mid, D]

        act_flat = actions.reshape(b * m, t_fut, self.action_dim)
        act_cond = self.action_encoder(act_flat)  # [B*M, T_fut, cond_dim]

        # Optional Protocol B Abduction context from an observed factual branch
        abduction_spatial = None
        if self.abduction_enabled and factual_target is not None and factual_action is not None:
            fact_mid = self.compressor.compress(factual_target)  # [B, T_fut, S_mid, D]
            surprise = torch.cat([fact_mid, fact_mid - fut_seed.detach()], dim=-1)
            abd_tok = self.abduction_proj(surprise)  # [B, T_fut, S_mid, D]
            fact_act_cond = self.action_encoder(factual_action)  # [B, T_fut, cond_dim]
            abd_global = self.abduction_cond(torch.cat([abd_tok.mean(dim=2), fact_act_cond], dim=-1))  # [B, T_fut, cond_dim]
            gate = torch.tanh(self.abduction_gate)
            act_cond = act_cond + gate * abd_global.unsqueeze(1).expand(b, m, t_fut, -1).reshape(b * m, t_fut, -1)
            abduction_spatial = gate * abd_tok.unsqueeze(1).expand(b, m, t_fut, self.s_mid, self.latent_dim).reshape(
                b * m, t_fut, self.s_mid, self.latent_dim
            )

        if self.predictor_mode == "base_plus_effect":
            # Compute Base stream ONCE per scene (strictly action-independent!)
            z_base_mid = fut_seed
            for blk in self.base_blocks:
                z_base_mid = blk(z_base_mid)
            z_base_mid_out = self.base_head(z_base_mid)  # [B, T_fut, S_mid, D]
            z_base_full = self.compressor.decompress(z_base_mid_out)  # [B, T_fut, S_full, D]

            # Effect stream conditioned on branch action (+ optional abduction context)
            eff_in = z_base_mid.unsqueeze(1).expand(b, m, t_fut, self.s_mid, self.latent_dim).reshape(
                b * m, t_fut, self.s_mid, self.latent_dim
            )
            if abduction_spatial is not None:
                eff_in = eff_in + abduction_spatial
            for blk in self.effect_blocks:
                eff_in = blk(eff_in, cond=act_cond)
            delta_mid = self.effect_head(eff_in)  # [B*M, T_fut, S_mid, D]
            delta_full = self.compressor.decompress(delta_mid).reshape(b, m, t_fut, -1, self.latent_dim)

            z_base_exp = z_base_full.unsqueeze(1).expand_as(delta_full)
            z_pred = z_base_exp + delta_full
            return {
                "z_pred": z_pred,
                "z_base": z_base_full,
                "delta_effect": delta_full,
            }

        # Monolithic ablation (no Base + Effect decomposition)
        x = fut_seed.unsqueeze(1).expand(b, m, t_fut, self.s_mid, self.latent_dim).reshape(
            b * m, t_fut, self.s_mid, self.latent_dim
        )
        if abduction_spatial is not None:
            x = x + abduction_spatial
        for blk in self.mono_blocks:
            x = blk(x, cond=act_cond)
        out_mid = self.mono_head(x)
        z_pred = self.compressor.decompress(out_mid).reshape(b, m, t_fut, -1, self.latent_dim)
        return {
            "z_pred": z_pred,
            "z_base": None,
            "delta_effect": None,
        }
