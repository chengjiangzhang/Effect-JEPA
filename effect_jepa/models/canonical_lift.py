"""Geometry-grounded ``ego(t0)`` canonical BEV lifting and camera-space ablation lifter.

Projection math strictly follows CARLA-Paired's sensor convention
(``skills/carla-paired-data/references/data-contract.md``):
    - ``ego0_to_camera`` maps 3D points in ``ego(t0)`` (x fwd, y right, z up) to CARLA camera
      sensor coordinates ``[sensor_x, sensor_y, sensor_z]``.
    - Pinhole conversion is ``[sensor_y, -sensor_z, sensor_x]``, then multiplied by native
      ``1600x900`` ``intrinsics`` and normalized to ``[-1, 1]`` for ``F.grid_sample``.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import BEVGridConfig, ModelConfig
from ..data.schema import IMAGE_HEIGHT, IMAGE_WIDTH


class CanonicalBEVLifter(nn.Module):
    """Projects 6-camera visual patch tokens into a fixed ``ego(t0)`` BEV grid."""

    def __init__(
        self,
        in_dim: int,
        latent_dim: int,
        bev_cfg: BEVGridConfig,
        min_depth_m: float = 0.5,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.latent_dim = int(latent_dim)
        self.bev_cfg = bev_cfg
        self.nx = int(bev_cfg.nx)
        self.ny = int(bev_cfg.ny)
        self.nz = len(bev_cfg.z_anchors)
        self.num_tokens = self.nx * self.ny
        self.grid_shape = (self.nx, self.ny)
        self.min_depth_m = float(min_depth_m)

        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, latent_dim),
        )
        self.height_fuse = nn.Linear(latent_dim, latent_dim)
        # Non-affine LayerNorm enforces unit-variance canonical targets and prevents trivial scale collapse.
        self.out_norm = nn.LayerNorm(latent_dim, elementwise_affine=False)

        # Register fixed 3D query points in ego(t0) coordinates: [nx * ny * nz, 4]
        xs = torch.linspace(bev_cfg.x_min, bev_cfg.x_max, self.nx)
        ys = torch.linspace(bev_cfg.y_min, bev_cfg.y_max, self.ny)
        zs = torch.tensor(bev_cfg.z_anchors, dtype=torch.float32)
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")  # [nx, ny, nz]
        ones = torch.ones_like(gx)
        pts = torch.stack([gx, gy, gz, ones], dim=-1).reshape(-1, 4)
        self.register_buffer("grid_points_ego0", pts, persistent=False)

    def forward(
        self,
        patch_features: torch.Tensor,
        intrinsics: torch.Tensor,
        ego0_to_camera: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Lift ``[B, T, V, Hf, Wf, D_in]`` into ``tokens [B, T, nx*ny, D]`` and ``vis [B, T, nx*ny]``."""
        b, t, v, hf, wf, _ = patch_features.shape
        device = patch_features.device

        # Project channel dim first for memory-efficient grid sampling
        feat = self.in_proj(patch_features)  # [B, T, V, Hf, Wf, D]
        feat_2d = feat.permute(0, 1, 2, 5, 3, 4).reshape(b * t * v, self.latent_dim, hf, wf)

        # Geometric projection in fp32 for precision stability under AMP
        pts = self.grid_points_ego0.to(device=device, dtype=torch.float32)  # [N, 4]
        e2c = ego0_to_camera.to(dtype=torch.float32)  # [B, T, V, 4, 4]
        K = intrinsics.to(dtype=torch.float32)  # [B, V, 3, 3]

        p_sensor = torch.einsum("btvij,nj->btvni", e2c[..., :3, :], pts)  # [B, T, V, N, 3]
        # CARLA camera sensor (x fwd, y right, z up) -> pinhole (x right, y down, z fwd)
        x_p = p_sensor[..., 1]
        y_p = -p_sensor[..., 2]
        z_p = p_sensor[..., 0]
        valid_depth = z_p > self.min_depth_m
        z_safe = z_p.clamp(min=self.min_depth_m)

        fx = K[:, None, :, 0, 0].unsqueeze(-1)
        fy = K[:, None, :, 1, 1].unsqueeze(-1)
        cx = K[:, None, :, 0, 2].unsqueeze(-1)
        cy = K[:, None, :, 1, 2].unsqueeze(-1)

        u = fx * (x_p / z_safe) + cx
        v_coord = fy * (y_p / z_safe) + cy

        valid = (
            valid_depth
            & (u >= 0.0)
            & (u <= float(IMAGE_WIDTH - 1))
            & (v_coord >= 0.0)
            & (v_coord <= float(IMAGE_HEIGHT - 1))
        )

        # Normalized [-1, 1] sampling coordinates for F.grid_sample (uniform resize preserves ratio)
        u_norm = 2.0 * (u / float(IMAGE_WIDTH)) - 1.0
        v_norm = 2.0 * (v_coord / float(IMAGE_HEIGHT)) - 1.0
        n_pts = pts.shape[0]
        sample_grid = torch.stack([u_norm, v_norm], dim=-1).reshape(b * t * v, n_pts, 1, 2)

        sampled = F.grid_sample(
            feat_2d.float(),
            sample_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )  # [B*T*V, D, N, 1]
        sampled = sampled.squeeze(-1).permute(0, 2, 1).reshape(b, t, v, self.nx * self.ny, self.nz, self.latent_dim)
        valid_f = valid.reshape(b, t, v, self.nx * self.ny, self.nz, 1).float()

        # Fuse across all visible cameras and height anchors
        summed = (sampled * valid_f).sum(dim=(2, 4))  # [B, T, S, D]
        counts = valid_f.sum(dim=(2, 4))  # [B, T, S, 1]
        bev = summed / counts.clamp(min=1.0)
        vis = counts.squeeze(-1) > 0.5  # [B, T, S]

        bev = self.out_norm(self.height_fuse(bev.to(dtype=feat.dtype)))
        bev = bev * vis.unsqueeze(-1).to(dtype=bev.dtype)
        return bev, vis


class CameraTokenLifter(nn.Module):
    """Ablation A1: Camera-view spatial pooling WITHOUT ``ego(t0)`` geometric canonicalization."""

    def __init__(
        self,
        in_dim: int,
        latent_dim: int,
        num_cameras: int = 6,
        pooled_hw: Tuple[int, int] = (4, 8),
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.latent_dim = int(latent_dim)
        self.num_cameras = int(num_cameras)
        self.pooled_hw = (int(pooled_hw[0]), int(pooled_hw[1]))
        self.num_tokens = self.num_cameras * self.pooled_hw[0] * self.pooled_hw[1]
        self.grid_shape = (self.num_cameras * self.pooled_hw[0], self.pooled_hw[1])

        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, latent_dim),
        )
        self.pool = nn.AdaptiveAvgPool2d(self.pooled_hw)
        self.cam_embed = nn.Parameter(torch.zeros(1, 1, self.num_cameras, 1, latent_dim))
        nn.init.normal_(self.cam_embed, std=0.02)
        self.out_norm = nn.LayerNorm(latent_dim, elementwise_affine=False)

    def forward(
        self,
        patch_features: torch.Tensor,
        intrinsics: torch.Tensor,
        ego0_to_camera: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del intrinsics, ego0_to_camera
        b, t, v, hf, wf, _ = patch_features.shape
        feat = self.in_proj(patch_features)  # [B, T, V, Hf, Wf, D]
        feat_2d = feat.permute(0, 1, 2, 5, 3, 4).reshape(b * t * v, self.latent_dim, hf, wf)
        pooled = self.pool(feat_2d)  # [B*T*V, D, ph, pw]
        tokens = pooled.flatten(2).transpose(1, 2).reshape(b, t, v, -1, self.latent_dim)
        tokens = self.out_norm(tokens + self.cam_embed[:, :, :v])
        tokens = tokens.reshape(b, t, -1, self.latent_dim)
        vis = torch.ones((b, t, tokens.shape[2]), device=tokens.device, dtype=torch.bool)
        return tokens, vis


def build_spatial_lifter(in_dim: int, model_cfg: ModelConfig) -> nn.Module:
    if model_cfg.space_mode == "canonical_bev":
        return CanonicalBEVLifter(in_dim=in_dim, latent_dim=model_cfg.latent_dim, bev_cfg=model_cfg.bev_grid)
    if model_cfg.space_mode == "camera_tokens":
        return CameraTokenLifter(in_dim=in_dim, latent_dim=model_cfg.latent_dim)
    raise ValueError(f"Unsupported space_mode={model_cfg.space_mode!r}")
