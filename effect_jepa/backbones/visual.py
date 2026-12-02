"""Frozen visual encoders for Effect-JEPA: V-JEPA 2 (default), DINOv2, and Dummy test encoder.

Critical causality guarantee for V-JEPA 2:
    V-JEPA 2 applies bidirectional temporal attention across any multi-frame clip fed in one pass.
    To prevent future frames (t > 0) from leaking into history tokens (t <= 0), we encode each
    timestamp ``t`` using a strictly causal 2-frame tubelet pair ``[frame_{max(0, t-1)}, frame_t]``.
    Because V-JEPA 2 uses ``tubelet_size = 2``, each causal pair emits exactly 1 temporal slice
    of spatial patches ``(Hf, Wf, D)`` capturing local 0.5 s motion with zero future leakage.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from ..config import BackboneConfig


class VisualBackbone(nn.Module):
    """Abstract frozen 6-camera frame encoder emitting spatial patch grids ``[B, T, Cams, Hf, Wf, D]``."""

    def __init__(self, feature_dim: int, patch_grid: Tuple[int, int]) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.patch_grid = (int(patch_grid[0]), int(patch_grid[1]))

    def encode_causal_video(self, images: torch.Tensor) -> torch.Tensor:
        """Encode ``images`` of shape ``[B, T, V, 3, H, W]`` into ``[B, T, V, Hf, Wf, D]``."""
        raise NotImplementedError


class DummyVisualBackbone(VisualBackbone):
    """Lightweight deterministic encoder for CPU unit tests (no HuggingFace weights needed)."""

    def __init__(self, feature_dim: int = 64, patch_grid: Tuple[int, int] = (8, 8)) -> None:
        super().__init__(feature_dim=feature_dim, patch_grid=patch_grid)
        self.pool = nn.AdaptiveAvgPool2d(self.patch_grid)
        self.proj = nn.Conv2d(3, feature_dim, kernel_size=1)
        for param in self.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def encode_causal_video(self, images: torch.Tensor) -> torch.Tensor:
        b, t, v, c, h, w = images.shape
        flat = images.reshape(b * t * v, c, h, w)
        pooled = self.pool(flat)
        feat = self.proj(pooled).permute(0, 2, 3, 1)  # [B*T*V, Hf, Wf, D]
        return feat.reshape(b, t, v, self.patch_grid[0], self.patch_grid[1], self.feature_dim)


class VJEPA2Backbone(VisualBackbone):
    """Frozen V-JEPA 2 ViT backbone loaded via HuggingFace ``transformers``."""

    def __init__(self, model_id: str, feature_dim: int = 1024, patch_grid: Tuple[int, int] = (16, 16)) -> None:
        super().__init__(feature_dim=feature_dim, patch_grid=patch_grid)
        from transformers import AutoModel

        self.model_id = model_id
        self.encoder = AutoModel.from_pretrained(model_id)
        self.encoder.eval()
        for param in self.encoder.parameters():
            param.requires_grad_(False)
        hidden = getattr(self.encoder.config, "hidden_size", feature_dim)
        self.feature_dim = int(hidden)

    @torch.no_grad()
    def encode_causal_video(self, images: torch.Tensor) -> torch.Tensor:
        """Strictly causal encoding: timestamp ``t`` sees only ``[frame_{max(0, t-1)}, frame_t]``."""
        b, t, v, c, h, w = images.shape
        outputs = []
        for step in range(t):
            prev_step = max(0, step - 1)
            # Pair shape: [B*V, 2, 3, H, W] (V-JEPA 2 tubelet_size=2 -> 1 temporal token slice)
            pair = torch.stack([images[:, prev_step], images[:, step]], dim=2)  # [B, V, 2, 3, H, W]
            pair_flat = pair.reshape(b * v, 2, c, h, w)
            res = self.encoder(pixel_values_videos=pair_flat)
            tokens = res.last_hidden_state  # [B*V, N_patches, D]
            n_patches = tokens.shape[1]
            hf, wf = self.patch_grid
            if n_patches != hf * wf:
                side = int(math.isqrt(n_patches))
                if side * side == n_patches:
                    hf, wf = side, side
                else:
                    raise ValueError(f"V-JEPA 2 returned {n_patches} patches; expected {hf * wf}")
            grid = tokens.reshape(b, v, hf, wf, self.feature_dim)
            outputs.append(grid)
        return torch.stack(outputs, dim=1)  # [B, T, V, Hf, Wf, D]


class DINOv2Backbone(VisualBackbone):
    """Frozen DINOv2 ViT backbone loaded via HuggingFace ``transformers``."""

    def __init__(self, model_id: str, feature_dim: int = 1024, patch_grid: Tuple[int, int] = (16, 16)) -> None:
        super().__init__(feature_dim=feature_dim, patch_grid=patch_grid)
        from transformers import AutoModel

        self.model_id = model_id
        self.encoder = AutoModel.from_pretrained(model_id)
        self.encoder.eval()
        for param in self.encoder.parameters():
            param.requires_grad_(False)
        hidden = getattr(self.encoder.config, "hidden_size", feature_dim)
        self.feature_dim = int(hidden)
        self.num_register_tokens = int(getattr(self.encoder.config, "num_register_tokens", 0))

    @torch.no_grad()
    def encode_causal_video(self, images: torch.Tensor) -> torch.Tensor:
        """Frame-independent DINOv2 encoding (inherently causal)."""
        b, t, v, c, h, w = images.shape
        flat = images.reshape(b * t * v, c, h, w)
        res = self.encoder(pixel_values=flat)
        tokens = res.last_hidden_state[:, 1 + self.num_register_tokens :, :]  # strip CLS + registers
        n_patches = tokens.shape[1]
        hf, wf = self.patch_grid
        if n_patches != hf * wf:
            side = int(math.isqrt(n_patches))
            if side * side == n_patches:
                hf, wf = side, side
            else:
                raise ValueError(f"DINOv2 returned {n_patches} patches; expected {hf * wf}")
        return tokens.reshape(b, t, v, hf, wf, self.feature_dim)


def build_visual_backbone(cfg: BackboneConfig) -> VisualBackbone:
    """Instantiate the configured frozen visual encoder."""
    name = cfg.name.lower()
    if name == "vjepa2":
        return VJEPA2Backbone(cfg.model_id, feature_dim=cfg.feature_dim, patch_grid=cfg.patch_grid)
    if name == "dinov2":
        return DINOv2Backbone(cfg.model_id, feature_dim=cfg.feature_dim, patch_grid=cfg.patch_grid)
    if name == "dummy":
        return DummyVisualBackbone(feature_dim=cfg.feature_dim, patch_grid=cfg.patch_grid)
    raise ValueError(f"Unsupported visual backbone {cfg.name!r}; expected vjepa2, dinov2, or dummy")
