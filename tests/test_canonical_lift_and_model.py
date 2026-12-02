"""Tests for CARLA canonical BEV lifting, Effect-JEPA ablations, losses, and Residual Reuse."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from effect_jepa.config import ExperimentConfig
from effect_jepa.data.dataset import PairedSceneDataset, collate_paired_scenes
from effect_jepa.eval.baselines import ResidualReuseCounterfactualWrapper
from effect_jepa.models.canonical_lift import CanonicalBEVLifter
from effect_jepa.models.effect_jepa import EffectJEPA
from effect_jepa.models.losses import EffectJEPALoss
from effect_jepa.models.readout import LatentReadoutHead


def test_canonical_bev_lifter_carla_projection_geometry(synthetic_dataset: dict[str, Path], tiny_cfg: ExperimentConfig) -> None:
    ds = PairedSceneDataset(synthetic_dataset["dataset"], split="train", feature_cache_dir=synthetic_dataset["cache"], max_agents=4)
    batch = collate_paired_scenes([ds[0]])
    lifter = CanonicalBEVLifter(in_dim=32, latent_dim=32, bev_cfg=tiny_cfg.model.bev_grid)

    tokens, vis = lifter(batch["history_features"], batch["intrinsics"], batch["history_ego0_to_camera"])
    assert tokens.shape == (1, 5, 8 * 6, 32)
    assert vis.shape == (1, 5, 8 * 6)
    # 360-degree 6-camera rig should see the majority of BEV cells around ego(t0)
    assert vis.float().mean().item() > 0.7
    assert torch.isfinite(tokens).all()


def test_effect_jepa_modes_ema_and_gradients(synthetic_dataset: dict[str, Path], tiny_cfg: ExperimentConfig) -> None:
    ds = PairedSceneDataset(synthetic_dataset["dataset"], split="train", feature_cache_dir=synthetic_dataset["cache"], max_agents=4)
    batch = collate_paired_scenes([ds[0], ds[1]])

    for space_mode, pred_mode, proto_mode, abd in [
        ("canonical_bev", "base_plus_effect", "protocol_a", False),
        ("camera_tokens", "base_plus_effect", "protocol_a", False),
        ("canonical_bev", "monolithic", "protocol_a", False),
        ("canonical_bev", "base_plus_effect", "protocol_b", True),
    ]:
        cfg = copy.deepcopy(tiny_cfg)
        cfg.model.space_mode = space_mode
        cfg.model.predictor_mode = pred_mode
        cfg.model.protocol_mode = proto_mode
        cfg.model.predictor.abduction_context = abd

        model = EffectJEPA(cfg)
        # Target lifter parameters must strictly remain stop-gradient
        assert all(not p.requires_grad for p in model.target_lifter.parameters())

        criterion = EffectJEPALoss(cfg.loss)
        out = model.forward_paired(batch)
        losses = criterion(
            z_pred=out["z_pred"],
            z_target=out["z_target"],
            vis_mask=out["vis_mask"],
            delta_effect=out["delta_effect"],
            z_repeat_target=out["z_repeat_target"],
        )
        assert torch.isfinite(losses["loss"]).all()
        losses["loss"].backward()

        # Verify gradients reach online lifter & predictor but NOT target_lifter
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.predictor.parameters())
        assert all(p.grad is None for p in model.target_lifter.parameters())

        # EMA update moves target_lifter smoothly
        with torch.no_grad():
            for p in model.lifter.parameters():
                p.add_(0.1)
        before = next(model.target_lifter.parameters()).clone()
        model.update_target_lifter(momentum=0.5)
        after = next(model.target_lifter.parameters())
        assert not torch.allclose(before, after)


def test_residual_reuse_wrapper_exact_factual_branch(synthetic_dataset: dict[str, Path], tiny_cfg: ExperimentConfig) -> None:
    ds = PairedSceneDataset(synthetic_dataset["dataset"], split="train", feature_cache_dir=synthetic_dataset["cache"], max_agents=4)
    batch = collate_paired_scenes([ds[0]])
    jepa = EffectJEPA(tiny_cfg).eval()
    readout = LatentReadoutHead(latent_dim=tiny_cfg.model.latent_dim, future_steps=8, history_steps=5).eval()

    rr = ResidualReuseCounterfactualWrapper(jepa, readout, factual_branch_idx=0)
    out = rr.predict_batch(batch)
    # By construction, Residual Reuse reproduces branch 0 target exactly
    torch.testing.assert_close(out["z_pred"][:, 0], out["z_target"][:, 0], atol=1e-5, rtol=1e-5)
    assert out["ego_fut_xyv"].shape == (1, 5, 8, 4)
    assert out["agent_fut_xyv"].shape == (1, 5, 4, 8, 4)
