"""Tests for 4-layer causal metrics (L1-L4) and end-to-end Stage-1 + Stage-2 CPU smoke training."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from effect_jepa.config import ExperimentConfig
from effect_jepa.data.dataset import PairedSceneDataset, collate_paired_scenes
from effect_jepa.eval.evaluate import evaluate_jepa_model, evaluate_sanity_baseline
from effect_jepa.eval.metrics import evaluate_scene_prediction
from effect_jepa.models.effect_jepa import EffectJEPA
from effect_jepa.models.readout import LatentReadoutHead
from effect_jepa.train.train_jepa import run_training
from effect_jepa.train.train_readout import run_readout_training


def test_four_layer_metrics_sanity_ordering(synthetic_dataset: dict[str, Path]) -> None:
    ds = PairedSceneDataset(synthetic_dataset["dataset"], split="train", load_visuals=False, max_agents=4)
    oracle = evaluate_sanity_baseline("oracle_gt", ds, protocol="protocol_a")["overall_360"]
    hist = evaluate_sanity_baseline("history_only", ds, protocol="protocol_a")["overall_360"]
    cv = evaluate_sanity_baseline("const_vel_non_reactive", ds, protocol="protocol_a")["overall_360"]

    # Oracle achieves exact ceiling
    assert oracle["L1_ego"]["ego_ade_m"] == 0.0
    assert oracle["L2_reactive"]["reactive_delta_mae_m"] == 0.0
    assert oracle["L2_reactive"]["effect_strength_acc"] == 1.0
    assert oracle["L3_invariance"]["unrelated_max_drift_m"] == 0.0
    assert oracle["L4_decision"]["traj_matching_top1_acc"] == 1.0
    assert oracle["L4_decision"]["safety_top1_regret"] == 0.0

    # History-only collapses to chance 5-way matching (0.2) and worse L1 than open-loop CV
    assert np.isclose(hist["L4_decision"]["traj_matching_top1_acc"], 0.2, atol=1e-6)
    assert cv["L1_ego"]["ego_ade_m"] < hist["L1_ego"]["ego_ade_m"]

    # Injecting fake cross-branch drift on unrelated_roles must be caught by L3
    sample = ds[0]
    gt = {k: (v.numpy() if isinstance(v, torch.Tensor) else v) for k, v in sample.items()}
    pred = {
        "ego_fut_xyv": gt["ego_fut_xyv"].copy(),
        "agent_fut_xyv": gt["agent_fut_xyv"].copy(),
        "collision_score": gt["branch_collision"].copy(),
        "safety_cost": gt["branch_safety_cost"].copy(),
    }
    unrel_idx = int(np.flatnonzero(gt["agent_unrelated_mask"])[0])
    pred["agent_fut_xyv"][1, unrel_idx, :, 0] += 3.0
    row = evaluate_scene_prediction(gt, pred)
    assert max(row["unrelated_max_drifts"]) >= 2.99


def test_end_to_end_cpu_train_readout_and_eval_smoke(
    synthetic_dataset: dict[str, Path], tiny_cfg: ExperimentConfig, tmp_path: Path
) -> None:
    out_stage1 = tmp_path / "stage1"
    tr_summary = run_training(
        cfg=tiny_cfg,
        dataset_root=synthetic_dataset["dataset"],
        feature_cache_dir=synthetic_dataset["cache"],
        out_dir=out_stage1,
        train_split="train",
        val_split="validation",
        device_str="cpu",
    )
    best_ckpt = Path(tr_summary["best_ckpt"])
    assert best_ckpt.is_file()

    out_stage2 = tmp_path / "stage2"
    ro_summary = run_readout_training(
        cfg=tiny_cfg,
        jepa_ckpt=best_ckpt,
        dataset_root=synthetic_dataset["dataset"],
        feature_cache_dir=synthetic_dataset["cache"],
        out_dir=out_stage2,
        train_split="train",
        val_split="validation",
        device_str="cpu",
    )
    ro_ckpt = Path(ro_summary["readout_best_ckpt"])
    assert ro_ckpt.is_file()

    # Evaluate on validation set under Protocol A and Protocol B (Residual Reuse)
    val_ds = PairedSceneDataset(
        synthetic_dataset["dataset"], split="validation", feature_cache_dir=synthetic_dataset["cache"], max_agents=4
    )
    loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_paired_scenes)
    jepa = EffectJEPA(tiny_cfg)
    jepa.load_state_dict(torch.load(best_ckpt, map_location="cpu", weights_only=True)["model"])
    readout = LatentReadoutHead(latent_dim=tiny_cfg.model.latent_dim, future_steps=8, history_steps=5)
    readout.load_state_dict(torch.load(ro_ckpt, map_location="cpu", weights_only=True)["readout"])

    rep_a = evaluate_jepa_model(jepa, readout, loader, torch.device("cpu"), protocol="protocol_a")
    rep_b = evaluate_jepa_model(jepa, readout, loader, torch.device("cpu"), protocol="protocol_b", use_residual_reuse=True)
    assert rep_a["overall_360"]["scene_count"] == 1
    assert rep_b["overall_360"]["scene_count"] == 1
    assert rep_a["overall_360"]["L4_decision"]["latent_matching_top1_acc"] is not None
