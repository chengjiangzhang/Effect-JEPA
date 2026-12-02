"""Reference sanity baselines and the training-free Residual Reuse (Nov 2026) counterfactual baseline."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch

from ..data.actions import DEFAULT_LANE_WIDTH_M
from ..data.schema import FUTURE_STEPS, SAMPLE_DT_S
from ..models.effect_jepa import EffectJEPA
from ..models.readout import LatentReadoutHead


def _constant_velocity_agents(agent_t0_state: np.ndarray, num_branches: int) -> np.ndarray:
    """Extrapolate all agents at constant t0 velocity across all branches: ``[M, K, T, 4]``."""
    k_agents = agent_t0_state.shape[0]
    times = (np.arange(1, FUTURE_STEPS + 1, dtype=np.float32) * SAMPLE_DT_S)[:, None]  # [T, 1]
    pos0 = agent_t0_state[:, None, :2]  # [K, 1, 2]
    vel0 = agent_t0_state[:, None, 2:4]  # [K, 1, 2]
    fut_pos = pos0 + vel0 * times[None, :, :]  # [K, T, 2]
    fut_vel = np.broadcast_to(vel0, (k_agents, FUTURE_STEPS, 2))
    single = np.concatenate([fut_pos, fut_vel], axis=-1)  # [K, T, 4]
    return np.broadcast_to(single[None, :, :, :], (num_branches, k_agents, FUTURE_STEPS, 4)).copy()


def _estimate_safety_from_trajectories(
    ego_xyv: np.ndarray,
    agent_xyv: np.ndarray,
    valid_mask: np.ndarray,
    collision_radius_m: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive collision score and safety cost directly from predicted ego & agent trajectories."""
    m = ego_xyv.shape[0]
    col_score = np.zeros((m,), dtype=np.float32)
    safety_cost = np.zeros((m,), dtype=np.float32)
    valid_idx = np.flatnonzero(valid_mask)
    for b in range(m):
        min_d = 50.0
        for k in valid_idx:
            d = float(np.linalg.norm(ego_xyv[b, :, :2] - agent_xyv[b, k, :, :2], axis=-1).min())
            min_d = min(min_d, d)
        # Higher collision score when minimum center distance approaches collision radius
        col_score[b] = float(1.0 / (1.0 + np.exp((min_d - collision_radius_m) * 1.5)))
        safety_cost[b] = float(10.0 * col_score[b] + 1.0 / (max(min_d, 0.0) + 0.5))
    return col_score, safety_cost


class HistoryOnlyBaseline:
    """B0: Ignores ego action completely; predicts constant-velocity continuation for all 5 branches."""

    name = "history_only"

    def predict_scene(self, sample: Dict[str, Any]) -> Dict[str, np.ndarray]:
        ego_hist = sample["ego_hist_xyv"].numpy() if isinstance(sample["ego_hist_xyv"], torch.Tensor) else sample["ego_hist_xyv"]
        agent_t0 = sample["agent_t0_state"].numpy() if isinstance(sample["agent_t0_state"], torch.Tensor) else sample["agent_t0_state"]
        valid = sample["agent_valid_mask"].numpy() if isinstance(sample["agent_valid_mask"], torch.Tensor) else sample["agent_valid_mask"]
        m = int(sample["actions"].shape[0])

        times = (np.arange(1, FUTURE_STEPS + 1, dtype=np.float32) * SAMPLE_DT_S)[:, None]
        ego_pos0 = ego_hist[-1, :2]
        ego_vel0 = ego_hist[-1, 2:4]
        ego_single = np.concatenate(
            [ego_pos0[None, :] + ego_vel0[None, :] * times, np.broadcast_to(ego_vel0[None, :], (FUTURE_STEPS, 2))],
            axis=-1,
        )
        ego_pred = np.broadcast_to(ego_single[None, :, :], (m, FUTURE_STEPS, 4)).copy()
        ag_pred = _constant_velocity_agents(agent_t0, m)
        col_score, safety_cost = _estimate_safety_from_trajectories(ego_pred, ag_pred, valid)
        return {
            "ego_fut_xyv": ego_pred,
            "agent_fut_xyv": ag_pred,
            "collision_score": col_score,
            "safety_cost": safety_cost,
        }


class ConstantVelocityNonReactiveBaseline:
    """B1: Executes open-loop planned ego kinematics while keeping all NPCs/pedestrians non-reactive."""

    name = "const_vel_non_reactive"

    def predict_scene(self, sample: Dict[str, Any]) -> Dict[str, np.ndarray]:
        actions = sample["actions"].numpy() if isinstance(sample["actions"], torch.Tensor) else sample["actions"]
        agent_t0 = sample["agent_t0_state"].numpy() if isinstance(sample["agent_t0_state"], torch.Tensor) else sample["agent_t0_state"]
        valid = sample["agent_valid_mask"].numpy() if isinstance(sample["agent_valid_mask"], torch.Tensor) else sample["agent_valid_mask"]
        m = actions.shape[0]

        # Open-loop planned progress (col 2 * 60m), lateral offset (col 3 * 3.5m), speed (col 0 * 15m/s)
        ego_pred = np.zeros((m, FUTURE_STEPS, 4), dtype=np.float32)
        for b in range(m):
            speed = actions[b, :, 0] * 15.0
            ds = actions[b, :, 2] * 60.0
            lat = actions[b, :, 3] * DEFAULT_LANE_WIDTH_M
            ego_pred[b, :, 0] = ds
            ego_pred[b, :, 1] = lat
            ego_pred[b, :, 2] = speed
            # Approximate lateral velocity via finite differences
            dlat = np.diff(np.concatenate([[0.0], lat])) / SAMPLE_DT_S
            ego_pred[b, :, 3] = dlat

        ag_pred = _constant_velocity_agents(agent_t0, m)
        col_score, safety_cost = _estimate_safety_from_trajectories(ego_pred, ag_pred, valid)
        return {
            "ego_fut_xyv": ego_pred,
            "agent_fut_xyv": ag_pred,
            "collision_score": col_score,
            "safety_cost": safety_cost,
        }


class OracleGTBaseline:
    """B2: Returns ground truth (sanity check that L1/L3=0 and L2/L4 reach metric ceiling)."""

    name = "oracle_gt"

    def predict_scene(self, sample: Dict[str, Any]) -> Dict[str, np.ndarray]:
        def _np(x: Any) -> np.ndarray:
            return x.numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

        return {
            "ego_fut_xyv": _np(sample["ego_fut_xyv"]),
            "agent_fut_xyv": _np(sample["agent_fut_xyv"]),
            "collision_score": _np(sample["branch_collision"]),
            "safety_cost": _np(sample["branch_safety_cost"]),
        }


class ResidualReuseCounterfactualWrapper:
    """Training-free Residual Reuse (Nov 2026, Counterfactual World Models) baseline for Protocol B.

    Given a standard single-branch JEPA world model ``f(H, a)`` and an observed factual branch
    ``(a_0, Z_target(a_0))``, estimates counterfactual latent futures via additive residual reuse:
        ``Z_hat_RR(a_k) = Z_target(a_0) + (f(H, a_k) - f(H, a_0))``
    """

    name = "residual_reuse"

    def __init__(self, jepa: EffectJEPA, readout: LatentReadoutHead, factual_branch_idx: int = 0) -> None:
        self.jepa = jepa
        self.readout = readout
        self.factual_branch_idx = int(factual_branch_idx)

    @torch.no_grad()
    def predict_batch(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        out = self.jepa.forward_paired(batch, protocol="protocol_a")
        z_pred = out["z_pred"]
        z_target = out["z_target"]
        assert z_pred is not None and z_target is not None

        f0 = self.factual_branch_idx
        factual_residual = z_target[:, f0 : f0 + 1] - z_pred[:, f0 : f0 + 1]  # [B, 1, T, S, D]
        z_rr = z_pred + factual_residual  # [B, M, T, S, D]

        decoded = self.readout(
            z_rr,
            batch["ego_hist_xyv"],
            batch["agent_t0_state"],
            batch["agent_valid_mask"],
        )
        return {
            "z_pred": z_rr,
            "z_target": z_target,
            "vis_mask": out["vis_mask"],
            "ego_fut_xyv": decoded["ego_fut_xyv"],
            "agent_fut_xyv": decoded["agent_fut_xyv"],
            "collision_score": torch.sigmoid(decoded["collision_logit"]),
            "safety_cost": decoded["safety_cost"],
        }
