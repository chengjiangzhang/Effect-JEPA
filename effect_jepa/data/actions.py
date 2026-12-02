"""Strictly leakage-free ego action conditioning for CARLA-Paired branches.

Hard guarantee:
    Action tensors depend ONLY on frozen ``spec.json`` parameters and measured ``t0``
    ego speed (``t <= 0``). They NEVER read future states (``t > 0``), future controls,
    collision logs, or actual ``yield_wait`` release times.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Dict, Tuple

import numpy as np

from .schema import FUTURE_STEPS, SAMPLE_DT_S

ACTION_KINDS: Tuple[str, ...] = (
    "maintain",
    "nominal",
    "longitudinal",
    "lane_change",
    "stop_hold",
    "yield_wait",
    "commit_go",
)
ACTION_KIND_TO_INDEX: Dict[str, int] = {k: i for i, k in enumerate(ACTION_KINDS)}

STATIC_ACTION_DIM: int = len(ACTION_KINDS) + 13  # 7 one-hot + 13 continuous/bool = 20
SEQUENCE_ACTION_DIM: int = 5  # [speed, accel, ds, lat_offset, active_flag]
ACTION_STEP_DIM: int = STATIC_ACTION_DIM + SEQUENCE_ACTION_DIM  # 25

DEFAULT_LANE_WIDTH_M: float = 3.5
DEFAULT_STOP_RESPONSE_TIME_S: float = 0.75


@dataclass(frozen=True)
class ActionEncoding:
    branch_name: str
    kind: str
    static_vec: np.ndarray  # [20], float32
    sequence: np.ndarray  # [8, 5], float32
    profile_signature: str

    def to_step_tensor(self) -> np.ndarray:
        """Return per-future-step action tensor of shape ``[FUTURE_STEPS, ACTION_STEP_DIM]``."""
        tiled_static = np.broadcast_to(self.static_vec[None, :], (self.sequence.shape[0], self.static_vec.shape[0]))
        return np.concatenate([self.sequence, tiled_static], axis=-1).astype(np.float32, copy=False)


def _longitudinal_target(profile: Dict[str, Any], t_s: float, v0: float) -> float:
    """Exact mirror of ``ego_decisions.longitudinal_target`` (open-loop)."""
    onset = float(profile.get("onset_s", 0.0))
    elapsed = max(0.0, t_s - onset)
    accel = float(profile.get("acceleration_m_s2", 0.0))
    floor = min(v0, float(profile.get("min_target_speed_m_s", 0.0)))
    if accel < 0.0:
        return max(floor, v0 + accel * elapsed)
    cap = float(profile.get("speed_increase_cap_m_s", 0.0))
    return v0 + min(accel * elapsed, cap)


def _stop_speed_target(distance_remaining_m: float, decel: float, response_time_s: float) -> float:
    """Exact mirror of ``ego_decisions.stop_target``."""
    a = max(float(decel), 0.5)
    tau = max(float(response_time_s), 0.0)
    offset = a * tau
    return max(0.0, math.sqrt(offset * offset + 2.0 * a * max(0.0, distance_remaining_m)) - offset)


def _deadline_stop_speed(
    t_s: float,
    onset_s: float,
    deadline_s: float,
    v0: float,
    decel: float,
    response_time_s: float,
) -> float:
    """Mirror of ``ego_decisions.deadline_stop_target`` capped at [0, v0]."""
    if t_s < onset_s:
        return v0
    zero_t = max(onset_s + 1e-3, deadline_s - response_time_s)
    if t_s >= zero_t:
        return 0.0
    rem = zero_t - t_s
    return min(v0, max(0.0, decel * rem))


def _estimate_ego_t0_station_m(spec: Dict[str, Any], v0: float) -> float:
    """Estimate ego's route station at ``t0`` purely from static spec (no future state)."""
    t0_plan = spec.get("measured_t0_plan")
    if isinstance(t0_plan, dict):
        for key in ("ego_route_s", "ego_station_m"):
            if key in t0_plan and t0_plan[key] is not None:
                return float(t0_plan[key])
        ego_meas = t0_plan.get("ego")
        if isinstance(ego_meas, dict):
            for key in ("route_s", "station_m"):
                if key in ego_meas and ego_meas[key] is not None:
                    return float(ego_meas[key])
    ego_spec = spec.get("vehicles", [{}])[0]
    spawn_s = float(ego_spec.get("spawn_route_s", 0.0))
    fork_s = float(spec.get("fork", {}).get("time_s", 2.0))
    init_v = float(ego_spec.get("initial_speed_mps", v0))
    return spawn_s + 0.5 * (init_v + v0) * max(fork_s, 0.0)


def _open_loop_kinematic_curve(
    profile: Dict[str, Any],
    nominal_policy: Dict[str, Any],
    v0: float,
    stop_dist_t0_m: float,
    future_steps: int = FUTURE_STEPS,
    dt_s: float = SAMPLE_DT_S,
) -> np.ndarray:
    """Deterministically integrate open-loop intended speed, accel, progress, and lateral offset.

    Crucially, for ``yield_wait`` and ``nominal`` this integrates ONLY the ``t0``-known policy
    intent (approach/stop envelope or nominal cruise target), never peeking at NPC clearing times.
    """
    kind = str(profile["kind"])
    onset = float(profile.get("onset_s", 0.0))
    tau = float(profile.get("response_time_s", nominal_policy.get("response_time_s", DEFAULT_STOP_RESPONSE_TIME_S)))
    comf_decel = float(
        profile.get(
            "comfortable_deceleration_m_s2",
            nominal_policy.get("comfortable_deceleration_m_s2", 4.5),
        )
    )
    nominal_v = float(nominal_policy.get("desired_speed_m_s", max(v0, 1.0)))
    nominal_a = float(nominal_policy.get("idm", {}).get("max_acceleration", 1.5))

    lane_dir = 0.0
    if kind == "lane_change":
        direction = profile.get("direction")
        lane_dir = -1.0 if direction == "left" else (1.0 if direction == "right" else 0.0)
    lane_dur = max(float(profile.get("duration_s", 2.2)), 0.1)

    seq = np.zeros((future_steps, SEQUENCE_ACTION_DIM), dtype=np.float32)
    cur_v = float(max(v0, 0.0))
    cum_ds = 0.0
    substeps = 10
    sub_dt = dt_s / substeps

    for step in range(future_steps):
        prev_v = cur_v
        step_t_end = (step + 1) * dt_s
        for sub in range(substeps):
            t_now = step * dt_s + (sub + 1) * sub_dt
            if kind == "maintain":
                target_v = v0
            elif kind == "nominal":
                target_v = nominal_v
            elif kind == "longitudinal":
                target_v = _longitudinal_target(profile, t_now, v0)
            elif kind == "commit_go":
                if t_now < onset:
                    rem = max(0.0, stop_dist_t0_m - cum_ds)
                    target_v = min(v0, _stop_speed_target(rem, comf_decel, tau))
                else:
                    target_v = _longitudinal_target(profile, t_now, v0)
            elif kind == "lane_change":
                target_v = v0
            elif kind in ("stop_hold", "yield_wait"):
                if t_now < onset:
                    target_v = v0
                else:
                    rem = max(0.0, stop_dist_t0_m - cum_ds)
                    spatial_v = _stop_speed_target(rem, comf_decel, tau)
                    if "stop_deadline_s" in profile:
                        time_v = _deadline_stop_speed(
                            t_now, onset, float(profile["stop_deadline_s"]), v0, comf_decel, tau
                        )
                        target_v = min(spatial_v, time_v)
                    else:
                        target_v = spatial_v
            else:
                target_v = v0

            # Smooth first-order actuator bound
            dv = target_v - cur_v
            max_dv = (nominal_a if dv >= 0.0 else max(comf_decel, 4.5)) * sub_dt
            cur_v = max(0.0, cur_v + max(-max_dv, min(max_dv, dv)))
            cum_ds += cur_v * sub_dt

        accel_est = (cur_v - prev_v) / dt_s
        if kind == "lane_change" and step_t_end >= onset:
            prog = min(1.0, max(0.0, (step_t_end - onset) / lane_dur))
            lat_offset = lane_dir * DEFAULT_LANE_WIDTH_M * 0.5 * (1.0 - math.cos(math.pi * prog))
        else:
            lat_offset = 0.0

        active = 1.0 if (step_t_end >= onset and kind != "maintain") else 0.0
        seq[step] = np.array(
            [
                cur_v / 15.0,
                np.clip(accel_est / 6.0, -1.5, 1.5),
                cum_ds / 60.0,
                lat_offset / DEFAULT_LANE_WIDTH_M,
                active,
            ],
            dtype=np.float32,
        )
    return seq


def encode_branch_action(
    spec: Dict[str, Any],
    branch_name: str,
    measured_t0_speed_m_s: float,
    future_steps: int = FUTURE_STEPS,
    dt_s: float = SAMPLE_DT_S,
) -> ActionEncoding:
    """Encode a branch's action strictly from frozen ``spec`` + ``t0`` speed (zero future leakage)."""
    action_cfg = spec.get("action", {})
    profiles = action_cfg.get("profiles")
    nominal_policy = action_cfg.get("nominal_policy", {})

    if isinstance(profiles, dict) and branch_name in profiles:
        profile = dict(profiles[branch_name])
    else:
        # Fallback for minimal/legacy specs without v2 profiles
        profile = {"kind": "maintain" if branch_name == "maintain" else "nominal"}

    kind = str(profile.get("kind", "maintain"))
    if kind not in ACTION_KIND_TO_INDEX:
        raise ValueError(f"Unsupported action kind {kind!r} for branch {branch_name!r}")

    v0 = float(max(measured_t0_speed_m_s, 0.0))
    ego_t0_s = _estimate_ego_t0_station_m(spec, v0)
    if "stop_route_s" in profile and profile["stop_route_s"] is not None:
        stop_margin = float(profile.get("stop_margin_m", 0.0))
        stop_dist_m = max(0.0, float(profile["stop_route_s"]) - stop_margin - ego_t0_s)
    else:
        stop_dist_m = 60.0

    one_hot = np.zeros(len(ACTION_KINDS), dtype=np.float32)
    one_hot[ACTION_KIND_TO_INDEX[kind]] = 1.0

    direction = profile.get("direction")
    lane_dir = -1.0 if direction == "left" else (1.0 if direction == "right" else 0.0)
    hold_or_timeout = float(profile.get("hold_until_s", profile.get("timeout_s", 0.0)))
    stop_deadline = float(profile.get("stop_deadline_s", 0.0))
    respect_signals = 1.0 if profile.get("respect_signals", kind != "commit_go") else 0.0
    has_yield = 1.0 if (kind == "yield_wait" or profile.get("wait_for_roles")) else 0.0

    cont = np.array(
        [
            float(profile.get("onset_s", 0.0)) / 4.0,
            float(profile.get("acceleration_m_s2", 0.0)) / 6.0,
            float(profile.get("speed_increase_cap_m_s", 0.0)) / 10.0,
            float(profile.get("min_target_speed_m_s", 0.0)) / 15.0,
            stop_deadline / 4.0,
            min(stop_dist_m, 60.0) / 60.0,
            hold_or_timeout / 4.0,
            float(profile.get("release_gap_s", 0.0)) / 5.0,
            lane_dir,
            float(profile.get("duration_s", 0.0)) / 4.0,
            respect_signals,
            has_yield,
            v0 / 15.0,
        ],
        dtype=np.float32,
    )
    static_vec = np.concatenate([one_hot, cont], axis=0)
    sequence = _open_loop_kinematic_curve(
        profile=profile,
        nominal_policy=nominal_policy,
        v0=v0,
        stop_dist_t0_m=stop_dist_m,
        future_steps=future_steps,
        dt_s=dt_s,
    )

    executable = {
        k: v
        for k, v in profile.items()
        if k not in ("description", "label", "risk_label", "risk_condition", "risk_conditions")
    }
    signature = json.dumps(executable, sort_keys=True)
    return ActionEncoding(
        branch_name=branch_name,
        kind=kind,
        static_vec=static_vec,
        sequence=sequence,
        profile_signature=signature,
    )
