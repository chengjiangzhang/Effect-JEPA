"""Pytest fixtures creating authentic synthetic CARLA-Paired published datasets + cached features."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image
import pytest
import torch

from effect_jepa.config import (
    BackboneConfig,
    BEVGridConfig,
    DataConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    PredictorConfig,
    ReadoutConfig,
    TrainConfig,
)
from effect_jepa.data.schema import (
    CAMERA_NAMES,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    PHYSICS_STEPS,
    QA_ONLY_BRANCH,
    SAMPLE_PHYSICS_INDICES,
    SAMPLE_STEPS,
)


def _camera_intrinsics(fov_deg: float, width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT) -> np.ndarray:
    fx = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    return np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _ego_to_camera_matrix(tx: float, ty: float, tz: float, yaw_deg: float) -> np.ndarray:
    """Return transform mapping point in ego coords -> CARLA camera sensor coords."""
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    # Camera-to-ego rotation around Z (CARLA yaw)
    r_c2e = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    c2e = np.eye(4, dtype=np.float64)
    c2e[:3, :3] = r_c2e
    c2e[:3, 3] = [tx, ty, tz]
    return np.linalg.inv(c2e)


CAMERA_RIG = [
    ("CAM_FRONT", 0.8, 0.0, 1.6, 0.0, 70.0),
    ("CAM_FRONT_LEFT", 0.27, -0.55, 1.6, -55.0, 70.0),
    ("CAM_FRONT_RIGHT", 0.27, 0.55, 1.6, 55.0, 70.0),
    ("CAM_BACK", -2.0, 0.0, 1.6, 180.0, 110.0),
    ("CAM_BACK_LEFT", -0.32, -0.55, 1.6, -110.0, 70.0),
    ("CAM_BACK_RIGHT", -0.32, 0.55, 1.6, 110.0, 70.0),
]


def create_synthetic_scene(
    root: Path,
    scene_id: str,
    base_scene_id: str,
    template: str = "pedestrian_straight",
    npc_style: str = "normal",
    weather: str = "daylight",
    write_images: bool = False,
    feature_cache_dir: Path | None = None,
    feature_dim: int = 32,
    patch_hw: tuple[int, int] = (4, 4),
) -> None:
    """Write one synthetic CARLA-Paired scene matching ``publish_dataset.py`` + ``export_common.py``."""
    scene_dir = root / scene_id
    branches = ["maintain", "brake", "accelerate", "stop_hold", "yield_wait"]
    all_branches = branches + [QA_ONLY_BRANCH]
    vehicle_roles = ["ego", "npc_reactive", "npc_unrelated"]
    ped_roles = ["ped_main"]

    spec = {
        "scene_id": scene_id,
        "base_scene_id": base_scene_id,
        "template": template,
        "npc_style": npc_style,
        "weather_variant_id": weather,
        "map_name": "Town05",
        "branches": all_branches,
        "vehicle_roles": vehicle_roles,
        "vehicles": [
            {"role": "ego", "spawn_route_s": 10.0, "initial_speed_mps": 8.0},
            {"role": "npc_reactive", "spawn_route_s": 30.0, "initial_speed_mps": 6.0},
            {"role": "npc_unrelated", "spawn_route_s": 60.0, "initial_speed_mps": 7.0},
        ],
        "pedestrians": [{"role": "ped_main"}],
        "fork": {"time_s": 2.0},
        "response_contract": {"unrelated_roles": ["npc_unrelated"]},
        "action": {
            "profile_version": 2,
            "schema_version": 2,
            "profile_order": branches,
            "available_lane_change_directions": [],
            "conflicts": [{"id": "c0", "ego_entry_s": 40.0, "ego_exit_s": 46.0, "participants": [{"role": "ped_main", "entry_s": 2.0, "exit_s": 6.0}]}],
            "nominal_policy": {
                "desired_speed_m_s": 8.0,
                "idm": {"max_acceleration": 1.5, "comfortable_brake": 2.5, "time_headway": 1.5, "minimum_gap": 2.0},
                "release_gap_s": 2.0,
                "comfortable_deceleration_m_s2": 4.5,
                "response_time_s": 0.75,
                "respect_signals": True,
            },
            "profiles": {
                "maintain": {"kind": "maintain", "onset_s": 0.0},
                "brake": {"kind": "longitudinal", "onset_s": 0.0, "acceleration_m_s2": -3.5, "speed_increase_cap_m_s": 0.0, "min_target_speed_m_s": 1.0},
                "accelerate": {"kind": "longitudinal", "onset_s": 0.0, "acceleration_m_s2": 2.0, "speed_increase_cap_m_s": 5.0, "min_target_speed_m_s": 0.0},
                "stop_hold": {"kind": "stop_hold", "onset_s": 0.0, "stop_route_s": 39.0, "stop_deadline_s": 2.5, "hold_until_s": 4.0, "comfortable_deceleration_m_s2": 6.0},
                "yield_wait": {"kind": "yield_wait", "onset_s": 0.0, "stop_route_s": 39.0, "stop_deadline_s": 3.5, "timeout_s": 4.0, "release_gap_s": 2.0, "conflict_id": "c0", "comfortable_deceleration_m_s2": 4.5},
            },
        },
    }
    scene_dir.mkdir(parents=True, exist_ok=True)
    (scene_dir / "spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

    frame = {
        "reference_branch": "maintain",
        "t0_physics_index": 40,
        "world_to_ego0": np.eye(4).tolist(),
        "ego0_to_world": np.eye(4).tolist(),
        "model_branches": branches,
        "qa_only_branches": [QA_ONLY_BRANCH],
    }
    (scene_dir / "common").mkdir(parents=True, exist_ok=True)
    (scene_dir / "common" / "frame.json").write_text(json.dumps(frame, indent=2), encoding="utf-8")

    times = np.arange(PHYSICS_STEPS, dtype=np.float64) * 0.05 - 2.0
    sample_times = times[list(SAMPLE_PHYSICS_INDICES)]
    intrinsics = np.stack([_camera_intrinsics(fov) for _, _, _, _, _, fov in CAMERA_RIG], axis=0)
    ego_to_cams = np.stack([_ego_to_camera_matrix(tx, ty, tz, yaw) for _, tx, ty, tz, yaw, _ in CAMERA_RIG], axis=0)

    accel_map = {
        "maintain": 0.0,
        "maintain_repeat": 0.0,
        "brake": -2.0,
        "accelerate": 1.8,
        "stop_hold": -3.2,
        "yield_wait": -2.5,
    }
    npc_react_map = {
        "maintain": 0.0,
        "maintain_repeat": 0.002,
        "brake": -0.4,
        "accelerate": 1.4,
        "stop_hold": -0.9,
        "yield_wait": -0.6,
    }
    ctrl_map = {
        "maintain": [0.35, 0.0, 0.0],
        "maintain_repeat": [0.35, 0.0, 0.0],
        "brake": [0.0, 0.0, 0.55],
        "accelerate": [0.85, 0.0, 0.0],
        "stop_hold": [0.0, 0.0, 0.90],
        "yield_wait": [0.0, 0.0, 0.70],
    }

    rng = np.random.default_rng(abs(hash(scene_id)) % (2**31))
    base_feat_seed = rng.standard_normal((1, 6, patch_hw[0], patch_hw[1], feature_dim)).astype(np.float32)

    for b_idx, branch in enumerate(all_branches):
        a_ego = accel_map[branch]
        a_npc = npc_react_map[branch]

        pos = np.zeros((PHYSICS_STEPS, 3, 3), dtype=np.float64)
        vel = np.zeros((PHYSICS_STEPS, 3, 3), dtype=np.float64)
        acc = np.zeros((PHYSICS_STEPS, 3, 3), dtype=np.float64)
        ang = np.zeros((PHYSICS_STEPS, 3, 3), dtype=np.float64)
        ctrl = np.zeros((PHYSICS_STEPS, 3, 3), dtype=np.float64)
        transforms = np.broadcast_to(np.eye(4, dtype=np.float64), (PHYSICS_STEPS, 3, 4, 4)).copy()

        for k, t in enumerate(times):
            # Ego
            if t <= 0.0:
                vx = 8.0
                x = 8.0 * t
                ctrl[k, 0] = [0.35, 0.0, 0.0]
            else:
                vx = max(0.0, 8.0 + a_ego * t)
                x = 8.0 * t + 0.5 * a_ego * min(t, 8.0 / max(-a_ego, 1e-3) if a_ego < 0 else t) ** 2
                ctrl[k, 0] = ctrl_map[branch] if k < PHYSICS_STEPS - 1 else [0.0, 0.0, 0.0]
            pos[k, 0] = [x, 0.0, 0.0]
            vel[k, 0] = [vx, 0.0, 0.0]
            transforms[k, 0, :3, 3] = pos[k, 0]

            # Reactive NPC ahead of ego
            nx = 18.0 + 6.0 * t + (0.5 * a_npc * t * t if t > 0.0 else 0.0)
            nvx = 6.0 + (a_npc * t if t > 0.0 else 0.0)
            pos[k, 1] = [nx, 0.5, 0.0]
            vel[k, 1] = [nvx, 0.0, 0.0]
            transforms[k, 1, :3, 3] = pos[k, 1]

            # Unrelated NPC strictly invariant across all branches
            ux = 35.0 + 5.0 * t
            pos[k, 2] = [ux, -8.0, 0.0]
            vel[k, 2] = [5.0, 0.0, 0.0]
            transforms[k, 2, :3, 3] = pos[k, 2]

        # ego0_to_camera at 13 sample steps: T_ego_to_cam @ inv(T_ego_in_ego0)
        e2c_samples = np.zeros((SAMPLE_STEPS, 6, 4, 4), dtype=np.float64)
        for s_i, p_i in enumerate(SAMPLE_PHYSICS_INDICES):
            ego_inv = np.linalg.inv(transforms[p_i, 0])
            for c_i in range(6):
                e2c_samples[s_i, c_i] = ego_to_cams[c_i] @ ego_inv

        common_b = scene_dir / "common" / branch
        common_b.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            common_b / "states_ego0.npz",
            time_s=times,
            frame_id=np.arange(PHYSICS_STEPS, dtype=np.int64),
            world_to_ego0=np.eye(4, dtype=np.float64),
            transform_ego0_vehicle=transforms,
            position_ego0_m=pos,
            velocity_ego0_m_s=vel,
            acceleration_ego0_m_s2=acc,
            angular_velocity_ego0_deg_s=ang,
            control=ctrl,
            observed_control=ctrl,
            sample_time_s=sample_times,
            intrinsics=intrinsics,
            ego0_to_camera=e2c_samples,
        )

        # Pedestrian reacting to accelerate vs stop_hold
        p_pos = np.zeros((PHYSICS_STEPS, 1, 3), dtype=np.float64)
        p_vel = np.zeros((PHYSICS_STEPS, 1, 3), dtype=np.float64)
        p_tr = np.broadcast_to(np.eye(4, dtype=np.float64), (PHYSICS_STEPS, 1, 4, 4)).copy()
        ped_speed = 0.2 if branch == "accelerate" else 1.3
        for k, t in enumerate(times):
            py = 4.0 - (ped_speed * t if t > 0.0 else 0.0)
            p_pos[k, 0] = [24.0, py, 0.0]
            p_vel[k, 0] = [0.0, -ped_speed if t > 0.0 else 0.0, 0.0]
            p_tr[k, 0, :3, 3] = p_pos[k, 0]
        np.savez_compressed(
            common_b / "pedestrians_ego0.npz",
            time_s=times,
            frame_id=np.arange(PHYSICS_STEPS, dtype=np.int64),
            world_to_ego0=np.eye(4, dtype=np.float64),
            transform_ego0_actor=p_tr,
            position_ego0_m=p_pos,
            velocity_ego0_m_s=p_vel,
            acceleration_ego0_m_s2=np.zeros_like(p_pos),
            angular_velocity_ego0_deg_s=np.zeros_like(p_pos),
            control=np.zeros((PHYSICS_STEPS, 1, 5), dtype=np.float64),
        )

        # Branch metadata (simulate collision on accelerate branch only)
        collisions = (
            [{"time_s": 2.5, "role": "ego", "other_role": "npc_reactive", "normal_impulse": 100.0}]
            if branch == "accelerate"
            else []
        )
        raw_b = scene_dir / "branches" / branch
        raw_b.mkdir(parents=True, exist_ok=True)
        (raw_b / "meta.json").write_text(
            json.dumps({"status": "complete", "vehicle_roles": vehicle_roles, "collisions": collisions}, indent=2),
            encoding="utf-8",
        )

        if write_images:
            for cam in CAMERA_NAMES:
                cam_dir = raw_b / "camera" / cam
                cam_dir.mkdir(parents=True, exist_ok=True)
                img = Image.fromarray(np.full((32, 32, 3), fill_value=(b_idx * 35) % 255, dtype=np.uint8))
                for s_i in range(SAMPLE_STEPS):
                    img.save(cam_dir / f"{s_i:05d}.png")

        if feature_cache_dir is not None:
            sc_cache = feature_cache_dir / scene_id
            sc_cache.mkdir(parents=True, exist_ok=True)
            # Shared history across branches + branch-distinct future effect signal
            feats = np.repeat(base_feat_seed, SAMPLE_STEPS, axis=0).copy()
            signal = 0.0 if branch in ("maintain", "maintain_repeat") else (b_idx * 0.4)
            for s_i in range(5, SAMPLE_STEPS):
                feats[s_i, 0, :, :, :4] += signal * (s_i - 4) * 0.2
                if branch == QA_ONLY_BRANCH:
                    feats[s_i] += 1e-3
            torch.save({"features": torch.from_numpy(feats).half()}, sc_cache / f"{branch}.pt")


@pytest.fixture()
def synthetic_dataset(tmp_path: Path) -> Dict[str, Path]:
    ds_root = tmp_path / "carla_paired"
    cache_root = tmp_path / "feat_cache"
    scene_ids: List[str] = []
    for i in range(4):
        sid = f"scene_{i:04d}"
        scene_ids.append(sid)
        create_synthetic_scene(
            root=ds_root,
            scene_id=sid,
            base_scene_id=f"base_{i:04d}",
            template="pedestrian_straight" if i % 2 == 0 else "follower_response_straight",
            npc_style=["yielding", "normal", "assertive", "normal"][i],
            weather=["daylight", "night", "light_rain", "overcast"][i],
            write_images=(i == 0),
            feature_cache_dir=cache_root,
            feature_dim=32,
            patch_hw=(4, 4),
        )
    (ds_root / "splits").mkdir(parents=True, exist_ok=True)
    (ds_root / "splits" / "train.json").write_text(json.dumps({"scene_ids": scene_ids[:3]}), encoding="utf-8")
    (ds_root / "splits" / "validation.json").write_text(json.dumps({"scene_ids": scene_ids[3:]}), encoding="utf-8")
    (ds_root / "dataset_manifest.json").write_text(
        json.dumps({"accepted_scenes": [{"scene_id": s} for s in scene_ids]}), encoding="utf-8"
    )
    return {"dataset": ds_root, "cache": cache_root}


@pytest.fixture()
def tiny_cfg() -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="test_effect_jepa",
        seed=42,
        backbone=BackboneConfig(name="dummy", model_id="dummy", image_size=32, feature_dim=32, patch_grid=(4, 4)),
        data=DataConfig(history_steps=5, future_steps=8, max_agents=4, use_repeat_noise_floor=True, num_workers=0),
        model=ModelConfig(
            space_mode="canonical_bev",
            predictor_mode="base_plus_effect",
            protocol_mode="protocol_a",
            latent_dim=32,
            bev_grid=BEVGridConfig(x_min=-8.0, x_max=32.0, y_min=-12.0, y_max=12.0, nx=8, ny=6, z_anchors=(0.5, 1.5)),
            predictor=PredictorConfig(depth=2, num_heads=4, mlp_ratio=2.0, dropout=0.0, action_hidden_dim=32),
        ),
        loss=LossConfig(paired_supervision=True, lambda_pred=1.0, lambda_effect=1.5, lambda_contrast=0.5, lambda_sparsity=0.05),
        train=TrainConfig(epochs=2, batch_size=2, lr=1e-3, warmup_epochs=1, amp_dtype="float32", val_every_epochs=1, save_every_epochs=2),
        readout=ReadoutConfig(epochs=2, batch_size=2, lr=1e-3),
    )
