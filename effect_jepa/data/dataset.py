"""PyTorch Datasets for CARLA-Paired counterfactual scenes and single-branch ablations."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .actions import ACTION_STEP_DIM, encode_branch_action
from .schema import (
    CAMERA_NAMES,
    FUTURE_SAMPLE_INDICES,
    FUTURE_STEPS,
    HISTORY_SAMPLE_INDICES,
    HISTORY_STEPS,
    QA_ONLY_BRANCH,
    SAMPLE_PHYSICS_INDICES,
    SAMPLE_STEPS,
    T0_PHYSICS_INDEX,
    compute_branch_safety_gt,
    discover_scene_ids,
    load_npz,
    read_json,
    resolve_model_branches,
    scene_metadata,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def _load_branch_images(
    branch_dir: Path,
    sample_indices: Sequence[int],
    image_size: int,
) -> np.ndarray:
    """Load 6-camera RGB frames resized uniformly (no crop, preserving intrinsics)."""
    out = np.empty((len(sample_indices), len(CAMERA_NAMES), 3, image_size, image_size), dtype=np.float32)
    for t_out, sample_idx in enumerate(sample_indices):
        fname = f"{sample_idx:05d}.png"
        for c_idx, cam in enumerate(CAMERA_NAMES):
            img_path = branch_dir / "camera" / cam / fname
            with Image.open(img_path) as im:
                rgb = im.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
                arr = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
                out[t_out, c_idx] = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return out


def _extract_ego_and_agents_2hz(
    states_ego0: Dict[str, np.ndarray],
    pedestrians_ego0: Optional[Dict[str, np.ndarray]],
    vehicle_roles: List[str],
    pedestrian_roles: List[str],
    unrelated_roles: Sequence[str],
    max_agents: int,
) -> Dict[str, np.ndarray]:
    """Slice 20Hz ``ego(t0)`` states at exact 2Hz sample timestamps for ego + up to ``max_agents``."""
    ego_idx = vehicle_roles.index("ego")
    sample_idx = np.asarray(SAMPLE_PHYSICS_INDICES, dtype=np.int64)
    hist_idx = sample_idx[list(HISTORY_SAMPLE_INDICES)]
    fut_idx = sample_idx[list(FUTURE_SAMPLE_INDICES)]

    pos = states_ego0["position_ego0_m"]  # [121, N, 3]
    vel = states_ego0["velocity_ego0_m_s"]  # [121, N, 3]

    ego_hist_xyv = np.concatenate([pos[hist_idx, ego_idx, :2], vel[hist_idx, ego_idx, :2]], axis=-1).astype(np.float32)
    ego_fut_xyv = np.concatenate([pos[fut_idx, ego_idx, :2], vel[fut_idx, ego_idx, :2]], axis=-1).astype(np.float32)

    agent_t0 = np.zeros((max_agents, 6), dtype=np.float32)
    agent_fut = np.zeros((max_agents, FUTURE_STEPS, 4), dtype=np.float32)
    agent_valid = np.zeros((max_agents,), dtype=bool)
    agent_is_ped = np.zeros((max_agents,), dtype=bool)
    agent_unrelated = np.zeros((max_agents,), dtype=bool)
    unrelated_set = set(unrelated_roles)

    slot = 0
    for v_idx, role in enumerate(vehicle_roles):
        if v_idx == ego_idx or slot >= max_agents:
            continue
        agent_t0[slot, :2] = pos[T0_PHYSICS_INDEX, v_idx, :2]
        agent_t0[slot, 2:4] = vel[T0_PHYSICS_INDEX, v_idx, :2]
        agent_t0[slot, 4] = 0.0
        agent_t0[slot, 5] = 1.0
        agent_fut[slot, :, :2] = pos[fut_idx, v_idx, :2]
        agent_fut[slot, :, 2:4] = vel[fut_idx, v_idx, :2]
        agent_valid[slot] = True
        agent_is_ped[slot] = False
        agent_unrelated[slot] = role in unrelated_set
        slot += 1

    if pedestrians_ego0 is not None and len(pedestrian_roles) > 0:
        p_pos = pedestrians_ego0["position_ego0_m"]
        p_vel = pedestrians_ego0["velocity_ego0_m_s"]
        for p_idx, role in enumerate(pedestrian_roles):
            if slot >= max_agents:
                break
            agent_t0[slot, :2] = p_pos[T0_PHYSICS_INDEX, p_idx, :2]
            agent_t0[slot, 2:4] = p_vel[T0_PHYSICS_INDEX, p_idx, :2]
            agent_t0[slot, 4] = 1.0
            agent_t0[slot, 5] = 1.0
            agent_fut[slot, :, :2] = p_pos[fut_idx, p_idx, :2]
            agent_fut[slot, :, 2:4] = p_vel[fut_idx, p_idx, :2]
            agent_valid[slot] = True
            agent_is_ped[slot] = True
            agent_unrelated[slot] = role in unrelated_set
            slot += 1

    return {
        "ego_hist_xyv": ego_hist_xyv,
        "ego_fut_xyv": ego_fut_xyv,
        "agent_t0_state": agent_t0,
        "agent_fut_xyv": agent_fut,
        "agent_valid_mask": agent_valid,
        "agent_is_pedestrian": agent_is_ped,
        "agent_unrelated_mask": agent_unrelated,
    }


def _compute_repeat_noise(
    maint_states: Dict[str, np.ndarray],
    repeat_states: Optional[Dict[str, np.ndarray]],
    maint_peds: Optional[Dict[str, np.ndarray]],
    repeat_peds: Optional[Dict[str, np.ndarray]],
    vehicle_roles: List[str],
    pedestrian_roles: List[str],
    max_agents: int,
) -> Tuple[float, np.ndarray]:
    """Compute future XY repeat noise floor for ego and each agent slot."""
    agent_noise = np.zeros((max_agents,), dtype=np.float32)
    if repeat_states is None:
        return 0.0, agent_noise

    future_mask = maint_states["time_s"] > 1e-8
    ego_idx = vehicle_roles.index("ego")
    ego_diff = np.linalg.norm(
        maint_states["position_ego0_m"][future_mask, ego_idx, :2]
        - repeat_states["position_ego0_m"][future_mask, ego_idx, :2],
        axis=-1,
    )
    ego_noise = float(ego_diff.max())

    slot = 0
    for v_idx in range(len(vehicle_roles)):
        if v_idx == ego_idx or slot >= max_agents:
            continue
        diff = np.linalg.norm(
            maint_states["position_ego0_m"][future_mask, v_idx, :2]
            - repeat_states["position_ego0_m"][future_mask, v_idx, :2],
            axis=-1,
        )
        agent_noise[slot] = float(diff.max())
        slot += 1

    if maint_peds is not None and repeat_peds is not None:
        for p_idx in range(len(pedestrian_roles)):
            if slot >= max_agents:
                break
            diff = np.linalg.norm(
                maint_peds["position_ego0_m"][future_mask, p_idx, :2]
                - repeat_peds["position_ego0_m"][future_mask, p_idx, :2],
                axis=-1,
            )
            agent_noise[slot] = float(diff.max())
            slot += 1

    return ego_noise, agent_noise


class PairedSceneDataset(Dataset):
    """Whole-scene paired dataset returning all 5 counterfactual model branches per item.

    Supports both pre-extracted frozen backbone feature caches (fast training) and raw
    6-camera PNG loading (end-to-end or debugging).
    """

    def __init__(
        self,
        dataset_root: str | Path,
        split: Optional[str] = None,
        feature_cache_dir: Optional[str | Path] = None,
        image_size: int = 256,
        max_agents: int = 8,
        use_repeat_noise_floor: bool = True,
        load_visuals: bool = True,
        scene_ids: Optional[Sequence[str]] = None,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.feature_cache_dir = Path(feature_cache_dir) if feature_cache_dir is not None else None
        self.image_size = int(image_size)
        self.max_agents = int(max_agents)
        self.use_repeat_noise_floor = bool(use_repeat_noise_floor)
        self.load_visuals = bool(load_visuals)
        self.scene_ids = list(scene_ids) if scene_ids is not None else discover_scene_ids(self.dataset_root, split)
        if not self.scene_ids:
            raise ValueError(f"No CARLA-Paired scenes found under {self.dataset_root} (split={split!r})")

    def __len__(self) -> int:
        return len(self.scene_ids)

    def _load_cached_features(self, scene_id: str, branch: str) -> torch.Tensor:
        assert self.feature_cache_dir is not None
        path = self.feature_cache_dir / scene_id / f"{branch}.pt"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing cached feature file {path}. Run `python -m effect_jepa.backbones.preextract` first."
            )
        payload = torch.load(path, map_location="cpu", weights_only=True)
        feat = payload["features"] if isinstance(payload, dict) else payload
        if feat.ndim != 5 or feat.shape[0] != SAMPLE_STEPS or feat.shape[1] != len(CAMERA_NAMES):
            raise ValueError(f"Unexpected cached feature shape {tuple(feat.shape)} in {path}")
        return feat.float()

    def __getitem__(self, index: int) -> Dict[str, Any]:
        scene_id = self.scene_ids[index]
        scene_dir = self.dataset_root / scene_id
        spec = read_json(scene_dir / "spec.json")
        frame_path = scene_dir / "common" / "frame.json"
        frame = read_json(frame_path) if frame_path.is_file() else None
        meta_info = scene_metadata(spec)
        model_branches = resolve_model_branches(spec, frame)

        vehicle_roles = list(spec["vehicle_roles"])
        ego_idx = vehicle_roles.index("ego")
        pedestrian_roles = [str(p["role"]) for p in spec.get("pedestrians", [])]
        unrelated_roles = meta_info["unrelated_roles"]

        # Load maintain branch first for t0 speed, shared history calibration, and repeat noise
        maint_states = load_npz(scene_dir / "common" / "maintain" / "states_ego0.npz")
        maint_ped_path = scene_dir / "common" / "maintain" / "pedestrians_ego0.npz"
        maint_peds = load_npz(maint_ped_path) if maint_ped_path.is_file() else None

        v_t0 = float(np.linalg.norm(maint_states["velocity_ego0_m_s"][T0_PHYSICS_INDEX, ego_idx, :2]))
        intrinsics = maint_states["intrinsics"].astype(np.float32)  # [6, 3, 3]
        hist_ego0_to_cam = maint_states["ego0_to_camera"][list(HISTORY_SAMPLE_INDICES)].astype(np.float32)  # [5, 6, 4, 4]

        # Optional QA maintain_repeat for noise floor calibration ONLY (never in model_branches)
        repeat_dir = scene_dir / "common" / QA_ONLY_BRANCH
        repeat_states = load_npz(repeat_dir / "states_ego0.npz") if (repeat_dir / "states_ego0.npz").is_file() else None
        repeat_peds = (
            load_npz(repeat_dir / "pedestrians_ego0.npz")
            if (repeat_dir / "pedestrians_ego0.npz").is_file()
            else None
        )
        repeat_ego_noise_m, agent_repeat_noise_m = _compute_repeat_noise(
            maint_states, repeat_states, maint_peds, repeat_peds, vehicle_roles, pedestrian_roles, self.max_agents
        )

        # Collect per-branch tensors
        actions = np.zeros((len(model_branches), FUTURE_STEPS, ACTION_STEP_DIM), dtype=np.float32)
        fut_ego0_to_cam = np.zeros((len(model_branches), FUTURE_STEPS, len(CAMERA_NAMES), 4, 4), dtype=np.float32)
        ego_fut_all = np.zeros((len(model_branches), FUTURE_STEPS, 4), dtype=np.float32)
        agent_fut_all = np.zeros((len(model_branches), self.max_agents, FUTURE_STEPS, 4), dtype=np.float32)
        branch_collision = np.zeros((len(model_branches),), dtype=np.float32)
        branch_first_contact = np.full((len(model_branches),), np.inf, dtype=np.float32)
        branch_min_clearance = np.zeros((len(model_branches),), dtype=np.float32)
        branch_safety_cost = np.zeros((len(model_branches),), dtype=np.float32)

        ego_hist_xyv: Optional[np.ndarray] = None
        agent_t0_state: Optional[np.ndarray] = None
        agent_valid_mask: Optional[np.ndarray] = None
        agent_is_ped: Optional[np.ndarray] = None
        agent_unrelated_mask: Optional[np.ndarray] = None

        hist_feats: Optional[torch.Tensor] = None
        fut_feats_list: List[torch.Tensor] = []
        hist_imgs: Optional[np.ndarray] = None
        fut_imgs_list: List[np.ndarray] = []

        for b_idx, branch in enumerate(model_branches):
            b_states = maint_states if branch == "maintain" else load_npz(scene_dir / "common" / branch / "states_ego0.npz")
            b_ped_path = scene_dir / "common" / branch / "pedestrians_ego0.npz"
            b_peds = maint_peds if branch == "maintain" else (load_npz(b_ped_path) if b_ped_path.is_file() else None)
            b_meta = read_json(scene_dir / "branches" / branch / "meta.json")

            # Strictly leakage-free action encoding
            actions[b_idx] = encode_branch_action(spec, branch, v_t0).to_step_tensor()
            fut_ego0_to_cam[b_idx] = b_states["ego0_to_camera"][list(FUTURE_SAMPLE_INDICES)].astype(np.float32)

            sliced = _extract_ego_and_agents_2hz(
                b_states, b_peds, vehicle_roles, pedestrian_roles, unrelated_roles, self.max_agents
            )
            if ego_hist_xyv is None:
                ego_hist_xyv = sliced["ego_hist_xyv"]
                agent_t0_state = sliced["agent_t0_state"]
                agent_valid_mask = sliced["agent_valid_mask"]
                agent_is_ped = sliced["agent_is_pedestrian"]
                agent_unrelated_mask = sliced["agent_unrelated_mask"]
            ego_fut_all[b_idx] = sliced["ego_fut_xyv"]
            agent_fut_all[b_idx] = sliced["agent_fut_xyv"]

            safety = compute_branch_safety_gt(b_states, b_meta, b_peds, ego_index=ego_idx)
            branch_collision[b_idx] = safety["has_collision"]
            branch_first_contact[b_idx] = safety["first_contact_s"]
            branch_min_clearance[b_idx] = safety["min_clearance_m"]
            branch_safety_cost[b_idx] = safety["safety_cost"]

            if self.load_visuals:
                if self.feature_cache_dir is not None:
                    feat = self._load_cached_features(scene_id, branch)
                    if hist_feats is None:
                        hist_feats = feat[:HISTORY_STEPS]
                    fut_feats_list.append(feat[HISTORY_STEPS:])
                else:
                    b_dir = scene_dir / "branches" / branch
                    if hist_imgs is None:
                        hist_imgs = _load_branch_images(b_dir, HISTORY_SAMPLE_INDICES, self.image_size)
                    fut_imgs_list.append(_load_branch_images(b_dir, FUTURE_SAMPLE_INDICES, self.image_size))

        item: Dict[str, Any] = {
            "scene_id": scene_id,
            "base_scene_id": meta_info["base_scene_id"],
            "template": meta_info["template"],
            "npc_style": meta_info["npc_style"],
            "weather": meta_info["weather"],
            "town": meta_info["town"],
            "front_primary": meta_info["front_primary"],
            "branch_names": model_branches,
            "intrinsics": torch.from_numpy(intrinsics),  # [6, 3, 3]
            "history_ego0_to_camera": torch.from_numpy(hist_ego0_to_cam),  # [5, 6, 4, 4]
            "future_ego0_to_camera": torch.from_numpy(fut_ego0_to_cam),  # [5_b, 8, 6, 4, 4]
            "actions": torch.from_numpy(actions),  # [5_b, 8, 25]
            "ego_hist_xyv": torch.from_numpy(ego_hist_xyv),  # [5, 4]
            "ego_fut_xyv": torch.from_numpy(ego_fut_all),  # [5_b, 8, 4]
            "agent_t0_state": torch.from_numpy(agent_t0_state),  # [K, 6]
            "agent_fut_xyv": torch.from_numpy(agent_fut_all),  # [5_b, K, 8, 4]
            "agent_valid_mask": torch.from_numpy(agent_valid_mask),  # [K]
            "agent_is_pedestrian": torch.from_numpy(agent_is_ped),  # [K]
            "agent_unrelated_mask": torch.from_numpy(agent_unrelated_mask),  # [K]
            "agent_repeat_noise_m": torch.from_numpy(agent_repeat_noise_m),  # [K]
            "repeat_ego_noise_m": torch.tensor(repeat_ego_noise_m, dtype=torch.float32),
            "branch_collision": torch.from_numpy(branch_collision),  # [5_b]
            "branch_first_contact_s": torch.from_numpy(branch_first_contact),  # [5_b]
            "branch_min_clearance_m": torch.from_numpy(branch_min_clearance),  # [5_b]
            "branch_safety_cost": torch.from_numpy(branch_safety_cost),  # [5_b]
            "has_repeat_features": torch.tensor(False, dtype=torch.bool),
        }

        if self.load_visuals and self.feature_cache_dir is not None:
            assert hist_feats is not None
            item["history_features"] = hist_feats  # [5, 6, Hf, Wf, D]
            item["future_features"] = torch.stack(fut_feats_list, dim=0)  # [5_b, 8, 6, Hf, Wf, D]
            if self.use_repeat_noise_floor and repeat_states is not None:
                rep_cache = self.feature_cache_dir / scene_id / f"{QA_ONLY_BRANCH}.pt"
                if rep_cache.is_file():
                    rep_feat = self._load_cached_features(scene_id, QA_ONLY_BRANCH)
                    item["repeat_future_features"] = rep_feat[HISTORY_STEPS:]
                    item["repeat_ego0_to_camera"] = torch.from_numpy(
                        repeat_states["ego0_to_camera"][list(FUTURE_SAMPLE_INDICES)].astype(np.float32)
                    )
                    item["has_repeat_features"] = torch.tensor(True, dtype=torch.bool)
        elif self.load_visuals:
            assert hist_imgs is not None
            item["history_images"] = torch.from_numpy(hist_imgs)  # [5, 6, 3, H, W]
            item["future_images"] = torch.from_numpy(np.stack(fut_imgs_list, axis=0))  # [5_b, 8, 6, 3, H, W]

        return item


def collate_paired_scenes(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate list of whole-scene dicts while preserving metadata lists and optional repeat features."""
    if not batch:
        raise ValueError("Empty batch")
    out: Dict[str, Any] = {}
    meta_keys = {"scene_id", "base_scene_id", "template", "npc_style", "weather", "town", "front_primary", "branch_names"}
    optional_keys = {"repeat_future_features", "repeat_ego0_to_camera"}
    all_keys = set(batch[0].keys())

    for key in sorted(all_keys):
        if key in meta_keys:
            out[key] = [sample[key] for sample in batch]
        elif key in optional_keys:
            if all(key in sample for sample in batch):
                out[key] = torch.stack([sample[key] for sample in batch], dim=0)
        elif isinstance(batch[0][key], torch.Tensor):
            out[key] = torch.stack([sample[key] for sample in batch], dim=0)
        else:
            out[key] = [sample[key] for sample in batch]
    return out
