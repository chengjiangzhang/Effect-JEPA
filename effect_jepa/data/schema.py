"""Exact CARLA-Paired v1.0 / clean-dataset schema definitions and geometry helpers.

Mirrors the published data contract in ``skills/carla-paired-data/references/data-contract.md``
and ``skills/carla-paired-data/scripts/runtime/export_common.py`` without altering raw files.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CAMERA_NAMES: Tuple[str, ...] = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)

IMAGE_HEIGHT: int = 900
IMAGE_WIDTH: int = 1600

PHYSICS_STEPS: int = 121
PHYSICS_DT_S: float = 0.05
T0_PHYSICS_INDEX: int = 40

SAMPLE_STEPS: int = 13
SAMPLE_DT_S: float = 0.5
HISTORY_STEPS: int = 5
FUTURE_STEPS: int = 8
T0_SAMPLE_INDEX: int = 4

SAMPLE_PHYSICS_INDICES: Tuple[int, ...] = tuple(i * 10 for i in range(SAMPLE_STEPS))
HISTORY_SAMPLE_INDICES: Tuple[int, ...] = (0, 1, 2, 3, 4)
FUTURE_SAMPLE_INDICES: Tuple[int, ...] = (5, 6, 7, 8, 9, 10, 11, 12)

QA_ONLY_BRANCH: str = "maintain_repeat"

# Templates where primary interaction usually occurs in front-camera FOV
FRONT_PRIMARY_TEMPLATES: frozenset[str] = frozenset(
    (
        "cross_signalized",
        "cross_unsignalized",
        "left_signalized",
        "left_unsignalized",
        "pedestrian_straight",
        "pedestrian_unsignalized",
        "narrow_meeting",
        "merge_straight",
        "merge_ramp",
    )
)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as loaded:
        result = {key: loaded[key] for key in loaded.files}
    for key, value in result.items():
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise ValueError(f"Non-finite values found in {path}:{key}")
    return result


def resolve_model_branches(spec: Dict[str, Any], frame: Optional[Dict[str, Any]] = None) -> List[str]:
    """Return canonical ordered 5 model branches with ``maintain`` first and QA repeat excluded."""
    if frame and frame.get("model_branches"):
        raw = [str(b) for b in frame["model_branches"] if b != QA_ONLY_BRANCH]
    elif spec.get("action", {}).get("profile_order"):
        raw = [str(b) for b in spec["action"]["profile_order"] if b != QA_ONLY_BRANCH]
    else:
        raw = [str(b) for b in spec.get("branches", []) if b != QA_ONLY_BRANCH]

    if "maintain" in raw:
        raw = ["maintain"] + [b for b in raw if b != "maintain"]
    if len(raw) != 5 or len(set(raw)) != 5:
        raise ValueError(f"Expected 5 unique model branches, got {raw}")
    return raw


def discover_scene_ids(dataset_root: Path, split: Optional[str] = None) -> List[str]:
    """Resolve scene IDs from ``splits/<split>.json``, ``dataset_manifest.json``, or directories."""
    root = Path(dataset_root)
    if split:
        split_file = root / "splits" / f"{split}.json"
        if split_file.is_file():
            payload = read_json(split_file)
            if isinstance(payload, list):
                return [str(item["scene_id"] if isinstance(item, dict) else item) for item in payload]
            if isinstance(payload, dict):
                if "scene_ids" in payload:
                    return [str(s) for s in payload["scene_ids"]]
                if "scenes" in payload:
                    return [
                        str(item["scene_id"] if isinstance(item, dict) else item)
                        for item in payload["scenes"]
                    ]

    manifest_file = root / "dataset_manifest.json"
    if manifest_file.is_file():
        manifest = read_json(manifest_file)
        if "accepted_scenes" in manifest:
            return [str(row["scene_id"]) for row in manifest["accepted_scenes"]]
        if "scene_ids" in manifest:
            return [str(s) for s in manifest["scene_ids"]]

    raw_manifest = root / "manifest.json"
    if raw_manifest.is_file():
        manifest = read_json(raw_manifest)
        if "scene_ids" in manifest:
            return [str(s) for s in manifest["scene_ids"]]

    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "spec.json").is_file())


def scene_metadata(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Extract normalized scene metadata fields across legacy and current spec versions."""
    template = (
        spec.get("template")
        or spec.get("scenario_type")
        or spec.get("grid_cell", {}).get("template")
        or "unknown"
    )
    npc_style = (
        spec.get("npc_style")
        or spec.get("grid_cell", {}).get("npc_style")
        or "unknown"
    )
    weather = (
        spec.get("weather_variant_id")
        or spec.get("weather_id")
        or spec.get("grid_cell", {}).get("weather_id")
        or "unknown"
    )
    town = spec.get("map_name") or spec.get("town") or "unknown"
    base_scene_id = spec.get("base_scene_id") or spec.get("scene_id") or "unknown"
    unrelated_roles = list(spec.get("response_contract", {}).get("unrelated_roles", []))
    return {
        "scene_id": str(spec["scene_id"]),
        "base_scene_id": str(base_scene_id),
        "template": str(template),
        "npc_style": str(npc_style),
        "weather": str(weather),
        "town": str(town),
        "unrelated_roles": unrelated_roles,
        "front_primary": str(template) in FRONT_PRIMARY_TEMPLATES,
    }


def first_ego_contact_time_s(meta: Dict[str, Any]) -> float:
    """Return earliest ego collision time (> 0) in seconds, or +inf if collision-free."""
    events = meta.get("collisions", [])
    times: List[float] = []
    for event in events:
        role = event.get("role")
        other = event.get("other_role")
        if role == "ego" or other == "ego":
            t = float(event["time_s"])
            if math.isfinite(t) and t > 1e-8:
                times.append(t)
    return min(times, default=float("inf"))


def carla_sensor_to_pinhole(points_sensor: np.ndarray) -> np.ndarray:
    """Convert CARLA camera-sensor coords (x fwd, y right, z up) to pinhole (x right, y down, z fwd)."""
    return np.stack([points_sensor[..., 1], -points_sensor[..., 2], points_sensor[..., 0]], axis=-1)


def carla_to_right_handed_xyyaw(x: np.ndarray, y: np.ndarray, yaw_rad: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert CARLA left-handed (x fwd, y right, clockwise yaw) to right-handed (x fwd, y left, ccw yaw)."""
    return x, -y, -yaw_rad


def compute_branch_safety_gt(
    states_ego0: Dict[str, np.ndarray],
    meta: Dict[str, Any],
    pedestrians_ego0: Optional[Dict[str, np.ndarray]] = None,
    ego_index: int = 0,
) -> Dict[str, float]:
    """Compute transparent ground-truth safety summary for a single branch in ``ego(t0)`` frame.

    Used strictly for L4 policy/safety ranking evaluation and Stage-2 readout supervision.
    """
    times = states_ego0["time_s"]
    future_mask = times > 1e-8
    pos = states_ego0["position_ego0_m"][future_mask]  # [Tf, N, 3]
    ego_xy = pos[:, ego_index, :2]  # [Tf, 2]

    # Minimum horizontal center-to-center / corner-to-corner clearance to any non-ego actor
    min_clearance = float("inf")
    if "bbox_corners_ego0_m" in states_ego0:
        corners = states_ego0["bbox_corners_ego0_m"][future_mask]  # [Tf, N, 8, 3]
        ego_c = corners[:, ego_index, :, :2]  # [Tf, 8, 2]
        for idx in range(corners.shape[1]):
            if idx == ego_index:
                continue
            other_c = corners[:, idx, :, :2]  # [Tf, 8, 2]
            # Pairwise corner distance lower-bounds approximate clearance cleanly without external deps
            diff = ego_c[:, :, None, :] - other_c[:, None, :, :]
            dist = np.linalg.norm(diff, axis=-1).min()
            min_clearance = min(min_clearance, float(dist))
    else:
        for idx in range(pos.shape[1]):
            if idx == ego_index:
                continue
            dist = np.linalg.norm(ego_xy - pos[:, idx, :2], axis=-1).min()
            min_clearance = min(min_clearance, float(dist))

    if pedestrians_ego0 is not None and pedestrians_ego0["position_ego0_m"].shape[1] > 0:
        ped_pos = pedestrians_ego0["position_ego0_m"][future_mask]  # [Tf, P, 3]
        for p_idx in range(ped_pos.shape[1]):
            dist = np.linalg.norm(ego_xy - ped_pos[:, p_idx, :2], axis=-1).min()
            min_clearance = min(min_clearance, float(dist))

    if not math.isfinite(min_clearance):
        min_clearance = 50.0

    contact_t = first_ego_contact_time_s(meta)
    has_collision = 1.0 if math.isfinite(contact_t) else 0.0
    # Lower is safer: strong penalty for collision + smooth proximity penalty
    safety_cost = 10.0 * has_collision + 1.0 / (max(min_clearance, 0.0) + 0.5)
    return {
        "has_collision": has_collision,
        "first_contact_s": contact_t,
        "min_clearance_m": float(min_clearance),
        "safety_cost": float(safety_cost),
    }
