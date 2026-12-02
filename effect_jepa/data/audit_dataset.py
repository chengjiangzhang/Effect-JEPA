"""Phase 0 dataset health & anti-leakage audit CLI for CARLA-Paired datasets.

Example:
    python -m effect_jepa.data.audit_dataset \
        --dataset /path/to/carla-paired-test \
        --cross-check /path/to/carla-paired-train \
        --out runs/phase0/audit_report.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .schema import (
    QA_ONLY_BRANCH,
    T0_PHYSICS_INDEX,
    discover_scene_ids,
    first_ego_contact_time_s,
    load_npz,
    read_json,
    resolve_model_branches,
    scene_metadata,
)


def _longest_run_s(mask: np.ndarray, dt: float = 0.05, intervals: bool = True) -> float:
    longest = current = 0
    for val in mask:
        current = current + 1 if val else 0
        if current > longest:
            longest = current
    return max(0, longest if intervals else longest - 1) * dt


def _audit_five_action_separation(
    branch_states: Dict[str, Dict[str, np.ndarray]],
    branch_metas: Dict[str, Dict[str, Any]],
    model_branches: Sequence[str],
    ego_index: int = 0,
) -> Dict[str, Any]:
    """Check ``five-effective-ego-actions-v1`` eligibility on a scene without mutating files."""
    ref = branch_states["maintain"]
    times = ref["time_s"]
    future = times > 1e-8
    controls = (times >= -1e-8) & (times < 4.0 - 1e-8)

    if QA_ONLY_BRANCH in branch_states:
        rep = branch_states[QA_ONLY_BRANCH]
        pos_noise = float(
            np.linalg.norm(ref["position_ego0_m"][future, ego_index, :2] - rep["position_ego0_m"][future, ego_index, :2], axis=1).max()
        )
        spd_a = np.linalg.norm(ref["velocity_ego0_m_s"][future, ego_index, :2], axis=1)
        spd_b = np.linalg.norm(rep["velocity_ego0_m_s"][future, ego_index, :2], axis=1)
        spd_noise = float(np.abs(spd_a - spd_b).max())
        ctrl_noise = np.abs(ref["control"][controls, ego_index] - rep["control"][controls, ego_index]).max(axis=0)
    else:
        pos_noise, spd_noise, ctrl_noise = 0.0, 0.0, np.zeros(3)

    ctrl_lim = np.maximum(np.array([0.1, 0.05, 0.1]), ctrl_noise * 5.0)
    pos_lim = max(1.0, pos_noise * 5.0)
    spd_lim = max(0.5, spd_noise * 5.0)

    passed_pairs = 0
    for a_name, b_name in itertools.combinations(model_branches, 2):
        a, b = branch_states[a_name], branch_states[b_name]
        contact = min(first_ego_contact_time_s(branch_metas[a_name]), first_ego_contact_time_s(branch_metas[b_name]))
        c_mask = controls & (times + 0.05 < contact - 1e-8)
        s_mask = future & (times < contact - 1e-8)

        d_ctrl = np.abs(a["control"][:, ego_index] - b["control"][:, ego_index])
        d_pos = np.linalg.norm(a["position_ego0_m"][:, ego_index, :2] - b["position_ego0_m"][:, ego_index, :2], axis=1)
        s_a = np.linalg.norm(a["velocity_ego0_m_s"][:, ego_index, :2], axis=1)
        s_b = np.linalg.norm(b["velocity_ego0_m_s"][:, ego_index, :2], axis=1)
        d_spd = np.abs(s_a - s_b)

        ctrl_s = _longest_run_s(c_mask & np.any(d_ctrl >= ctrl_lim, axis=1), 0.05, intervals=True)
        pos_s = _longest_run_s(s_mask & (d_pos >= pos_lim), 0.05, intervals=False)
        spd_s = _longest_run_s(s_mask & (d_spd >= spd_lim), 0.05, intervals=False)
        if ctrl_s + 1e-8 >= 0.25 and max(pos_s, spd_s) + 1e-8 >= 0.50:
            passed_pairs += 1

    speed_t0 = float(np.linalg.norm(ref["velocity_ego0_m_s"][T0_PHYSICS_INDEX, ego_index, :2]))
    return {
        "passed_pairs": passed_pairs,
        "total_pairs": 10,
        "all_pairs_passed": passed_pairs == 10 and speed_t0 >= 2.5,
        "speed_t0_m_s": speed_t0,
        "repeat_ego_pos_noise_m": pos_noise,
    }


def audit_dataset_root(
    dataset_root: Path,
    split: Optional[str] = None,
    cross_check_root: Optional[Path] = None,
    cross_check_split: Optional[str] = None,
) -> Dict[str, Any]:
    """Audit a CARLA-Paired published dataset directory and optionally verify zero cross-split leakage."""
    root = Path(dataset_root)
    scene_ids = discover_scene_ids(root, split)

    templates = Counter()
    npc_styles = Counter()
    weathers = Counter()
    towns = Counter()
    effect_strengths = Counter()

    all_pairs_pass_count = 0
    total_pairs_passed = 0
    scenes_with_collision = 0
    branches_with_collision = 0
    scenes_with_pedestrians = 0
    scenes_with_unrelated = 0
    max_npc_diffs: List[float] = []
    max_repeat_noises: List[float] = []
    base_scene_ids: Dict[str, str] = {}
    per_scene: List[Dict[str, Any]] = []

    for scene_id in scene_ids:
        scene_dir = root / scene_id
        spec = read_json(scene_dir / "spec.json")
        frame_path = scene_dir / "common" / "frame.json"
        frame = read_json(frame_path) if frame_path.is_file() else None
        info = scene_metadata(spec)
        model_branches = resolve_model_branches(spec, frame)
        vehicle_roles = list(spec["vehicle_roles"])
        ego_idx = vehicle_roles.index("ego")

        templates[info["template"]] += 1
        npc_styles[info["npc_style"]] += 1
        weathers[info["weather"]] += 1
        towns[info["town"]] += 1
        base_scene_ids[scene_id] = info["base_scene_id"]

        if spec.get("pedestrians"):
            scenes_with_pedestrians += 1
        if info["unrelated_roles"]:
            scenes_with_unrelated += 1

        branch_states: Dict[str, Dict[str, np.ndarray]] = {}
        branch_metas: Dict[str, Dict[str, Any]] = {}
        for branch in model_branches + ([QA_ONLY_BRANCH] if (scene_dir / "common" / QA_ONLY_BRANCH / "states_ego0.npz").is_file() else []):
            branch_states[branch] = load_npz(scene_dir / "common" / branch / "states_ego0.npz")
            branch_metas[branch] = read_json(scene_dir / "branches" / branch / "meta.json")

        sep = _audit_five_action_separation(branch_states, branch_metas, model_branches, ego_index=ego_idx)
        total_pairs_passed += sep["passed_pairs"]
        if sep["all_pairs_passed"]:
            all_pairs_pass_count += 1

        scene_col = 0
        for branch in model_branches:
            if math.isfinite(first_ego_contact_time_s(branch_metas[branch])):
                scene_col += 1
        branches_with_collision += scene_col
        if scene_col > 0:
            scenes_with_collision += 1

        # Compute max pairwise non-ego XY diff across all 10 branch pairs
        times = branch_states["maintain"]["time_s"]
        future = times > 1e-8
        max_npc_diff = 0.0
        max_npc_rep_noise = 0.0
        for actor_idx in range(len(vehicle_roles)):
            if actor_idx == ego_idx:
                continue
            for a_name, b_name in itertools.combinations(model_branches, 2):
                d = float(
                    np.linalg.norm(
                        branch_states[a_name]["position_ego0_m"][future, actor_idx, :2]
                        - branch_states[b_name]["position_ego0_m"][future, actor_idx, :2],
                        axis=1,
                    ).max()
                )
                if d > max_npc_diff:
                    max_npc_diff = d
            if QA_ONLY_BRANCH in branch_states:
                r = float(
                    np.linalg.norm(
                        branch_states["maintain"]["position_ego0_m"][future, actor_idx, :2]
                        - branch_states[QA_ONLY_BRANCH]["position_ego0_m"][future, actor_idx, :2],
                        axis=1,
                    ).max()
                )
                if r > max_npc_rep_noise:
                    max_npc_rep_noise = r

        strength = "weak" if max_npc_diff <= 0.5 else ("medium" if max_npc_diff <= 1.0 else "strong")
        effect_strengths[strength] += 1
        max_npc_diffs.append(max_npc_diff)
        max_repeat_noises.append(max_npc_rep_noise)

        per_scene.append(
            {
                "scene_id": scene_id,
                "base_scene_id": info["base_scene_id"],
                "template": info["template"],
                "npc_style": info["npc_style"],
                "weather": info["weather"],
                "town": info["town"],
                "action_separation": sep,
                "max_npc_diff_m": max_npc_diff,
                "max_npc_repeat_noise_m": max_npc_rep_noise,
                "effect_strength": strength,
                "collision_branches": scene_col,
                "unrelated_role_count": len(info["unrelated_roles"]),
            }
        )

    leakage: Dict[str, Any] = {"checked": False}
    if cross_check_root is not None:
        other_ids = discover_scene_ids(Path(cross_check_root), cross_check_split)
        other_bases = {}
        for sid in other_ids:
            spec = read_json(Path(cross_check_root) / sid / "spec.json")
            other_bases[sid] = scene_metadata(spec)["base_scene_id"]
        overlap_scene_ids = sorted(set(scene_ids) & set(other_ids))
        overlap_base_ids = sorted(set(base_scene_ids.values()) & set(other_bases.values()))
        leakage = {
            "checked": True,
            "cross_check_root": str(cross_check_root),
            "other_scene_count": len(other_ids),
            "overlapping_scene_ids": overlap_scene_ids,
            "overlapping_base_scene_ids": overlap_base_ids,
            "leakage_free": (len(overlap_scene_ids) == 0 and len(overlap_base_ids) == 0),
        }

    n = max(len(scene_ids), 1)
    arr_diff = np.asarray(max_npc_diffs, dtype=np.float64) if max_npc_diffs else np.zeros(1)
    return {
        "dataset_root": str(root),
        "split": split,
        "scene_count": len(scene_ids),
        "unique_base_scene_count": len(set(base_scene_ids.values())),
        "distributions": {
            "templates": dict(templates.most_common()),
            "npc_styles": dict(npc_styles.most_common()),
            "weathers": dict(weathers.most_common()),
            "towns": dict(towns.most_common()),
            "effect_strengths": dict(effect_strengths.most_common()),
        },
        "action_separation_summary": {
            "scenes_all_10_pairs_passed": all_pairs_pass_count,
            "scenes_all_10_pairs_pass_rate": all_pairs_pass_count / n,
            "mean_passed_pairs_per_scene": total_pairs_passed / n,
        },
        "interaction_summary": {
            "max_npc_diff_mean_m": float(arr_diff.mean()),
            "max_npc_diff_median_m": float(np.median(arr_diff)),
            "max_npc_diff_p90_m": float(np.percentile(arr_diff, 90)),
            "max_npc_repeat_noise_p95_m": float(np.percentile(max_repeat_noises, 95)) if max_repeat_noises else 0.0,
            "scenes_with_collision": scenes_with_collision,
            "branches_with_collision": branches_with_collision,
            "branch_collision_rate": branches_with_collision / (5.0 * n),
            "scenes_with_pedestrians": scenes_with_pedestrians,
            "scenes_with_unrelated_roles": scenes_with_unrelated,
        },
        "leakage_check": leakage,
        "per_scene": per_scene,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Audit CARLA-Paired dataset health and cross-split leakage.")
    parser.add_argument("--dataset", type=Path, required=True, help="Published CARLA-Paired dataset root.")
    parser.add_argument("--split", type=str, default=None, help="Optional split name (e.g. evaluation, train, val).")
    parser.add_argument("--cross-check", type=Path, default=None, help="Optional second dataset root to check overlap.")
    parser.add_argument("--cross-check-split", type=str, default=None)
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON audit report.")
    args = parser.parse_args(argv)

    report = audit_dataset_root(args.dataset, args.split, args.cross_check, args.cross_check_split)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {k: v for k, v in report.items() if k != "per_scene"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
