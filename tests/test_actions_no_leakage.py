"""Strict anti-leakage tests for ``effect_jepa.data.actions``."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from effect_jepa.data.actions import ACTION_STEP_DIM, encode_branch_action
from effect_jepa.data.dataset import PairedSceneDataset
from effect_jepa.data.schema import FUTURE_STEPS, read_json


def test_action_encoding_shapes_and_distinctness(synthetic_dataset: dict[str, Path]) -> None:
    spec = read_json(synthetic_dataset["dataset"] / "scene_0000" / "spec.json")
    branches = spec["action"]["profile_order"]
    tensors = {}
    for b in branches:
        enc = encode_branch_action(spec, b, measured_t0_speed_m_s=8.0)
        arr = enc.to_step_tensor()
        assert arr.shape == (FUTURE_STEPS, ACTION_STEP_DIM)
        assert np.isfinite(arr).all()
        tensors[b] = arr

    # All 5 branches must produce distinct action tensors
    for i, a in enumerate(branches):
        for b in branches[i + 1 :]:
            assert not np.allclose(tensors[a], tensors[b]), f"Branches {a} and {b} produced identical actions"


def test_yield_wait_and_collision_future_mutations_never_leak_into_actions(synthetic_dataset: dict[str, Path], tmp_path: Path) -> None:
    """Mutating future ego trajectories (t > 0) and collisions MUST produce bit-identical action tensors."""
    ds_root = synthetic_dataset["dataset"]
    ds_before = PairedSceneDataset(ds_root, split="train", load_visuals=False)
    sample_before = ds_before[0]
    actions_before = sample_before["actions"].numpy().copy()

    # Severely corrupt future ego trajectories (t > 0) and collision logs on yield_wait & accelerate
    for branch in ("yield_wait", "accelerate"):
        npz_path = ds_root / "scene_0000" / "common" / branch / "states_ego0.npz"
        with np.load(npz_path, allow_pickle=False) as loaded:
            data = {k: loaded[k].copy() for k in loaded.files}
        future = data["time_s"] > 1e-8
        data["position_ego0_m"][future, 0] += 999.0
        data["velocity_ego0_m_s"][future, 0] = 0.0
        np.savez_compressed(npz_path, **data)

        meta_path = ds_root / "scene_0000" / "branches" / branch / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["collisions"] = [{"time_s": 0.5, "role": "ego", "other_role": "npc_reactive"}]
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    ds_after = PairedSceneDataset(ds_root, split="train", load_visuals=False)
    actions_after = ds_after[0]["actions"].numpy()
    np.testing.assert_array_equal(actions_before, actions_after)
