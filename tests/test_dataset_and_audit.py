"""Tests for PairedSceneDataset, collation, feature caching, and Phase 0 audit CLI."""
from __future__ import annotations

from pathlib import Path

import torch

from effect_jepa.data.audit_dataset import audit_dataset_root
from effect_jepa.data.dataset import PairedSceneDataset, collate_paired_scenes
from effect_jepa.data.schema import FUTURE_STEPS, HISTORY_STEPS


def test_paired_dataset_with_feature_cache_and_repeat_floor(synthetic_dataset: dict[str, Path]) -> None:
    ds = PairedSceneDataset(
        dataset_root=synthetic_dataset["dataset"],
        split="train",
        feature_cache_dir=synthetic_dataset["cache"],
        max_agents=4,
        use_repeat_noise_floor=True,
    )
    assert len(ds) == 3
    item = ds[0]
    assert item["branch_names"][0] == "maintain"
    assert "maintain_repeat" not in item["branch_names"]
    assert item["history_features"].shape == (HISTORY_STEPS, 6, 4, 4, 32)
    assert item["future_features"].shape == (5, FUTURE_STEPS, 6, 4, 4, 32)
    assert item["has_repeat_features"].item() is True
    assert item["repeat_future_features"].shape == (FUTURE_STEPS, 6, 4, 4, 32)
    assert item["agent_unrelated_mask"].sum().item() == 1

    batch = collate_paired_scenes([ds[0], ds[1]])
    assert batch["history_features"].shape == (2, HISTORY_STEPS, 6, 4, 4, 32)
    assert batch["actions"].shape == (2, 5, FUTURE_STEPS, 25)
    assert batch["repeat_future_features"].shape == (2, FUTURE_STEPS, 6, 4, 4, 32)


def test_paired_dataset_raw_images(synthetic_dataset: dict[str, Path]) -> None:
    ds = PairedSceneDataset(
        dataset_root=synthetic_dataset["dataset"],
        scene_ids=["scene_0000"],
        feature_cache_dir=None,
        image_size=32,
        load_visuals=True,
    )
    item = ds[0]
    assert item["history_images"].shape == (HISTORY_STEPS, 6, 3, 32, 32)
    assert item["future_images"].shape == (5, FUTURE_STEPS, 6, 3, 32, 32)


def test_audit_dataset_and_cross_split_leakage(synthetic_dataset: dict[str, Path]) -> None:
    root = synthetic_dataset["dataset"]
    clean = audit_dataset_root(root, split="train", cross_check_root=root, cross_check_split="validation")
    assert clean["scene_count"] == 3
    assert clean["leakage_check"]["checked"] is True
    assert clean["leakage_check"]["leakage_free"] is True
    assert clean["interaction_summary"]["scenes_with_collision"] == 3
    assert clean["interaction_summary"]["scenes_with_unrelated_roles"] == 3

    leaked = audit_dataset_root(root, split="train", cross_check_root=root, cross_check_split="train")
    assert leaked["leakage_check"]["leakage_free"] is False
    assert len(leaked["leakage_check"]["overlapping_base_scene_ids"]) == 3
