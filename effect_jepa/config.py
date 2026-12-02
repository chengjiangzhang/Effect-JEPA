"""Typed configuration dataclasses, YAML inheritance loader, and reproducibility helpers."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import random
from typing import Any, Dict, List, Tuple

import yaml


@dataclass
class BackboneConfig:
    name: str = "vjepa2"  # vjepa2 | dinov2 | dummy
    model_id: str = "facebook/vjepa2-vitl-fpc64-256"
    image_size: int = 256
    feature_dim: int = 1024
    patch_grid: Tuple[int, int] = (16, 16)
    dtype: str = "float16"


@dataclass
class DataConfig:
    history_steps: int = 5
    future_steps: int = 8
    max_agents: int = 8
    use_repeat_noise_floor: bool = True
    use_feature_cache: bool = True
    num_workers: int = 4


@dataclass
class BEVGridConfig:
    x_min: float = -16.0
    x_max: float = 48.0
    y_min: float = -24.0
    y_max: float = 24.0
    nx: int = 32
    ny: int = 24
    z_anchors: Tuple[float, ...] = (0.35, 1.05, 1.75)


@dataclass
class PredictorConfig:
    depth: int = 6
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    action_hidden_dim: int = 256
    abduction_context: bool = False


@dataclass
class ModelConfig:
    space_mode: str = "canonical_bev"  # canonical_bev | camera_tokens
    predictor_mode: str = "base_plus_effect"  # base_plus_effect | monolithic
    protocol_mode: str = "protocol_a"  # protocol_a | protocol_b
    latent_dim: int = 256
    bev_grid: BEVGridConfig = field(default_factory=BEVGridConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)


@dataclass
class LossConfig:
    paired_supervision: bool = True
    lambda_pred: float = 1.0
    lambda_effect: float = 2.0
    lambda_contrast: float = 0.5
    lambda_sparsity: float = 0.05
    contrast_temperature: float = 0.1
    repeat_deadzone_scale: float = 1.5
    use_covisibility_mask: bool = True


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 4
    lr: float = 3.0e-4
    weight_decay: float = 1.0e-2
    warmup_epochs: int = 3
    grad_clip_norm: float = 1.0
    amp_dtype: str = "bfloat16"
    val_every_epochs: int = 2
    save_every_epochs: int = 5


@dataclass
class ReadoutConfig:
    epochs: int = 30
    batch_size: int = 8
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    lambda_ego: float = 1.0
    lambda_agents: float = 1.5
    lambda_collision: float = 1.0
    lambda_safety_rank: float = 1.0


@dataclass
class ExperimentConfig:
    experiment_name: str = "effect_jepa_vjepa2"
    seed: int = 20261201
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    readout: ReadoutConfig = field(default_factory=ReadoutConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml_with_inheritance(path: Path, seen: List[Path] | None = None) -> Dict[str, Any]:
    resolved = path.resolve()
    seen_paths = list(seen or [])
    if resolved in seen_paths:
        raise ValueError(f"Cyclic base_config detected: {resolved}")
    seen_paths.append(resolved)

    raw = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a YAML mapping: {resolved}")

    base_ref = raw.pop("base_config", None)
    if base_ref:
        base_path = (resolved.parent / base_ref).resolve()
        base_dict = _load_yaml_with_inheritance(base_path, seen_paths)
        return _deep_merge(base_dict, raw)
    return raw


def _build_dataclass(cls: type, payload: Dict[str, Any]) -> Any:
    kwargs: Dict[str, Any] = {}
    for key, value in payload.items():
        if key == "patch_grid" and isinstance(value, list):
            kwargs[key] = (int(value[0]), int(value[1]))
        elif key == "z_anchors" and isinstance(value, list):
            kwargs[key] = tuple(float(v) for v in value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def config_from_dict(raw: Dict[str, Any]) -> ExperimentConfig:
    model_raw = dict(raw.get("model", {}))
    bev_cfg = _build_dataclass(BEVGridConfig, model_raw.pop("bev_grid", {}))
    pred_cfg = _build_dataclass(PredictorConfig, model_raw.pop("predictor", {}))
    model_cfg = ModelConfig(bev_grid=bev_cfg, predictor=pred_cfg, **model_raw)

    return ExperimentConfig(
        experiment_name=str(raw.get("experiment_name", "effect_jepa_vjepa2")),
        seed=int(raw.get("seed", 20261201)),
        backbone=_build_dataclass(BackboneConfig, raw.get("backbone", {})),
        data=_build_dataclass(DataConfig, raw.get("data", {})),
        model=model_cfg,
        loss=_build_dataclass(LossConfig, raw.get("loss", {})),
        train=_build_dataclass(TrainConfig, raw.get("train", {})),
        readout=_build_dataclass(ReadoutConfig, raw.get("readout", {})),
    )


def load_config(path: str | Path) -> ExperimentConfig:
    raw = _load_yaml_with_inheritance(Path(path))
    return config_from_dict(raw)


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
