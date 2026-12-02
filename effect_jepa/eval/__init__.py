"""Four-layer causal evaluation harness and built-in baselines for CARLA-Paired."""
from .baselines import (
    ConstantVelocityNonReactiveBaseline,
    HistoryOnlyBaseline,
    OracleGTBaseline,
    ResidualReuseCounterfactualWrapper,
)
from .metrics import SceneEvalAccumulator, evaluate_scene_prediction

__all__ = [
    "ConstantVelocityNonReactiveBaseline",
    "HistoryOnlyBaseline",
    "OracleGTBaseline",
    "ResidualReuseCounterfactualWrapper",
    "SceneEvalAccumulator",
    "evaluate_scene_prediction",
]
