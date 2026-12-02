"""Frozen visual backbone wrappers (V-JEPA 2 default, DINOv2 switchable) and feature caching."""
from .visual import VisualBackbone, build_visual_backbone

__all__ = ["VisualBackbone", "build_visual_backbone"]
