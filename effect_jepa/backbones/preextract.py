"""Offline 6-camera 2Hz frozen feature pre-extraction CLI for CARLA-Paired datasets.

Caches one ``.pt`` file per ``(scene_id, branch)`` including ``maintain_repeat`` (when present)
so Stage 1 Effect-JEPA training and ablations run >10x faster with zero redundant vision encoding.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import torch

from ..config import BackboneConfig, load_config
from ..data.dataset import _load_branch_images
from ..data.schema import (
    QA_ONLY_BRANCH,
    SAMPLE_STEPS,
    discover_scene_ids,
    read_json,
    resolve_model_branches,
)
from .visual import build_visual_backbone


def preextract_dataset(
    dataset_root: Path,
    cache_dir: Path,
    backbone_cfg: BackboneConfig,
    split: Optional[str] = None,
    device: str = "cuda",
    include_repeat: bool = True,
    overwrite: bool = False,
) -> dict:
    """Extract and persist causal visual patch grids for all branches in ``dataset_root``."""
    root = Path(dataset_root)
    out = Path(cache_dir)
    out.mkdir(parents=True, exist_ok=True)

    run_device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    save_dtype = torch.float16 if backbone_cfg.dtype == "float16" else torch.float32
    amp_dtype = torch.bfloat16 if (run_device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    backbone = build_visual_backbone(backbone_cfg).to(run_device).eval()
    scene_ids = discover_scene_ids(root, split)
    sample_indices = list(range(SAMPLE_STEPS))

    written = 0
    skipped = 0
    for idx, scene_id in enumerate(scene_ids, 1):
        scene_dir = root / scene_id
        spec = read_json(scene_dir / "spec.json")
        frame_path = scene_dir / "common" / "frame.json"
        frame = read_json(frame_path) if frame_path.is_file() else None
        branches = resolve_model_branches(spec, frame)
        if include_repeat and (scene_dir / "branches" / QA_ONLY_BRANCH / "meta.json").is_file():
            branches = branches + [QA_ONLY_BRANCH]

        scene_out = out / scene_id
        scene_out.mkdir(parents=True, exist_ok=True)
        for branch in branches:
            target = scene_out / f"{branch}.pt"
            if target.is_file() and not overwrite:
                skipped += 1
                continue
            imgs = _load_branch_images(scene_dir / "branches" / branch, sample_indices, backbone_cfg.image_size)
            imgs_t = torch.from_numpy(imgs).unsqueeze(0).to(run_device, non_blocking=True)  # [1, 13, 6, 3, H, W]
            with torch.no_grad():
                if run_device.type == "cuda":
                    with torch.autocast(device_type="cuda", dtype=amp_dtype):
                        feats = backbone.encode_causal_video(imgs_t)
                else:
                    feats = backbone.encode_causal_video(imgs_t)
            payload = {
                "scene_id": scene_id,
                "branch": branch,
                "backbone": backbone_cfg.name,
                "model_id": backbone_cfg.model_id,
                "image_size": backbone_cfg.image_size,
                "features": feats.squeeze(0).to(dtype=save_dtype, device="cpu"),  # [13, 6, Hf, Wf, D]
            }
            tmp = target.with_suffix(".pt.tmp")
            torch.save(payload, tmp)
            tmp.replace(target)
            written += 1
        if idx % 20 == 0 or idx == len(scene_ids):
            print(f"[preextract] {idx}/{len(scene_ids)} scenes done (written={written}, skipped={skipped})", flush=True)

    meta = {
        "dataset_root": str(root),
        "split": split,
        "backbone": backbone_cfg.name,
        "model_id": backbone_cfg.model_id,
        "image_size": backbone_cfg.image_size,
        "feature_dim": backbone.feature_dim,
        "patch_grid": list(backbone.patch_grid),
        "scene_count": len(scene_ids),
        "written": written,
        "skipped": skipped,
    }
    (out / "cache_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Pre-extract frozen 6-camera V-JEPA 2 / DINOv2 features.")
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML config.")
    parser.add_argument("--dataset", type=Path, required=True, help="CARLA-Paired published dataset root.")
    parser.add_argument("--out", type=Path, required=True, help="Output feature cache directory.")
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    summary = preextract_dataset(
        dataset_root=args.dataset,
        cache_dir=args.out,
        backbone_cfg=cfg.backbone,
        split=args.split,
        device=args.device,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
