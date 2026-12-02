"""Stage-1 training script for Effect-JEPA and all controlled ablations.

Trains on pre-extracted frozen visual features (V-JEPA 2 or DINOv2) in ``ego(t0)``
canonical space (or camera space for ablation A1), updating the EMA ``target_lifter``
after every step to guarantee collapse-free representations.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from ..config import ExperimentConfig, load_config, save_config, set_seed
from ..data.dataset import PairedSceneDataset, collate_paired_scenes
from ..data.schema import discover_scene_ids, read_json, scene_metadata
from ..models.effect_jepa import EffectJEPA
from ..models.losses import EffectJEPALoss


def resolve_train_val_scene_ids(
    dataset_root: Path,
    train_split: Optional[str],
    val_split: Optional[str],
    seed: int,
    val_fraction: float = 0.15,
) -> Tuple[List[str], List[str]]:
    """Resolve train/val scene IDs, falling back to leak-free ``base_scene_id`` grouping."""
    root = Path(dataset_root)
    if train_split and (root / "splits" / f"{train_split}.json").is_file():
        tr_ids = discover_scene_ids(root, train_split)
        if val_split and (root / "splits" / f"{val_split}.json").is_file():
            va_ids = discover_scene_ids(root, val_split)
            return tr_ids, va_ids
        if (root / "splits" / "validation.json").is_file():
            return tr_ids, discover_scene_ids(root, "validation")
        if (root / "splits" / "val.json").is_file():
            return tr_ids, discover_scene_ids(root, "val")

    all_ids = discover_scene_ids(root, None)
    by_base: Dict[str, List[str]] = defaultdict(list)
    for sid in all_ids:
        spec = read_json(root / sid / "spec.json")
        by_base[scene_metadata(spec)["base_scene_id"]].append(sid)

    bases = sorted(by_base.keys())
    rng = random.Random(seed)
    rng.shuffle(bases)
    n_val = max(1, int(round(len(bases) * val_fraction))) if len(bases) >= 2 else 0
    val_bases = set(bases[:n_val])
    tr_ids = sorted(sid for b, sids in by_base.items() if b not in val_bases for sid in sids)
    va_ids = sorted(sid for b, sids in by_base.items() if b in val_bases for sid in sids)
    if not tr_ids:
        tr_ids, va_ids = va_ids, []
    return tr_ids, va_ids


def _move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def _amp_dtype(cfg: ExperimentConfig, device: torch.device) -> Optional[torch.dtype]:
    if device.type != "cuda":
        return None
    if cfg.train.amp_dtype == "bfloat16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if cfg.train.amp_dtype == "float16":
        return torch.float16
    return None


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))


def _ema_momentum(step: int, total_steps: int, start: float = 0.996, end: float = 0.9995) -> float:
    progress = float(step) / float(max(1, total_steps))
    return start + (end - start) * progress


def train_one_epoch(
    model: EffectJEPA,
    criterion: EffectJEPALoss,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    cfg: ExperimentConfig,
    global_step: int,
    total_steps: int,
    warmup_steps: int,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Tuple[Dict[str, float], int]:
    model.train()
    amp_dt = _amp_dtype(cfg, device)
    totals: Dict[str, float] = defaultdict(float)
    steps = 0

    for raw_batch in loader:
        lr = _cosine_lr(global_step, total_steps, warmup_steps, cfg.train.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        batch = _move_batch(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)

        if amp_dt is not None:
            with torch.autocast(device_type="cuda", dtype=amp_dt):
                out = model.forward_paired(batch)
                losses = criterion(
                    z_pred=out["z_pred"],
                    z_target=out["z_target"],
                    vis_mask=out["vis_mask"],
                    delta_effect=out["delta_effect"],
                    z_repeat_target=out["z_repeat_target"],
                )
        else:
            out = model.forward_paired(batch)
            losses = criterion(
                z_pred=out["z_pred"],
                z_target=out["z_target"],
                vis_mask=out["vis_mask"],
                delta_effect=out["delta_effect"],
                z_repeat_target=out["z_repeat_target"],
            )

        loss = losses["loss"]
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip_norm)
            optimizer.step()

        model.update_target_lifter(momentum=_ema_momentum(global_step, total_steps))
        global_step += 1
        steps += 1
        for k, v in losses.items():
            totals[k] += float(v.detach().cpu().item())

    avg = {k: v / max(steps, 1) for k, v in totals.items()}
    return avg, global_step


@torch.no_grad()
def validate_one_epoch(
    model: EffectJEPA,
    criterion: EffectJEPALoss,
    loader: DataLoader,
    device: torch.device,
    cfg: ExperimentConfig,
) -> Dict[str, float]:
    model.eval()
    amp_dt = _amp_dtype(cfg, device)
    totals: Dict[str, float] = defaultdict(float)
    steps = 0

    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        if amp_dt is not None:
            with torch.autocast(device_type="cuda", dtype=amp_dt):
                out = model.forward_paired(batch)
                losses = criterion(
                    z_pred=out["z_pred"],
                    z_target=out["z_target"],
                    vis_mask=out["vis_mask"],
                    delta_effect=out["delta_effect"],
                    z_repeat_target=out["z_repeat_target"],
                )
        else:
            out = model.forward_paired(batch)
            losses = criterion(
                z_pred=out["z_pred"],
                z_target=out["z_target"],
                vis_mask=out["vis_mask"],
                delta_effect=out["delta_effect"],
                z_repeat_target=out["z_repeat_target"],
            )
        steps += 1
        for k, v in losses.items():
            totals[k] += float(v.detach().cpu().item())
    return {k: v / max(steps, 1) for k, v in totals.items()}


def run_training(
    cfg: ExperimentConfig,
    dataset_root: Path,
    feature_cache_dir: Path,
    out_dir: Path,
    train_split: Optional[str] = "train",
    val_split: Optional[str] = "validation",
    device_str: str = "cuda",
    resume_ckpt: Optional[Path] = None,
) -> Dict[str, Any]:
    set_seed(cfg.seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "resolved_config.yaml")

    tr_ids, va_ids = resolve_train_val_scene_ids(dataset_root, train_split, val_split, cfg.seed)
    (out / "split_used.json").write_text(
        json.dumps({"train_scene_ids": tr_ids, "val_scene_ids": va_ids}, indent=2) + "\n", encoding="utf-8"
    )

    train_ds = PairedSceneDataset(
        dataset_root=dataset_root,
        feature_cache_dir=feature_cache_dir,
        image_size=cfg.backbone.image_size,
        max_agents=cfg.data.max_agents,
        use_repeat_noise_floor=cfg.data.use_repeat_noise_floor,
        scene_ids=tr_ids,
    )
    val_ds = (
        PairedSceneDataset(
            dataset_root=dataset_root,
            feature_cache_dir=feature_cache_dir,
            image_size=cfg.backbone.image_size,
            max_agents=cfg.data.max_agents,
            use_repeat_noise_floor=cfg.data.use_repeat_noise_floor,
            scene_ids=va_ids,
        )
        if va_ids
        else None
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_paired_scenes,
        pin_memory=(device_str == "cuda" and torch.cuda.is_available()),
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=cfg.train.batch_size,
            shuffle=False,
            num_workers=cfg.data.num_workers,
            collate_fn=collate_paired_scenes,
        )
        if val_ds is not None
        else None
    )

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    model = EffectJEPA(cfg).to(device)
    criterion = EffectJEPALoss(cfg.loss)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)

    amp_dt = _amp_dtype(cfg, device)
    use_scaler = (amp_dt == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    start_epoch = 0
    global_step = 0
    best_val = float("inf")
    if resume_ckpt is not None and resume_ckpt.is_file():
        ckpt = torch.load(resume_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        best_val = float(ckpt.get("best_val", float("inf")))

    total_steps = max(1, cfg.train.epochs * len(train_loader))
    warmup_steps = cfg.train.warmup_epochs * len(train_loader)
    log_path = out / "metrics.jsonl"

    last_train_stats: Dict[str, float] = {}
    last_val_stats: Dict[str, float] = {}

    for epoch in range(start_epoch, cfg.train.epochs):
        tr_stats, global_step = train_one_epoch(
            model, criterion, train_loader, optimizer, device, cfg, global_step, total_steps, warmup_steps, scaler
        )
        last_train_stats = tr_stats
        record: Dict[str, Any] = {"epoch": epoch + 1, "global_step": global_step, "train": tr_stats}

        should_val = val_loader is not None and (
            (epoch + 1) % cfg.train.val_every_epochs == 0 or epoch + 1 == cfg.train.epochs
        )
        if should_val and val_loader is not None:
            va_stats = validate_one_epoch(model, criterion, val_loader, device, cfg)
            last_val_stats = va_stats
            record["val"] = va_stats
            if va_stats["loss"] < best_val:
                best_val = va_stats["loss"]
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "global_step": global_step,
                        "best_val": best_val,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "config": cfg.to_dict(),
                    },
                    out / "best.pt",
                )
        elif val_loader is None and tr_stats["loss"] < best_val:
            best_val = tr_stats["loss"]
            torch.save(
                {
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "best_val": best_val,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg.to_dict(),
                },
                out / "best.pt",
            )

        if (epoch + 1) % cfg.train.save_every_epochs == 0 or epoch + 1 == cfg.train.epochs:
            torch.save(
                {
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "best_val": best_val,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg.to_dict(),
                },
                out / "last.pt",
            )

        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        print(f"[{cfg.experiment_name}] epoch {epoch + 1}/{cfg.train.epochs} {record}", flush=True)

    return {
        "out_dir": str(out),
        "best_val_loss": best_val,
        "last_train": last_train_stats,
        "last_val": last_val_stats,
        "best_ckpt": str(out / "best.pt"),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train Stage-1 Effect-JEPA or ablation model.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-split", type=str, default="train")
    parser.add_argument("--val-split", type=str, default="validation")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.train.epochs = int(args.epochs)
    summary = run_training(
        cfg=cfg,
        dataset_root=args.dataset,
        feature_cache_dir=args.feature_cache,
        out_dir=args.out,
        train_split=args.train_split,
        val_split=args.val_split,
        device_str=args.device,
        resume_ckpt=args.resume,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
