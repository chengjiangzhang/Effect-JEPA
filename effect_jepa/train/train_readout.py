"""Stage-2 frozen-latent probe / readout training script for L1-L4 evaluation.

Keeps the Stage-1 Effect-JEPA model 100% frozen and trains an identical lightweight
``LatentReadoutHead`` across every model/ablation for apples-to-apples L1-L4 scoring.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from ..config import ExperimentConfig, load_config, set_seed
from ..data.dataset import PairedSceneDataset, collate_paired_scenes
from ..eval.evaluate import evaluate_jepa_model
from ..models.effect_jepa import EffectJEPA
from ..models.readout import LatentReadoutHead, ReadoutLoss
from .train_jepa import resolve_train_val_scene_ids


def _move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def run_readout_training(
    cfg: ExperimentConfig,
    jepa_ckpt: Path,
    dataset_root: Path,
    feature_cache_dir: Path,
    out_dir: Path,
    train_split: Optional[str] = "train",
    val_split: Optional[str] = "validation",
    device_str: str = "cuda",
    protocol: Optional[str] = None,
) -> Dict[str, Any]:
    set_seed(cfg.seed + 1000)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    proto = protocol or cfg.model.protocol_mode

    # Reuse exact split from Stage-1 if present alongside checkpoint, otherwise derive deterministically
    stage1_split = jepa_ckpt.parent / "split_used.json"
    if stage1_split.is_file():
        sp = json.loads(stage1_split.read_text(encoding="utf-8"))
        tr_ids, va_ids = sp["train_scene_ids"], sp["val_scene_ids"]
    else:
        tr_ids, va_ids = resolve_train_val_scene_ids(dataset_root, train_split, val_split, cfg.seed)

    train_ds = PairedSceneDataset(
        dataset_root=dataset_root,
        feature_cache_dir=feature_cache_dir,
        image_size=cfg.backbone.image_size,
        max_agents=cfg.data.max_agents,
        use_repeat_noise_floor=False,
        scene_ids=tr_ids,
    )
    val_ds = (
        PairedSceneDataset(
            dataset_root=dataset_root,
            feature_cache_dir=feature_cache_dir,
            image_size=cfg.backbone.image_size,
            max_agents=cfg.data.max_agents,
            use_repeat_noise_floor=False,
            scene_ids=va_ids,
        )
        if va_ids
        else None
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.readout.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_paired_scenes,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=cfg.readout.batch_size,
            shuffle=False,
            num_workers=cfg.data.num_workers,
            collate_fn=collate_paired_scenes,
        )
        if val_ds is not None
        else None
    )

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    jepa = EffectJEPA(cfg).to(device)
    ckpt = torch.load(jepa_ckpt, map_location=device, weights_only=True)
    jepa.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    jepa.eval()
    for p in jepa.parameters():
        p.requires_grad_(False)

    readout = LatentReadoutHead(
        latent_dim=cfg.model.latent_dim,
        future_steps=cfg.data.future_steps,
        history_steps=cfg.data.history_steps,
    ).to(device)
    criterion = ReadoutLoss(cfg.readout)
    optimizer = torch.optim.AdamW(readout.parameters(), lr=cfg.readout.lr, weight_decay=cfg.readout.weight_decay)

    best_val_loss = float("inf")
    log_path = out / "readout_metrics.jsonl"

    for epoch in range(cfg.readout.epochs):
        readout.train()
        tr_totals: Dict[str, float] = defaultdict(float)
        steps = 0
        for raw_batch in train_loader:
            batch = _move_batch(raw_batch, device)
            with torch.no_grad():
                jepa_out = jepa.forward_paired(batch, protocol=proto)
            optimizer.zero_grad(set_to_none=True)
            preds = readout(
                jepa_out["z_pred"],
                batch["ego_hist_xyv"],
                batch["agent_t0_state"],
                batch["agent_valid_mask"],
            )
            losses = criterion(preds, batch)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(readout.parameters(), 1.0)
            optimizer.step()
            steps += 1
            for k, v in losses.items():
                tr_totals[k] += float(v.detach().cpu().item())

        tr_avg = {k: v / max(steps, 1) for k, v in tr_totals.items()}
        rec: Dict[str, Any] = {"epoch": epoch + 1, "train": tr_avg}

        # Validation loss
        val_loss = tr_avg["loss"]
        if val_loader is not None:
            readout.eval()
            va_totals: Dict[str, float] = defaultdict(float)
            v_steps = 0
            with torch.no_grad():
                for raw_batch in val_loader:
                    batch = _move_batch(raw_batch, device)
                    jepa_out = jepa.forward_paired(batch, protocol=proto)
                    preds = readout(
                        jepa_out["z_pred"],
                        batch["ego_hist_xyv"],
                        batch["agent_t0_state"],
                        batch["agent_valid_mask"],
                    )
                    losses = criterion(preds, batch)
                    v_steps += 1
                    for k, v in losses.items():
                        va_totals[k] += float(v.detach().cpu().item())
            va_avg = {k: v / max(v_steps, 1) for k, v in va_totals.items()}
            rec["val"] = va_avg
            val_loss = va_avg["loss"]

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {"epoch": epoch + 1, "best_val": best_val_loss, "readout": readout.state_dict(), "protocol": proto},
                out / "readout_best.pt",
            )
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    torch.save(
        {"epoch": cfg.readout.epochs, "best_val": best_val_loss, "readout": readout.state_dict(), "protocol": proto},
        out / "readout_last.pt",
    )

    val_report = None
    if val_loader is not None:
        best_state = torch.load(out / "readout_best.pt", map_location=device, weights_only=True)
        readout.load_state_dict(best_state["readout"])
        val_report = evaluate_jepa_model(jepa, readout, val_loader, device, protocol=proto)
        (out / "val_eval.json").write_text(json.dumps(val_report, indent=2) + "\n", encoding="utf-8")

    return {
        "readout_best_ckpt": str(out / "readout_best.pt"),
        "best_val_loss": best_val_loss,
        "val_overall_360": val_report["overall_360"] if val_report else None,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train Stage-2 frozen-latent readout head.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--jepa-ckpt", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-split", type=str, default="train")
    parser.add_argument("--val-split", type=str, default="validation")
    parser.add_argument("--protocol", type=str, default=None, choices=("protocol_a", "protocol_b"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.readout.epochs = int(args.epochs)
    summary = run_readout_training(
        cfg=cfg,
        jepa_ckpt=args.jepa_ckpt,
        dataset_root=args.dataset,
        feature_cache_dir=args.feature_cache,
        out_dir=args.out,
        train_split=args.train_split,
        val_split=args.val_split,
        device_str=args.device,
        protocol=args.protocol,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
