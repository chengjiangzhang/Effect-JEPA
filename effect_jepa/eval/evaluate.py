"""Unified CLI evaluator for sanity baselines, Effect-JEPA (+ readout), and Residual Reuse.

Supports Protocol A (all 5 branches) and Protocol B (4 counterfactual branches given factual branch 0).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from ..config import load_config
from ..data.dataset import PairedSceneDataset, collate_paired_scenes
from ..models.effect_jepa import EffectJEPA
from ..models.readout import LatentReadoutHead
from .baselines import (
    ConstantVelocityNonReactiveBaseline,
    HistoryOnlyBaseline,
    OracleGTBaseline,
    ResidualReuseCounterfactualWrapper,
)
from .metrics import SceneEvalAccumulator


def _move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def _slice_scene_dict(batch: Dict[str, Any], idx: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v[idx].detach().cpu().numpy()
        elif isinstance(v, list):
            out[k] = v[idx]
    return out


@torch.no_grad()
def evaluate_jepa_model(
    jepa: EffectJEPA,
    readout: LatentReadoutHead,
    loader: DataLoader,
    device: torch.device,
    protocol: str = "protocol_a",
    use_residual_reuse: bool = False,
    factual_branch_idx: int = 0,
) -> Dict[str, Any]:
    """Run L1-L4 evaluation over ``loader`` for an Effect-JEPA + frozen readout pair."""
    jepa.eval()
    readout.eval()
    acc = SceneEvalAccumulator(protocol=protocol)
    rr = ResidualReuseCounterfactualWrapper(jepa, readout, factual_branch_idx=factual_branch_idx) if use_residual_reuse else None

    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        if rr is not None:
            pred_b = rr.predict_batch(batch)
        else:
            out = jepa.forward_paired(batch, protocol=protocol, factual_branch_idx=factual_branch_idx)
            dec = readout(
                out["z_pred"],
                batch["ego_hist_xyv"],
                batch["agent_t0_state"],
                batch["agent_valid_mask"],
            )
            pred_b = {
                "z_pred": out["z_pred"],
                "z_target": out["z_target"],
                "vis_mask": out["vis_mask"],
                "ego_fut_xyv": dec["ego_fut_xyv"],
                "agent_fut_xyv": dec["agent_fut_xyv"],
                "collision_score": torch.sigmoid(dec["collision_logit"]),
                "safety_cost": dec["safety_cost"],
            }

        b_size = batch["actions"].shape[0]
        m = batch["actions"].shape[1]
        eval_branches = [i for i in range(m) if i != factual_branch_idx] if protocol == "protocol_b" else list(range(m))

        for i in range(b_size):
            gt_i = _slice_scene_dict(raw_batch, i)
            if pred_b.get("z_target") is not None:
                gt_i["z_target"] = pred_b["z_target"][i].detach().cpu().numpy()
            if pred_b.get("vis_mask") is not None:
                gt_i["vis_mask"] = pred_b["vis_mask"][i].detach().cpu().numpy()

            pr_i = {
                "ego_fut_xyv": pred_b["ego_fut_xyv"][i].detach().cpu().numpy(),
                "agent_fut_xyv": pred_b["agent_fut_xyv"][i].detach().cpu().numpy(),
                "collision_score": pred_b["collision_score"][i].detach().cpu().numpy(),
                "safety_cost": pred_b["safety_cost"][i].detach().cpu().numpy(),
                "z_pred": pred_b["z_pred"][i].detach().cpu().numpy(),
            }
            acc.update(gt_i, pr_i, eval_branch_indices=eval_branches)

    return acc.summarize()


def evaluate_sanity_baseline(
    baseline_name: str,
    dataset: PairedSceneDataset,
    protocol: str = "protocol_a",
    factual_branch_idx: int = 0,
) -> Dict[str, Any]:
    """Run L1-L4 evaluation for ``history_only``, ``const_vel_non_reactive``, or ``oracle_gt``."""
    registry = {
        "history_only": HistoryOnlyBaseline,
        "const_vel_non_reactive": ConstantVelocityNonReactiveBaseline,
        "oracle_gt": OracleGTBaseline,
    }
    if baseline_name not in registry:
        raise ValueError(f"Unknown sanity baseline {baseline_name!r}; expected {list(registry)}")
    model = registry[baseline_name]()
    acc = SceneEvalAccumulator(protocol=protocol)

    for idx in range(len(dataset)):
        sample = dataset[idx]
        m = int(sample["actions"].shape[0])
        eval_branches = [i for i in range(m) if i != factual_branch_idx] if protocol == "protocol_b" else list(range(m))
        gt = {k: (v.numpy() if isinstance(v, torch.Tensor) else v) for k, v in sample.items()}
        pr = model.predict_scene(sample)
        acc.update(gt, pr, eval_branch_indices=eval_branches)
    return acc.summarize()


def format_markdown_summary(name: str, report: Dict[str, Any]) -> str:
    """Format a compact single-row Markdown table summary of L1-L4 overall metrics."""
    ov = report["overall_360"]
    l1, l2, l3, l4 = ov["L1_ego"], ov["L2_reactive"], ov["L3_invariance"], ov["L4_decision"]

    def _f(v: Optional[float]) -> str:
        return "N/A" if v is None else f"{v:.3f}"

    lines = [
        f"### Evaluation Summary: `{name}` ({report['protocol']}, N={ov['scene_count']})",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| L1 Ego ADE (m) | {_f(l1['ego_ade_m'])} |",
        f"| L1 Ego FDE (m) | {_f(l1['ego_fde_m'])} |",
        f"| L2 Reactive Delta MAE (m) | {_f(l2['reactive_delta_mae_m'])} |",
        f"| L2 Reactive Dir Cosine | {_f(l2['reactive_direction_cos'])} |",
        f"| L2 Effect Strength Macro-F1 | {_f(l2['effect_strength_macro_f1'])} |",
        f"| L3 Unrelated Max Drift (m) | {_f(l3['unrelated_max_drift_m'])} |",
        f"| L3 Non-Reactive Max Drift (m) | {_f(l3['non_reactive_max_drift_m'])} |",
        f"| L4 5-Way Traj Matching Top-1 | {_f(l4['traj_matching_top1_acc'])} |",
        f"| L4 5-Way Latent Matching Top-1 | {_f(l4['latent_matching_top1_acc'])} |",
        f"| L4 Collision AUROC | {_f(l4['collision_auroc'])} |",
        f"| L4 Safety Ranking Acc | {_f(l4['safety_pairwise_ranking_acc'])} |",
        f"| L4 Safety Top-1 Regret | {_f(l4['safety_top1_regret'])} |",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate Effect-JEPA or sanity baselines on CARLA-Paired.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--protocol", type=str, default="protocol_a", choices=("protocol_a", "protocol_b"))
    parser.add_argument("--baseline", type=str, default=None, choices=("history_only", "const_vel_non_reactive", "oracle_gt"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--feature-cache", type=Path, default=None)
    parser.add_argument("--jepa-ckpt", type=Path, default=None)
    parser.add_argument("--readout-ckpt", type=Path, default=None)
    parser.add_argument("--residual-reuse", action="store_true", help="Wrap JEPA model with Nov 2026 Residual Reuse (Protocol B).")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.baseline is not None:
        ds = PairedSceneDataset(args.dataset, split=args.split, feature_cache_dir=None, load_visuals=False)
        report = evaluate_sanity_baseline(args.baseline, ds, protocol=args.protocol)
        label = args.baseline
    else:
        if args.config is None or args.jepa_ckpt is None or args.readout_ckpt is None:
            raise ValueError("Evaluating a JEPA checkpoint requires --config, --jepa-ckpt, and --readout-ckpt")
        cfg = load_config(args.config)
        device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
        ds = PairedSceneDataset(
            args.dataset,
            split=args.split,
            feature_cache_dir=args.feature_cache,
            image_size=cfg.backbone.image_size,
            max_agents=cfg.data.max_agents,
            use_repeat_noise_floor=False,
        )
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_paired_scenes)
        jepa = EffectJEPA(cfg).to(device)
        jepa_state = torch.load(args.jepa_ckpt, map_location=device, weights_only=True)
        jepa.load_state_dict(jepa_state["model"] if "model" in jepa_state else jepa_state)

        readout = LatentReadoutHead(
            latent_dim=cfg.model.latent_dim,
            future_steps=cfg.data.future_steps,
            history_steps=cfg.data.history_steps,
        ).to(device)
        ro_state = torch.load(args.readout_ckpt, map_location=device, weights_only=True)
        readout.load_state_dict(ro_state["readout"] if "readout" in ro_state else ro_state)

        proto = "protocol_b" if args.residual_reuse else args.protocol
        report = evaluate_jepa_model(
            jepa=jepa,
            readout=readout,
            loader=loader,
            device=device,
            protocol=proto,
            use_residual_reuse=args.residual_reuse,
        )
        label = f"{cfg.experiment_name}{'_residual_reuse' if args.residual_reuse else ''}"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path = args.out.with_suffix(".md")
    md_text = format_markdown_summary(label, report)
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
