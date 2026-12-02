"""Four-layer causal evaluation suite in the shared ``ego(t0)`` coordinate frame.

Layers:
    L1: Ego Execution Fidelity (ADE, FDE, speed MAE)
    L2: Reactive Actor Fidelity (pairwise XY delta MAE/Pearson r, direction cosine, effect-strength F1, reactive ADE)
    L3: Causal Locality & Invariance (cross-branch drift on declared ``unrelated_roles`` & GT non-reactive agents)
    L4: Decision & Policy Ranking (5-way action-future matching Top-1 & MRR, collision AUROC, safety ranking acc & regret)

Supports both Protocol A (all 5 model branches) and Protocol B (strictly scoring the 4
counterfactual branches while excluding the observed factual branch from free credit).
"""
from __future__ import annotations

from collections import defaultdict
import itertools
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _effect_bucket(max_diff_m: float) -> int:
    """CARLA-Paired engineering buckets: 0=weak (<=0.5m), 1=medium (0.5-1.0m), 2=strong (>1.0m)."""
    if max_diff_m <= 0.5:
        return 0
    if max_diff_m <= 1.0:
        return 1
    return 2


def _binary_auroc(labels: np.ndarray, scores: np.ndarray) -> Optional[float]:
    """Exact rank-based AUROC without requiring scikit-learn."""
    y = np.asarray(labels, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    pos = y > 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average rank
    sorted_s = s[order]
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = ranks[pos].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _pearson_r(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if len(x) < 2:
        return None
    vx = x - x.mean()
    vy = y - y.mean()
    denom = float(np.sqrt((vx * vx).sum() * (vy * vy).sum()))
    if denom < 1e-12:
        return 0.0
    return float((vx * vy).sum() / denom)


def _macro_f1(gt_cls: Sequence[int], pred_cls: Sequence[int], num_classes: int = 3) -> float:
    gt = np.asarray(gt_cls, dtype=np.int64)
    pr = np.asarray(pred_cls, dtype=np.int64)
    f1s: List[float] = []
    for c in range(num_classes):
        tp = int(((gt == c) & (pr == c)).sum())
        fp = int(((gt != c) & (pr == c)).sum())
        fn = int(((gt == c) & (pr != c)).sum())
        if tp + fp + fn == 0:
            continue
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def evaluate_scene_prediction(
    gt: Dict[str, Any],
    pred: Dict[str, Any],
    eval_branch_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Compute per-scene L1-L4 statistics from numpy arrays in ``ego(t0)`` frame.

    Expected shapes (single scene, M=5 model branches):
        gt/pred["ego_fut_xyv"]: ``[M, T, 4]``
        gt/pred["agent_fut_xyv"]: ``[M, K, T, 4]``
        gt["agent_valid_mask"]: ``[K]`` bool
        gt["agent_unrelated_mask"]: ``[K]`` bool
        gt["agent_repeat_noise_m"]: ``[K]`` float
        gt["branch_collision"]: ``[M]`` float (0/1)
        gt["branch_safety_cost"]: ``[M]`` float
        pred["collision_score"]: ``[M]`` float (prob or logit)
        pred["safety_cost"]: ``[M]`` float (lower = safer)
        Optional pred/gt["z_pred"], gt["z_target"], gt["vis_mask"]: ``[M, T, S, D]`` / ``[M, T, S]``
    """
    gt_ego = np.asarray(gt["ego_fut_xyv"], dtype=np.float64)
    pr_ego = np.asarray(pred["ego_fut_xyv"], dtype=np.float64)
    gt_ag = np.asarray(gt["agent_fut_xyv"], dtype=np.float64)
    pr_ag = np.asarray(pred["agent_fut_xyv"], dtype=np.float64)
    valid_mask = np.asarray(gt["agent_valid_mask"], dtype=bool)
    unrelated_mask = np.asarray(gt["agent_unrelated_mask"], dtype=bool)
    rep_noise = np.asarray(gt["agent_repeat_noise_m"], dtype=np.float64)
    gt_col = np.asarray(gt["branch_collision"], dtype=np.float64)
    gt_cost = np.asarray(gt["branch_safety_cost"], dtype=np.float64)
    pr_col = np.asarray(pred["collision_score"], dtype=np.float64)
    pr_cost = np.asarray(pred["safety_cost"], dtype=np.float64)

    m = gt_ego.shape[0]
    b_idx = list(range(m)) if eval_branch_indices is None else list(eval_branch_indices)
    pairs = list(itertools.combinations(b_idx, 2))

    # --- L1: Ego Execution Fidelity ---
    ego_xy_err = np.linalg.norm(pr_ego[b_idx, :, :2] - gt_ego[b_idx, :, :2], axis=-1)  # [Mb, T]
    ego_ade = float(ego_xy_err.mean())
    ego_fde = float(ego_xy_err[:, -1].mean())
    gt_spd = np.linalg.norm(gt_ego[b_idx, :, 2:4], axis=-1)
    pr_spd = np.linalg.norm(pr_ego[b_idx, :, 2:4], axis=-1)
    ego_spd_mae = float(np.abs(pr_spd - gt_spd).mean())

    # --- L2: Reactive Actor Fidelity & L3: Causal Locality / Unrelated Invariance ---
    valid_indices = np.flatnonzero(valid_mask)
    gt_scene_max_diff = 0.0
    pr_scene_max_diff = 0.0
    reactive_delta_maes: List[float] = []
    reactive_dir_cos: List[float] = []
    reactive_agent_ades: List[float] = []
    unrelated_max_drifts: List[float] = []
    unrelated_mean_drifts: List[float] = []
    non_reactive_max_drifts: List[float] = []

    for k in valid_indices:
        k_int = int(k)
        noise_k = float(rep_noise[k_int])
        react_thresh = max(0.5, 5.0 * noise_k)
        non_react_thresh = max(0.1, 2.0 * noise_k)

        gt_k_max = 0.0
        pr_k_max = 0.0
        pr_k_pair_drifts: List[float] = []

        for i, j in pairs:
            gt_vec = gt_ag[i, k_int, :, :2] - gt_ag[j, k_int, :, :2]  # [T, 2]
            pr_vec = pr_ag[i, k_int, :, :2] - pr_ag[j, k_int, :, :2]  # [T, 2]
            gt_d = np.linalg.norm(gt_vec, axis=-1)  # [T]
            pr_d = np.linalg.norm(pr_vec, axis=-1)  # [T]
            peak_t = int(gt_d.argmax())
            gt_pair_max = float(gt_d[peak_t])
            pr_pair_max = float(pr_d.max())

            gt_k_max = max(gt_k_max, gt_pair_max)
            pr_k_max = max(pr_k_max, pr_pair_max)
            pr_k_pair_drifts.append(pr_pair_max)

            if gt_pair_max > react_thresh:
                reactive_delta_maes.append(abs(pr_pair_max - gt_pair_max))
                gv = gt_vec[peak_t]
                pv = pr_vec[peak_t]
                gn = float(np.linalg.norm(gv))
                pn = float(np.linalg.norm(pv))
                if gn > 1e-6 and pn > 1e-6:
                    reactive_dir_cos.append(float(np.dot(gv, pv) / (gn * pn)))
                else:
                    reactive_dir_cos.append(0.0)

        gt_scene_max_diff = max(gt_scene_max_diff, gt_k_max)
        pr_scene_max_diff = max(pr_scene_max_diff, pr_k_max)

        if gt_k_max > react_thresh:
            ag_err = np.linalg.norm(pr_ag[b_idx, k_int, :, :2] - gt_ag[b_idx, k_int, :, :2], axis=-1)
            reactive_agent_ades.append(float(ag_err.mean()))

        if unrelated_mask[k_int]:
            unrelated_max_drifts.append(pr_k_max)
            unrelated_mean_drifts.append(float(np.mean(pr_k_pair_drifts)) if pr_k_pair_drifts else 0.0)
        elif gt_k_max <= non_react_thresh:
            non_reactive_max_drifts.append(pr_k_max)

    # --- L4: Decision & Policy Ranking ---
    # 1. Within-scene branch-to-GT matching (mean-centered across evaluated branches so static scene cancels)
    mb = len(b_idx)
    gt_feats = [gt_ego[b_idx, :, :2].reshape(mb, -1)]
    pr_feats = [pr_ego[b_idx, :, :2].reshape(mb, -1)]
    if len(valid_indices) > 0:
        gt_feats.append(gt_ag[b_idx][:, valid_indices, :, :2].reshape(mb, -1))
        pr_feats.append(pr_ag[b_idx][:, valid_indices, :, :2].reshape(mb, -1))
    gt_mat = np.concatenate(gt_feats, axis=-1)  # [Mb, F]
    pr_mat = np.concatenate(pr_feats, axis=-1)  # [Mb, F]
    gt_c = gt_mat - gt_mat.mean(axis=0, keepdims=True)
    pr_c = pr_mat - pr_mat.mean(axis=0, keepdims=True)
    dist_mat = np.linalg.norm(pr_c[:, None, :] - gt_c[None, :, :], axis=-1)  # [Mb, Mb]

    match_hits = 0
    mrr_sum = 0.0
    for row_i in range(mb):
        # Deterministic tie-breaking: if all predicted branches are identical, match is chance (1/mb)
        if np.allclose(pr_c, 0.0, atol=1e-9):
            match_hits_inc = 1.0 / mb
            mrr_inc = sum(1.0 / r for r in range(1, mb + 1)) / mb
            match_hits += match_hits_inc
            mrr_sum += mrr_inc
        else:
            order = np.argsort(dist_mat[row_i])
            rank = int(np.flatnonzero(order == row_i)[0]) + 1
            if rank == 1:
                match_hits += 1.0
            mrr_sum += 1.0 / rank
    traj_match_top1 = float(match_hits / mb)
    traj_match_mrr = float(mrr_sum / mb)

    # 2. Optional latent 5-way matching accuracy
    latent_match_top1: Optional[float] = None
    if "z_pred" in pred and "z_target" in gt and pred["z_pred"] is not None and gt["z_target"] is not None:
        zp = np.asarray(pred["z_pred"], dtype=np.float64)[b_idx]  # [Mb, T, S, D]
        zt = np.asarray(gt["z_target"], dtype=np.float64)[b_idx]
        if "vis_mask" in gt and gt["vis_mask"] is not None:
            vm = np.asarray(gt["vis_mask"], dtype=bool)[b_idx]
            common_v = vm.all(axis=0, keepdims=True)
            w = (common_v if common_v.any() else vm)[..., None].astype(np.float64)
            zp_pool = ((zp - zp.mean(axis=0, keepdims=True)) * w).sum(axis=2) / np.maximum(w.sum(axis=2), 1.0)
            zt_pool = ((zt - zt.mean(axis=0, keepdims=True)) * w).sum(axis=2) / np.maximum(w.sum(axis=2), 1.0)
        else:
            zp_pool = (zp - zp.mean(axis=0, keepdims=True)).mean(axis=2)
            zt_pool = (zt - zt.mean(axis=0, keepdims=True)).mean(axis=2)
        zp_v = zp_pool.reshape(mb, -1)
        zt_v = zt_pool.reshape(mb, -1)
        zp_n = zp_v / np.maximum(np.linalg.norm(zp_v, axis=-1, keepdims=True), 1e-8)
        zt_n = zt_v / np.maximum(np.linalg.norm(zt_v, axis=-1, keepdims=True), 1e-8)
        sim = zp_n @ zt_n.T
        if np.allclose(zp_v, 0.0, atol=1e-9):
            latent_match_top1 = float(1.0 / mb)
        else:
            latent_match_top1 = float((sim.argmax(axis=-1) == np.arange(mb)).mean())

    # 3. Pairwise safety ranking accuracy & Top-1 safety regret
    rank_correct = 0.0
    rank_total = 0
    for i, j in pairs:
        diff_gt = gt_cost[i] - gt_cost[j]
        if abs(diff_gt) <= 0.05:
            continue
        rank_total += 1
        diff_pr = pr_cost[i] - pr_cost[j]
        if abs(diff_pr) <= 1e-9:
            rank_correct += 0.5  # exact tie counts as chance
        elif (diff_gt > 0.0 and diff_pr > 0.0) or (diff_gt < 0.0 and diff_pr < 0.0):
            rank_correct += 1.0

    # Top-1 safety regret (average over ties in predicted minimum cost)
    sub_pr_cost = pr_cost[b_idx]
    sub_gt_cost = gt_cost[b_idx]
    min_pr = sub_pr_cost.min()
    tied_best = np.flatnonzero(np.isclose(sub_pr_cost, min_pr, atol=1e-9))
    chosen_gt_cost = float(sub_gt_cost[tied_best].mean())
    safety_regret = float(chosen_gt_cost - sub_gt_cost.min())

    return {
        "scene_id": gt.get("scene_id", "unknown"),
        "template": gt.get("template", "unknown"),
        "npc_style": gt.get("npc_style", "unknown"),
        "weather": gt.get("weather", "unknown"),
        "front_primary": bool(gt.get("front_primary", True)),
        "ego_ade_m": ego_ade,
        "ego_fde_m": ego_fde,
        "ego_speed_mae_m_s": ego_spd_mae,
        "gt_max_npc_diff_m": gt_scene_max_diff,
        "pred_max_npc_diff_m": pr_scene_max_diff,
        "gt_effect_bucket": _effect_bucket(gt_scene_max_diff),
        "pred_effect_bucket": _effect_bucket(pr_scene_max_diff),
        "reactive_delta_maes": reactive_delta_maes,
        "reactive_dir_cos": reactive_dir_cos,
        "reactive_agent_ades": reactive_agent_ades,
        "unrelated_max_drifts": unrelated_max_drifts,
        "unrelated_mean_drifts": unrelated_mean_drifts,
        "non_reactive_max_drifts": non_reactive_max_drifts,
        "traj_match_top1": traj_match_top1,
        "traj_match_mrr": traj_match_mrr,
        "latent_match_top1": latent_match_top1,
        "rank_correct": rank_correct,
        "rank_total": rank_total,
        "safety_regret": safety_regret,
        "gt_collisions": gt_col[b_idx].tolist(),
        "pred_collision_scores": pr_col[b_idx].tolist(),
    }


def _aggregate_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"scene_count": 0}

    gt_diffs = np.array([r["gt_max_npc_diff_m"] for r in rows], dtype=np.float64)
    pr_diffs = np.array([r["pred_max_npc_diff_m"] for r in rows], dtype=np.float64)
    gt_b = [r["gt_effect_bucket"] for r in rows]
    pr_b = [r["pred_effect_bucket"] for r in rows]

    react_maes = [v for r in rows for v in r["reactive_delta_maes"]]
    react_cos = [v for r in rows for v in r["reactive_dir_cos"]]
    react_ades = [v for r in rows for v in r["reactive_agent_ades"]]
    unrel_max = [v for r in rows for v in r["unrelated_max_drifts"]]
    unrel_mean = [v for r in rows for v in r["unrelated_mean_drifts"]]
    nonreact_max = [v for r in rows for v in r["non_reactive_max_drifts"]]
    latent_matches = [r["latent_match_top1"] for r in rows if r["latent_match_top1"] is not None]

    rank_corr = sum(r["rank_correct"] for r in rows)
    rank_tot = sum(r["rank_total"] for r in rows)

    all_gt_col = np.array([c for r in rows for c in r["gt_collisions"]], dtype=np.float64)
    all_pr_col = np.array([c for r in rows for c in r["pred_collision_scores"]], dtype=np.float64)

    return {
        "scene_count": len(rows),
        "L1_ego": {
            "ego_ade_m": float(np.mean([r["ego_ade_m"] for r in rows])),
            "ego_fde_m": float(np.mean([r["ego_fde_m"] for r in rows])),
            "ego_speed_mae_m_s": float(np.mean([r["ego_speed_mae_m_s"] for r in rows])),
        },
        "L2_reactive": {
            "reactive_pair_count": len(react_maes),
            "reactive_delta_mae_m": float(np.mean(react_maes)) if react_maes else None,
            "reactive_direction_cos": float(np.mean(react_cos)) if react_cos else None,
            "reactive_agent_ade_m": float(np.mean(react_ades)) if react_ades else None,
            "max_npc_diff_mae_m": float(np.abs(pr_diffs - gt_diffs).mean()),
            "max_npc_diff_pearson_r": _pearson_r(gt_diffs, pr_diffs),
            "effect_strength_acc": float(np.mean([g == p for g, p in zip(gt_b, pr_b)])),
            "effect_strength_macro_f1": _macro_f1(gt_b, pr_b, num_classes=3),
        },
        "L3_invariance": {
            "unrelated_actor_count": len(unrel_max),
            "unrelated_max_drift_m": float(np.mean(unrel_max)) if unrel_max else None,
            "unrelated_mean_drift_m": float(np.mean(unrel_mean)) if unrel_mean else None,
            "unrelated_within_05m_rate": float(np.mean([v <= 0.5 for v in unrel_max])) if unrel_max else None,
            "non_reactive_actor_count": len(nonreact_max),
            "non_reactive_max_drift_m": float(np.mean(nonreact_max)) if nonreact_max else None,
        },
        "L4_decision": {
            "traj_matching_top1_acc": float(np.mean([r["traj_match_top1"] for r in rows])),
            "traj_matching_mrr": float(np.mean([r["traj_match_mrr"] for r in rows])),
            "latent_matching_top1_acc": float(np.mean(latent_matches)) if latent_matches else None,
            "collision_auroc": _binary_auroc(all_gt_col, all_pr_col),
            "safety_pairwise_ranking_acc": float(rank_corr / rank_tot) if rank_tot > 0 else None,
            "safety_top1_regret": float(np.mean([r["safety_regret"] for r in rows])),
        },
    }


class SceneEvalAccumulator:
    """Accumulates per-scene evaluation rows and produces overall + stratified reports."""

    def __init__(self, protocol: str = "protocol_a") -> None:
        self.protocol = protocol
        self.rows: List[Dict[str, Any]] = []

    def update(
        self,
        gt: Dict[str, Any],
        pred: Dict[str, Any],
        eval_branch_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        row = evaluate_scene_prediction(gt, pred, eval_branch_indices=eval_branch_indices)
        self.rows.append(row)
        return row

    def summarize(self) -> Dict[str, Any]:
        by_template: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        by_style: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        by_weather: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        front_rows: List[Dict[str, Any]] = []

        for r in self.rows:
            by_template[r["template"]].append(r)
            by_style[r["npc_style"]].append(r)
            by_weather[r["weather"]].append(r)
            if r["front_primary"]:
                front_rows.append(r)

        return {
            "protocol": self.protocol,
            "overall_360": _aggregate_rows(self.rows),
            "front_visible_subset": _aggregate_rows(front_rows),
            "by_template": {k: _aggregate_rows(v) for k, v in sorted(by_template.items())},
            "by_npc_style": {k: _aggregate_rows(v) for k, v in sorted(by_style.items())},
            "by_weather": {k: _aggregate_rows(v) for k, v in sorted(by_weather.items())},
        }
