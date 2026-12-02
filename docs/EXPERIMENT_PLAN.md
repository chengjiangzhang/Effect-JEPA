# Effect-JEPA Experiment Plan (v1)

> Branch: `exp/effect-jepa-v1`  
> Target: Action-Conditioned Latent World Model for Interactive Counterfactual Driving Consequences (`CARLA-Paired` + Real-World Transfer)

---

## 1. Research Problem & Positioning

### 1.1 Core Problem
Driving world models used for planning and policy evaluation must answer: **"From the exact same history, how does the surrounding world change if ego takes action $a_i$ instead of $a_j$?"**

Existing approaches fail along three axes:
1. **Single-log confounding** (Drive-JEPA, ActWorld-JEPA, Vista): On observational logs, history already strongly predicts ego's factual action; models can achieve low FVD / ADE while ignoring action changes or failing on non-expert interventions.
2. **Ego-parallax dominance & causal leakage in pixel/patch space**: Comparing future RGB frames or raw camera-view patch tokens across ego actions is dominated (>95%) by rigid ego-camera viewpoint motion rather than reactive agent responses. Worse, feeding realized future ego trajectories of closed-loop branches (`yield_wait` release time, post-collision deceleration) leaks future outcomes into the action condition.
3. **Failure of additive counterfactual approximations in multi-agent driving**: Training-free *Residual Reuse* (Nov 2026) assumes actions and unobserved disturbances act additively over smooth dynamics. In driving, ego actions and latent NPC styles (`yielding / normal / assertive`) interact **nonlinearly and discontinuously** (pedestrian stop/retreat vs. dash, merge abort vs. cut-in, collision bifurcation).

### 1.2 Core Thesis of Effect-JEPA
1. **Canonical `ego(t0)` Latent Space**: Project frozen 6-camera visual features (default **V-JEPA 2**, switchable **DINOv2**) into the fixed scene-shared `ego(t0)` BEV grid using exact camera intrinsics and `ego0_to_camera` extrinsics. Static background and unrelated traffic align spatially across all 5 ego action branches, cancelling ego-camera parallax by construction.
2. **Base + Sparse Effect Decomposition**:
   $$\hat{Z}^{\text{ego0}}_t(H, a) = \hat{Z}^{\text{ego0}}_{\text{base}, t}(H) + \hat{\Delta}^{\text{ego0}}_{\text{effect}, t}(H, a)$$
   Separates action-independent scene evolution from sparse action-induced world effects, enforcing causal locality on static scenery and `unrelated_roles`.
3. **Paired Counterfactual Effect Supervision**:
   $$\mathcal{L} = \mathcal{L}_{\text{pred}} + \lambda_{\text{eff}}\mathcal{L}_{\text{effect}} + \lambda_{\text{ctr}}\mathcal{L}_{\text{contrast}} + \lambda_{\text{sp}}\mathcal{L}_{\text{sparsity}}$$
   - $\mathcal{L}_{\text{pred}}$: Standard single-branch latent prediction (directly compatible with single-trajectory real-world logs like NAVSIM/nuScenes for co-training).
   - $\mathcal{L}_{\text{effect}}$: Matches predicted cross-branch deltas $\hat{\Delta}(a_i) - \hat{\Delta}(a_j)$ to target canonical deltas $\operatorname{sg}(Z(a_i) - Z(a_j))$ inside the co-visible region, with a deadzone calibrated by the `maintain` vs. `maintain_repeat` latent noise floor $\epsilon_{\text{repeat}}$.
   - $\mathcal{L}_{\text{contrast}}$: Within-scene 5-way action-effect InfoNCE to prevent action-averaging collapse.
   - $\mathcal{L}_{\text{sparsity}}$: $\ell_1$ sparsity prior on $\hat{\Delta}_{\text{effect}}$ to preserve unrelated regions.
4. **Dual Evaluation Protocols (Protocol A + Protocol B)**:
   - **Protocol A (Interventional / Planning)**: Input = 2 s history $H$ + leakage-free action $a_k$ → predict future $Y_k$.
   - **Protocol B (Counterfactual / Abduction)**: Input = 2 s history $H$ + one observed factual branch $(a_0, Z(a_0))$ + counterfactual action $a_k$ → predict $Y_k$. Resolves hidden NPC-style (`yielding/assertive`) ambiguity and enables direct comparison against *Residual Reuse*.

---

## 2. Data Contract, Splits & Anti-Leakage Rules

### 2.1 Dataset Splits
- **Held-out Test Set (Frozen)**: `CARLA-Paired Test Set v1.0` (200 scenes, `scene_0000`–`scene_0199`, 1,000 model branches + 200 QA `maintain_repeat` replays). Never used for training, threshold fitting, or readout tuning.
- **Training / Validation Set**: Generated via `skills/carla-paired-data` (`--dataset-purpose train_eval`, using the upgraded skill with `five-effective-ego-actions-v1`, `reactive_crossing_v4`, `observed-gap-merge-v1`, `joint-scene-randomization-v1`, and Town07 DFAO fix).
  - **Pilot stage**: 300–500 paired scenes (85/15 train/val split by whole scene).
  - **Scale-up stage**: 1,500–2,000 paired scenes once Pilot ablations confirm clear positive signal.
- **Strict Whole-Scene Anti-Leakage**:
  - Splitting unit is always the **whole paired scene** (`base_scene_id`); all 5 branches and weather variants of a scene stay strictly inside one split.
  - `effect_jepa/data/audit_dataset.py` verifies zero `scene_id` / `base_scene_id` / initial-state fingerprint overlap between train/val and the frozen test set.

### 2.2 Leakage-Free Action Interface (`effect_jepa/data/actions.py`)
**Hard Rule**: Action tensors MUST depend ONLY on `spec.json` and `t <= 0` measured ego speed (`v_ego(t0)`). They must **never** read `states_ego0.npz` for `t > 0` or `meta.json['collisions']`.

Each branch action is represented as a fixed-dimension sequence over the 8 future steps ($t \in \{0.5, 1.0, \dots, 4.0\}\text{ s}$):
1. **Static Policy Vector** (frozen at $t_0$): 7-way `kind` one-hot (`maintain`, `nominal`, `longitudinal`, `lane_change`, `stop_hold`, `yield_wait`, `commit_go`) + normalized continuous spec fields (`onset_s`, `acceleration_m_s2`, `speed_increase_cap_m_s`, `min_target_speed_m_s`, `stop_deadline_s`, `stop_distance_m`, `hold_or_timeout_s`, `release_gap_s`, `lane_change_dir`, `lane_change_duration_s`, `respect_signals`, `has_yield_target`, `v_ego_t0`).
2. **Open-Loop Kinematic Intent Curve** ($8 \times 5$): deterministically integrated from `v_ego(t0)` and `spec.action.profiles[branch]` (matching `ego_decisions.py` longitudinal/deadline-stop/cosine lane-change equations): `[planned_speed, planned_accel, planned_ds, planned_lateral_offset, active_mask]`.

Verified offline by `tests/test_actions_no_leakage.py` (mutating future states and collision records must produce bit-identical action tensors).

---

## 3. Evaluation Protocol & Four-Layer Metrics

All spatial metrics are evaluated in the scene's fixed **`ego(t0)` common coordinate frame** (never raw moving-camera pixel diffs), with `maintain_repeat` strictly excluded from model branch metrics and used only to calibrate the repeat noise floor.

| Layer | Name | Concrete Metrics | What It Catches |
| :--- | :--- | :--- | :--- |
| **L1** | **Ego Execution Fidelity** | `ego_ade_m`, `ego_fde_m`, `ego_speed_mae_m_s` (full & pre-contact) | Action-ignoring models |
| **L2** | **Reactive Actor Fidelity** | Pairwise XY delta MAE & Pearson $r$ on reactive NPCs/pedestrians (`d_j > max(0.5m, 5*repeat_noise)`), delta vector cosine similarity, `effect_strength` (`weak/medium/strong`) accuracy & macro-F1, reactive actor future ADE | Models that move ego correctly but keep NPCs on non-reactive rails |
| **L3** | **Causal Locality & Invariance** | Max & mean cross-branch XY drift on declared `unrelated_roles` (and GT non-reactive actors, reported separately), drift-to-repeat-noise ratio; latent `bg/fg` delta ratio | Models whose unrelated cars/background drift when ego action changes |
| **L4** | **Decision & Policy Ranking** | **5-way Action-Future Matching Top-1 Acc & MRR** (within-scene matching of 5 predictions to 5 GT futures), Collision AUROC & AP, **Pairwise Safety Ranking Acc**, Top-1 Safety Regret | Models with blurry averages that fail safety-critical action selection |

Every evaluation run additionally breaks metrics down by:
- 12 interaction templates
- 3 NPC styles (`yielding / normal / assertive`)
- 7 weather conditions
- **Front-visible subset** vs. **Full 360° set** (for fair future comparison with front-camera video WMs like ReSim/Epona)

---

## 4. Experiment Matrix & Ablation Ladder

### Phase 0 — Dataset Audit & Sanity Baselines (Week 1)
1. **E0.1 Dataset Health Audit**: Run `python -m effect_jepa.data.audit_dataset` on `CARLA-Paired Test Set v1.0` (and pilot train set). Check 10-pair action separation pass rate, `weak/medium/strong` distribution, collision rate, pedestrian/merge active feedback coverage, and zero split overlap.
2. **E0.2 Sanity Baselines** (using `effect_jepa/eval/baselines.py`):
   - `B0-HistoryOnly`: predicts identical future for all 5 branches (verifies L1/L2/L4 collapse while L3 stays 0).
   - `B1-ConstVelNonReactive`: integrates open-loop ego intent + constant-velocity NPCs (establishes the non-interactive ceiling on L1–L4).
   - `B2-OracleGT`: ground truth passed through evaluator (verifies metric ceiling = 1.0 / 0.0 error).

### Phase 1 — Offline Feature Extraction (Week 1)
- Pre-extract frozen **V-JEPA 2** (`facebook/vjepa2-vitl-fpc64-256`, default) and **DINOv2** (`facebook/dinov2-large`, ablation) patch grids for all 6 cameras × 13 timestamps (`-2..+4 s` @ 2 Hz) via `effect_jepa/backbones/preextract.py`.
- Cache format: float16 `.pt` per `(scene_id, branch)` with exact `intrinsics`, `ego0_to_camera`, and backbone SHA metadata. Reduces training I/O by >10× and fits comfortably on 1–4× 24–80 GB GPUs.

### Phase 2 — Core Effect-JEPA & Controlled Ablations (Weeks 2–4)

| Exp ID | Config | Backbone | Space | Predictor | Loss | Protocol | Hypothesis Tested |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **M0** | `configs/ablations/single_branch_jepa.yaml` | V-JEPA 2 | `ego(t0)` BEV | Base+Effect | $\mathcal{L}_{\text{pred}}$ only | A | Single-trajectory baseline (no paired counterfactual supervision) |
| **M1** | `configs/effect_jepa_vjepa2.yaml` | V-JEPA 2 | `ego(t0)` BEV | Base+Effect | $\mathcal{L}_{\text{pred}} + \mathcal{L}_{\text{effect}} + \mathcal{L}_{\text{contrast}} + \mathcal{L}_{\text{sp}}$ | A | **Main Effect-JEPA**: isolates gain of paired counterfactual effect supervision (`M1` vs `M0`) |
| **A1** | `configs/ablations/camera_frame_jepa.yaml` | V-JEPA 2 | Camera-view tokens | Base+Effect | Full paired loss | A | Isolates gain of `ego(t0)` canonical lifting vs. camera-space parallax (`M1` vs `A1`) |
| **A2** | `configs/ablations/monolithic_predictor.yaml` | V-JEPA 2 | `ego(t0)` BEV | Monolithic | Full paired loss | A | Isolates gain of Base+Effect residual decomposition on L3 invariance (`M1` vs `A2`) |
| **A3** | `configs/effect_jepa_dinov2.yaml` | DINOv2 | `ego(t0)` BEV | Base+Effect | Full paired loss | A | Backbone sensitivity: spatiotemporal V-JEPA 2 vs. spatial DINOv2 |
| **P1** | `M0` + `ResidualReuse` wrapper | V-JEPA 2 | `ego(t0)` BEV | Base+Effect | Training-free RR | B | Tests Nov 2026 *Residual Reuse* on non-additive multi-agent driving interactions |
| **P2** | `configs/ablations/protocol_b_abduction.yaml` | V-JEPA 2 | `ego(t0)` BEV | Abduction Base+Effect | Full paired loss | B | **Protocol B Effect-JEPA**: learned abduction of hidden NPC style vs. additive Residual Reuse (`P2` vs `P1`) |

**Stage 2 Frozen-Latent Readout (`train_readout.py`)**:
For every JEPA model (`M0`, `M1`, `A1`–`A3`, `P1`, `P2`), freeze the JEPA weights completely and train an identical lightweight readout head on the training split to decode:
1. Ego 8-step trajectory in `ego(t0)`,
2. Up to $K$ tracked agent (NPC + pedestrian) 8-step trajectories in `ego(t0)` anchored at their $t_0$ positions,
3. Branch collision probability & scalar safety score for 5-way ranking.

This ensures apples-to-apples L1–L4 evaluation across all latent models.

### Phase 3 — Scale-Up, Real-World Transfer & External Baselines (Weeks 5–8, Post-MVP)
Triggered **only after** Phase 2 shows clear gains of `M1 > M0`, `M1 > A1`, and `P2 > P1`:
1. Scale CARLA-Paired training data to 1,500–2,000 scenes.
2. Add **NAVSIM** real-world co-training ($\mathcal{L}_{\text{pred}}$ on real logs + full paired loss on CARLA-Paired) and evaluate Effect-JEPA as a candidate trajectory reranker on NAVSIM EPDMS/PDMS.
3. Add external model comparison table on CARLA-Paired Test Set (ReSim w/ and w/o CARLA weights, Epona, Drive-OccWorld, ActWorld-JEPA).

---

## 5. Go / No-Go Decision Gates

- **Gate 1 (End of Phase 0)**: Verify `B0-HistoryOnly` scores ~20% (random) on 5-way matching and low L2/L4, while `B2-OracleGT` scores 100% / 0.0 error. Confirm zero leakage across train/val/test splits.
- **Gate 2 (End of Pilot Phase 2, 300–500 train scenes)**:
  - `M1` (Paired Effect-JEPA) must beat `M0` (Single-Branch JEPA) on **L2 Reactive Fidelity** and **L4 Safety Ranking / 5-way Matching**, without degrading L1.
  - `M1` must beat `A1` (Camera-Frame) on **L2** and **L3 Unrelated Invariance**.
  - `P2` (Abduction Effect-JEPA) must beat `P1` (Residual Reuse) on strong-interaction templates (`pedestrian_*`, `merge_*`, `left_*`, `narrow_meeting`).
- Only after Gate 2 passes do we spend GPU hours scaling to 1,500+ CARLA scenes and NAVSIM co-training.

---

## 6. Reproducibility & Execution Commands (GPU Server)

```bash
# 0. Install dependencies on GPU machine
pip install -r requirements-exp.txt
pip install -e .

# 1. Run offline unit tests (synthetic CARLA-Paired fixtures, works on CPU/GPU)
pytest -q tests/

# 2. Phase 0: Audit dataset splits & stats
bash scripts/run_phase0_audit.sh /path/to/carla-paired-test /path/to/carla-paired-train

# 3. Phase 1: Pre-extract frozen V-JEPA 2 features
bash scripts/run_phase1_extract.sh /path/to/carla-paired-train /path/to/feat_cache/train vjepa2
bash scripts/run_phase1_extract.sh /path/to/carla-paired-test  /path/to/feat_cache/test  vjepa2

# 4. Phase 2: Train Effect-JEPA + core ablations + frozen readouts
bash scripts/run_phase2_ablations.sh /path/to/carla-paired-train /path/to/feat_cache/train runs/pilot_v1

# 5. Evaluate all checkpoints & sanity baselines on held-out Test Set (Protocol A & B)
bash scripts/run_eval.sh /path/to/carla-paired-test /path/to/feat_cache/test runs/pilot_v1
```
