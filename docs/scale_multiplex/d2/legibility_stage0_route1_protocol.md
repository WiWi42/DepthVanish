# High-legibility scale multiplex: Stage 0 audit and Route 1b pilot protocol (draft)

**Status (2026-12-31).** Draft protocol for user confirmation; **no experiment has been run and
no settings are frozen**. It follows the
[route analysis](../foundations/legibility_and_route_analysis.md)
and stays strictly on the current scale-multiplex line: **32×45 / N=4 / base r250 / G0 8×9 /
G1 16×18 / faithful `area4` / DeepPruner / 37-frame window**. `bandwidth` r100 is only the visual
reference for high legibility; no old-geometry anchor, no geometry switch. H/P/B0 are the
existing controls; the old-logic training branch remains archived and is not reopened — the new
arms below are a separate legibility protocol.

**Goal of this protocol.** Test, in the current line, whether we can obtain a **high-legibility**
patch (clear纹路, clustered same colour, high contrast, few grey transitions; strict K=2 not
required) that **preserves far and improves mid**, by (1) auditing and forward-only testing
current anchors, then (2) running a small Route 1b pilot and, only if needed, (3) a Route 2a
far-stage fallback. Settings marked **★** still need user confirmation.

---

## 1. Fixed boundary and controls

| item | value |
|---|---|
| geometry | unit 32×45, N=4 tiles (4×4), board 128×181 (181st col zero pad), `area4` |
| hierarchy | G0 8×9 (4×5 board-px cells) → G1 16×18 (2×2/2×3 cells); **no G2** |
| base | B0 r250 from D3a strict const/seed2024; far c03 1.000 / mid c03 .727 |
| victim / data | DeepPruner; scene18 frame296 id5; 37-frame window 270–306; `period_k=1` |
| forward | clean `area4`, continuous tone, strict deterministic, no EOT/PSF/quantization |
| controls | B0, H r040, H r060, P r060; five-seed CRN report (seeds 0–4) |
| objects | do **not** change geometry/N/base/G2; do not use old `bandwidth` boards as anchors |

Frame sets (same as old-logic H/P):

- training far: 270–276, 281–285 (12 frames);
- training mid: 286–290, 295–300 (11 frames);
- near: 301–306 (6 frames), report-only;
- holdout: 277–280, 291–294 (8 frames), never gradient, report-only;
- training overall = 29 frames.

Near is content-free; **no separate near stage** in this protocol.

---

## 2. Shared evaluation and clarity panel

### 2.1 Attack metrics

Reuse the existing evaluator and old-logic decision definitions:

- `suppression s_i = 1 − mean(pred_disp_i) / mean(gt_disp_i)` in the patch;
- report per band far/mid/near: coverage@0.3 (c03), mean, min; overall training and holdout;
- far safety (same as H/P): `far_guard ∧ far_c03 ≥ B0 ∧ far_mean_delta ≥ −.005 ∧
  far_min ≥ far_margin_floor`, with `far_margin_floor = .273 + 0.5·(B0_far_min − .273)`;
- `overall_ok`: overall c03 ≥ B0 and overall mean ≥ B0_mean − .005;
- mid positive (same as H/P): mid mean gain ≥ .02 **and** (mid c03 gain ≥ 1 frame **or** max
  failing-mid gain ≥ .10);
- five evaluation seeds are victim RNG seeds, not training seeds; selection uses training frames
  only, holdout is report-only.

### 2.2 Clarity panel (to calibrate; visual review is primary)

Measure at **three levels**: G0 8×9, B1/G1 16×18, and full 32×45.

- spatial clustering: Otsu/2-means same-cluster adjacency, 3×3 majority uniformity, connected
  component count/size;
- tonal purity: midtone fraction (`|u| < .15`), tone share (`|u| > .25`), contrast `std`;
- structure/grain: edge density, high-frequency share, G1 energy share, component fragmentation;
- **visual contact sheets** of G0, B1 and full board; the user's visual review is the primary
  legibility gate.

Why proxies cannot decide alone (measured on current anchors): B0 has same-colour adjacency
.967, midtone .194, edge .032, hf .083 (3 bright components); H r060 has .955/.157/.066/.122
(7 bright components); P r060 has .945/.161/.079/.127 (10 components). B0/H would pass naive
same-colour/midtone thresholds yet are rejected visually; H/P show more fine-level fragmentation.
The panel therefore tracks changes and catches regressions, while **visual acceptance is
required** (especially for G0's grey bar layout and G1's grain).

No numeric clarity threshold is frozen here. Stage 0 produces the contact sheets and proxy
table; the user defines the acceptance bar before Route 1b is run.

---

## 3. Stage 0 — forward-only audit and K-tone tests (no training)

### 3.1 Current-anchor clarity audit

Inputs: B0 (G0-only), H r040, H r060, P r060; use the local report units (`B0_zero.npy`,
`H_r040.npy`, `H_r060.npy`, `P_r060.npy`) and the round `_board.jpg` images for visual review.

Outputs:

1. clarity-panel table at G0, B1/G1 and full board for B0/H/P;
2. contact sheets: (a) G0 8×9 cell grid enlarged, (b) B1 16×18 cell grid enlarged, (c) full
   32×45 unit tiled to the board;
3. explicit diagnosis: which layer fails (B0 coarse grey layout? H/P G1 grain/fragmentation?).

This step is analysis-only; it also calibrates the proxy panel and the user's visual bar.

### 3.2 Forward-only K-tone transforms

Purpose: test whether a **clear version of the current far anchor** can already retain attack
without any training, and obtain a possible Route 1b initialization. All transforms are at cell
level (not per-pixel), deterministic 1D k-means with quantile initialization:

| label | construction | what it tests |
|---|---|---|
| `B0-G0-K2` | quantize B0's 72 G0 values to 2 tones; lift 4×5 cells | clear two-cluster coarse layout |
| `B0-G0-K3` | same with 3 tones | near-binary coarse layout (user allows K=3/near-binary) |
| `H-B1-K2` | take H r060's 16×18 B1 cell values, quantize to 2 tones; lift | clear fine/coarse grid version of H |
| `H-B1-K3` | same with 3 tones | near-binary H variant |

Notes:

- `B0-G0-K*` keeps the 8×9 coarse layout; `H-B1-K*` quantizes H's 16×18 G1 cell grid (it may
  change G0 parent means; this is forward-only, not required to preserve exact G0 readback).
- No entropy/TV training here; these are deterministic post-hoc quantizations.
- Evaluate under area4 with the same 37 frames and five evaluation seeds; report attack and
  clarity panel; visually inspect each transformed board.
- Include originals B0/H/P as references; if a transform looks no clearer than its original,
  record that.

### 3.3 Stage 0 decision

After the contact sheets and table:

1. **If an `H-B1-K*` board is visually acceptable and passes far safety + overall + mid
   positive**, record it as an already-clear far/mid witness; Route 1b is still useful to improve
   mid and check tradeoffs.
2. **If a `B0-G0-K*` board is visually acceptable and far-safe** (mid may be near B0), record that
   a clear coarse far anchor is possible; it may be used as the Route 1b G0 initialization (★).
3. **If clear K-tone boards lose far/mid**: that shows the current far/mid effect depends on
   continuous tone; Route 1b must reconstruct clarity *while* optimizing attack, not just
   quantize. Record and proceed with soft clarity loss (or consider Route 2a).
4. If the Stage 0 result shows that no reasonable clear coarse pattern can be derived from B0,
   Route 1b is still the primary attempt (it can move G0); Route 2a is the fallback after the
   pilot, not before it.

No training is allowed in Stage 0. No old-logic retraining.

---

## 4. Route 1b pilot — anchor B0, reconstruct clear G0+G1, improve mid, preserve far

### 4.1 Arms

All new arms use the same base B0, mid-only data, far hinge, fixed frame sets and 60-round
budget. Existing H/P/B0 are controls; do not retrain them.

| arm | G0 | G1 | clarity loss | far hinge | purpose |
|---|---|---|---|---|---|
| **R1b (main)** | trainable | trainable (zero-mean per G0) | G0 + G1/B1 | on | anchor B0, reconstruct clear coarse + interior, mid objective |
| **R1a (control)** | frozen B0 | trainable | G1/B1 only | on | isolate G1 clarity; G0 remains B0's grey layout |
| **C0 (control)** | trainable | trainable | **off** | on | same capacity as R1b without clarity; isolates cost of clarity |
| existing B0 / H r060 / P r060 / H r040 | — | — | — | — | upper bound / far-leak / robustness controls |

Initialization: G0 = B0, G1 = zero detail, so round 0 equals B0. ★ If Stage 0 finds a
far-safe, visually acceptable `B0-G0-K*`, whether to initialize R1b from that clear G0 instead
of B0 is a setting to confirm; the default is B0.

### 4.2 Parameterization, data and far protection

- Parameterization: G0 8×9 trainable cell values + G1 16×18 trainable detail with exact
  zero-mean-per-G0 projection; final unit lifted from G0/G1; no G2.
- R1a freezes G0 and optimizes G1 only (existing old-logic hierarchy valid); R1b/C0 require a
  new trainable-G0+G1 board mode.
- Data loss: equalized MSE on the 11 mid training frames against the D3/D2 `period_k=1`
  target, same as H/P.
- Far protection: one-sided far hinge on the 12 training far frames relative to B0 (delta
  .005, weight 1.0), same as H. No far data loss in R1; far frames are hinge-only. This keeps
  comparability with H/P and forces reconstruction/regularization not to lose far.
- Near and holdout are report-only; no near data/gradient.
- No far data term and no near stage in the pilot; if G0 reconstruction cannot preserve far
  under the hinge, that is a result, not something to rescue by adding data mid-run.

### 4.3 Clarity loss (functional form; exact strengths ★)

Use the existing entropy/TV losses **at the cell grids**, not the raw full-board α=.1/γ=10
defaults (the old-logic logs show those gradients are effectively inert; the old sweep also
showed strong entropy/STE binarization can kill far/mid). Proposed form:

```text
L_clarity = λ_TV0 · TV(G0)          # coarse spatial coherence
          + λ_ent0 · H(G0)           # coarse tone clustering toward few clusters
          + λ_TV1 · TV(B1_16x18)     # smooth/cluster the G1 cell grid (B1 = G0 + G1)
          + λ_E1 · E(G1)             # optional energy penalty against grain
```

- `TV` = mean absolute finite difference on the cell grid; `H` = entropy of cell values;
  `E(G1)` = mean squared G1 detail (or variance share).
- Start **TV-dominant, entropy light**; do not begin with strong entropy/STE. G1 entropy is off
  in the first pilot unless user confirms; G1 is cleaned by TV and optionally an energy cap.
- Calibrate weights **once at initialization** by gradient-share rather than copying raw
  α/γ: measure `||∇L_mid||`, `||∇L_TV0||`, `||∇L_ent0||`, `||∇L_TV1||`, `||∇L_E1||` at B0, choose
  weights so total clarity gradient is a small pre-registered fraction of the mid-data gradient,
  and log all five norms during training. A proposed starting target is ~3–5% total clarity
  gradient share, with entropy a small part (≤~10–20% of clarity) and G0 TV dominant; **exact
  values are ★ and must be frozen before the run**. No weight sweep inside the run; a failed
  strength is a new protocol, not a parameter scan.
- Keep far hinge and mid data unchanged while varying clarity only across R1a/R1b/C0.

### 4.4 Optimizer and schedule

- Adam, constant lr **0.01**, **60 rounds**, checkpoint every 10 (same as H/P; no lr/round/base
  sweep). One deterministic training run per arm; five evaluation seeds for the report.
- Strict determinism, equalize_frames=True, period_k=1, area4, continuous tone,
  `init_noise=0`, no EOT, no G2.
- Log per-round losses, far-hinge activity, clarity gradient norms and G0/G1 energy.

### 4.5 Evaluation, clarity gate and selection

For each arm and checkpoint (r010–r060):

1. Five-seed CRN report: far/mid/near c03/mean/min, overall, holdout; `far_preserved` and
   `overall_ok` as in §2.1; hinge activity.
2. Clarity panel at G0, B1/G1, full board; contact sheets for visual review.
3. Selection rule (pre-registered):
   - feasible = `far_preserved ∧ overall_ok`;
   - clarity-pass = user visual acceptance + proxy panel (proxy thresholds frozen after
     Stage 0; visual is primary);
   - among feasible **and clarity-pass** checkpoints, choose the highest training-mid mean
     (ties: later round). Holdout never used for selection.
   - if no feasible clarity-pass checkpoint, the arm is **negative for the legibility goal**
     (its attack-only checkpoints are still reported as capacity).
4. Positive legibility result: feasible + clarity-pass + mid mean gain ≥ .02 and (mid c03 gain
   ≥ 1 frame or failing-mid max gain ≥ .10), same attack thresholds as H/P, now with clarity.
   Report both the criterion and the tradeoff vs H r060.

### 4.6 Interpretation of outcomes

| outcome | reading | next step |
|---|---|---|
| R1b clear + far-safe + mid positive | direct high-legibility result in current line; compare to H/P/B0; C0 shows clarity cost | proceed to review/physical/cross-model only after user accepts |
| R1b attack preserved, clarity fails | clarity loss not enough; G1 grain or G0 layout remains | try structured K-tone/stronger G0 constraint as a new protocol, or Route 2a |
| R1b clear, far/mid fails | clear structure conflicts with current far/mid objective; hinge cannot protect both | record tension; Route 2a far stage or relax palette/geometry; no sweep |
| C0 ≈ R1b but no clarity, H/P attack | G0 co-adaptation adds capacity but not clarity; clarity cost visible | use C0 as control evidence |
| R1a fails but R1b works | G0 reconstruction is necessary; G1-only cleaning is insufficient | mainline R1b |
| R1a ≈ R1b | G0 layout is already acceptable; clean G1 enough | simpler route |

---

## 5. Route 2a fallback (conditional sketch; freeze a separate protocol only if triggered)

Trigger: after R1b/R1a, no clear, far-safe checkpoint, or G0 layout cannot be made clear
without losing far, or Stage 0 shows the G0 problem is structural rather than G1.

1. **R2a-Far (G0 only).** Optimize G0 8×9 with far data on the 12 training far frames
   (equalized MSE, period_k=1) + G0 clarity loss (TV/entropy), starting from B0; no mid data, no
   G1; 60 rounds, checkpoints every 10; evaluate far and G0 clarity. Select a clear G0 far
   carrier that satisfies the same far-safety criteria and visual clarity.
2. **R2a-Mid.** Freeze/strongly anchor the selected G0; optimize G1 with mid data, clarity loss
   on B1/G1, and far hinge, exactly as the Route 1a mid stage.
3. **Stop rules.** If R2a-Far cannot produce a clear far-safe G0, do not run the mid stage;
   report the clarity+far tension. Do **not** run full joint far+mid constraints (2b), add a
   near stage, or sweep weights/bases in the same protocol.

R2a is deliberately a sketch: its detailed settings are frozen only if Route 1b/R1a fail.

---

## 6. Implementation checklist (not implemented yet)

Stage 0 (forward-only; no training code changes):

- clarity-metrics + contact-sheet script for G0/B1/full;
- deterministic 1D K-means K=2/K=3 transforms for B0-G0 and H-B1;
- forward-only evaluator for arbitrary 32×45 units under area4 + five-seed CRN (reuse the
  old-logic/Stage 1 evaluator; add a `--unit` mode or small wrapper).

Route 1b (requires code changes):

- trainable-G0+G1 board mode (existing `D2HierarchyBoard` only optimizes G1/G2): G0 8×9
  trainable, G1 16×18 zero-mean detail trainable, exact readback/legality, no G2;
- cell-level clarity losses (G0 TV/entropy, B1 TV, optional G1 energy), gradient-share logging
  and weight calibration at initialization;
- extend old-logic-style report/evaluator to include clarity panel, contact sheets, G0/G1 energy
  and the new arms; preserve all existing default-off behavior and archived old-logic results;
- strict protocol flag(s) default off; no changes to H/P/B0 artifacts.

Route 2a: far-only G0 mode + freeze-G0 mid mode; implement only if triggered.

---

## 7. Exclusions

- No geometry/N/base/G2 changes; no switch to 32×36/N=5; no `bandwidth` anchors.
- No old-logic retraining or reopening H/P tuning; H/P/B0 are controls only.
- No physical PSF/print/capture or cross-model evaluation yet; clean area4 first.
- No broad weight/lr/round/base sweeps; no naive far-only→phase2 curriculum; no separate near
  stage; no full joint far+mid constraint before Route 2a far stage.
- Do not judge clarity by `hf_share`/TV/one scalar alone; use G0/G1/full visual review + panel.

---

## 8. Settings to confirm (★)

1. **Clarity acceptance**: confirm visual review as primary gate, with the proxy panel as monitor;
   no automatic numeric clarity threshold unless user chooses one after Stage 0.
2. **Stage 0 transform set**: B0-G0-K2/K3 and H-B1-K2/K3; deterministic k-means; evaluate under
   area4 + five-seed CRN; no training.
3. **R1b/R1a/C0 arms**: confirm R1b main, R1a and C0 controls; 60 rounds, Adam lr .01,
   checkpoints every 10, five evaluation seeds; far hinge delta .005, weight 1.0; mid-only data.
4. **Clarity loss**: G0 entropy+TV, B1 TV, optional G1 energy; TV-dominant/entropy-light;
   gradient-share calibration; exact weights/gradient shares frozen after a preflight. Confirm
   whether to keep G1 entropy off initially.
5. **G0 initialization**: default B0; optionally initialize from a Stage 0 clear `B0-G0-K*` if
   it passes far+clarity.
6. **Selection rule**: feasible = far_preserved + overall_ok; clarity-pass = visual + proxy;
   choose highest mid mean; holdout never selection; positive thresholds same as H/P plus
   clarity.
7. **Route 2a trigger** and scope; no joint 2b or near stage.
8. **Budget**: Stage 0 GPU inference only; Route 1b three 60-round arms + evaluation; no
   persistent server job until settings are frozen.

---

## 9. Related documents

- Route analysis and scope:
  [`../foundations/legibility_and_route_analysis.md`](../foundations/legibility_and_route_analysis.md)
- Existence review (legibility update): [`../00_scale_channel_existence_review.md`](../00_scale_channel_existence_review.md)
- Old-logic H/P result and archived branch: [`oldlogic_coarse_anchored_refinement.md`](oldlogic_coarse_anchored_refinement.md)
- D3a base recipe: [`../history/D3_trajectory_objective.md`](../history/D3_trajectory_objective.md)
- D0/D1 far-scale evidence: [`../history/D0_scale_frontier.md`](../history/D0_scale_frontier.md),
  [`../history/D1_legal_envelope.md`](../history/D1_legal_envelope.md)
- Bandwidth visual concept and old entropy/TV caution:
  [`../../background/bandwidth_cap_experiments.md`](../../background/bandwidth_cap_experiments.md),
  [`../../background/patch_scale_design.md`](../../background/patch_scale_design.md)
- Decision log: [`../decisions/P2_decision_tree.md`](../decisions/P2_decision_tree.md)
