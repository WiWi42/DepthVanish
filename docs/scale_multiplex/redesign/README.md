# Observation-consistency scale multiplex — active route and stage archive

**Status (2026-12-31).** Active scale-multiplex experimental route. The user confirmed the
mechanism and the design choices listed below. Three-stage protocols are archived under
[`stage_a/`](stage_a/protocol.md), [`stage_b/`](stage_b/protocol.md) and
[`stage_c/`](stage_c/protocol.md). **Stage A is implemented (CPU core, self-tests and server
runner); the local anchor audit is complete, while the full server operator/victim run is still
pending. No training may start until Stage A passes.** The user-requested **r140 onset anchor**
is added to the anchor set (see §4). The previous Route 1b line (algebraic G0/G1
block-mean readback + far hinge) remains closed and archived
([postmortem](../d2/legibility_route1b_result.md)).

The route-level rationale and confirmed definitions are in
[`observation_consistency_design.md`](observation_consistency_design.md). This README is the
index of decisions, derived numbers and stage status.

---

## 1. Confirmed decisions (user, 2026-12-31)

| # | topic | confirmed decision | consequence |
|---|---|---|---|
| 1 | what is constrained | **camera-sampled far image** (`A_far` on the 12 training far frames, both views). The downstream victim model is unknown, so no victim-response operator is used as the training constraint. | image-space far observation residual is the mechanism constraint; far victim response (suppression/coverage) is an independent validation/guard |
| 2 | coarse-unit resolution | **derived from the far reference distance** using the prior camera/texture-granularity analysis, not chosen manually (no arbitrary far-pixel block `b`). | at the far reference (15 m; 14.5 m gives the same grid), the derived coarse grid is **8×9 per unit**, each coarse cell 4×5 design px; full 32×45 design px remain free fine values |
| 3 | anchor | primary anchor **B0 = D3a strict const/seed2024 r250**; also test the patch at the **earliest checkpoint that meets the far requirement**, and (user request, 2026-12-31) the **r140 onset patch** where the far effect visibly starts to rise. | B0 r250; rule-based early anchor candidate **r210** (five-seed confirmed in Stage A); **r140** as a separate user-requested onset/trade-off anchor |
| 4 | fine parameterization | **full 32×45 design unit**; no forced 8×9/16×18 parent-mean relation. 8×9/16×18 are audit/visualization grids only. | 1440 free variables before the far-consistency and box constraints |
| 5 | exact vs tolerance | Stage A measures rank/nullspace first; if the exact nullspace is zero or trivial, a **single tolerance is audited and frozen before Stage B** and not tuned afterwards. | exact `A(u−u0)=0` if non-trivial; otherwise pre-registered relative-RMS tolerance ladder and freeze rule |
| 6 | clarity | visual clarity is the primary gate; TV/entropy, soft 2/3-tone palette and structured clear-pattern candidates are all admissible; **no strict K=2 requirement**. | Stage A tests structured clear targets projected into the far-consistent set; Stage B uses a light calibrated prior and/or structured initialization |
| 7 | geometry and attack target | keep current **32×45 unit, N=4, 128×181 board, area4, B0, same 11 mid training frames and one-unit-width period target** for Stage A and the minimal Stage B proof. | mechanism is isolated from geometry changes; near report-only, holdout never selects |

---

## 2. Derived coarse resolution

The derivation uses the prior analysis in
[`resolution_edge_and_fragility.md`](../foundations/resolution_edge_and_fragility.md) and
[`D0_scale_frontier.md`](../history/D0_scale_frontier.md), and the legal-grid table in
[`D1_legal_envelope.md`](../history/D1_legal_envelope.md).

Fixed geometry: unit 32×45 design px, board 128×181 (usable 128×180; the 181st column is
zero-pad), N=4 tiling, design pixel ≈7.71 mm, `z_ref = 5.5932 m`, `N=4` unit width
`w = 45` design px. The far reference distance is **`Z_far = 15.0 m`** (the far design
requirement; the farthest training far frame is 14.48 m and gives the same grid).

1. **Camera footprint on the board:** `p(Z) = Z / z_ref` design px per camera px.
   At 15 m, `p = 2.68` design px per camera px; the board projects to about 48×68 camera px.
2. **Camera resolution floor:** prior D0/D1 analysis finds that a texture cell needs about
   **1.5 image px** to be resolved; 4 design px is the last usable legal far frontier point
   (`r15 = 4 × z_ref / 15 = 1.49` image px; at 14.5 m it is 1.54 image px). Hence the base
   perceptible cell is **c ≥ 4 design px**; for N=4 the usable far cell band is 4–7.5 design px.
3. **Integer tiling:** coarse cell sizes must divide the unit `(32, 45)` and be at least
   4 design px. The smallest such cells are 4 rows × 5 columns, which gives the coarse grid
   **`8 × 9`** per unit (each cell 4×5 = 20 design px). This reproduces the D1 legal leaf
   (8×9, 4×5 cells) and B0's native piecewise-constant grid; it is a derived result, not a
   manually chosen pooling block.
   A square 4×4 cell would give `45/4 = 11.25` cells across the unit and break the
   tile-aligned grid; the 4×5 anisotropic cell is the smallest tile-aligned legal cell.
4. **Projected size:** at 15 m a 4×5 coarse cell projects to **1.49×1.86 image px**; at
   14.5 m to 1.54×1.93 image px. The board has **32×36** coarse cells; the unit has 8×9.
5. **Fine resolution:** the 20 design pixels inside each coarse cell are free fine values
   (full 32×45 unit). The 16×18 grid (2×2/2×3 cells) and 1-px full resolution are candidate
   construction/audit grids, not hard constraints.

**Important distinction.** The 8×9 grid is the base *perceptible cell* of the far camera and
its coarse anchor layout. It is **not** an instruction to average design pixels into coarse
cells. The observation operator is built at the native far camera pixel grid; see §3 and the
Stage A protocol. Averaging far observations over coarse-cell footprints would degenerate
toward the rejected design-grid block-mean constraint.

---

## 3. Far observation operator (native camera sampling)

`A_far` maps the full 32×45 unit to the far camera image:

- 12 training far frames `270–276, 281–285`, both left and right views (holdout far frames
  `277–280` excluded);
- actual per-frame board-to-frame homography from the deployment geometry;
- `area_samples=4` midpoint quadrature, matching the faithful renderer;
- **one row per covered far camera pixel at native sensor sampling** (i.e. `block=1`); only
  pixels whose 16 sub-samples all lie inside the usable board interior (`0..179` × `0..127`);
- fold the 4×4 tiling back to the 32×45 unit; each row sums to one.

There is **no arbitrary `b×b` pooling** in the constraint. The derived 8×9 coarse grid is used
for anchor interpretation and for per-coarse-unit diagnostics: each far pixel row is assigned
to a coarse cell (via its footprint centre after folding), and per-cell residual maps are
reported. The constraint itself is checked on the full far observation vector.

For an anchor `u0` (B0 or the early anchor), `g0 = A_far u0` is the target far observation.
For a candidate `u`:

- exact consistency: `A_far (u − u0) = 0` (optimize `u = u0 + Z z` if the nullspace basis `Z`
  is non-trivial);
- tolerance: `RMS_far(u) = ||A_far (u − u0)||_2 / sqrt(M) ≤ ε`, or relatively
  `ρ(u) = RMS_far(u) / RMS(A_far u0) ≤ ρ*`, with `ρ*` frozen after Stage A.

Stage 1 Probe C found the 2×2-pixel operator full rank (rank 1152) on the 1152-dimensional
zero-G1-mean subspace; exact nullspace can be trivial. Stage A measures the full 1440-column
operator before choosing exact or tolerance.

---

## 4. Anchors

**Primary anchor — B0 r250.** D3a strict `const/seed2024` round 250; raw unit SHA-256
`47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2`. B0 is already piecewise
constant on the 8×9 grid. The archived `B0_zero.npy` readback used in all prior reports is the
same anchor unit for this purpose. Five-seed CRN far metrics: c03 1.000, mean .4359, min .3121;
mid c03 .7273, mean .3405; overall c03 .8966, mean .4377.

**User-requested onset anchor — R140.** Following the user's visual inspection of the D3a
strict `effect.csv` curve, **round 140** is added as a separate onset/trade-off anchor. On the
single-seed curve its far suppression clearly begins to rise at r140 (far c03 .667, mean .355,
min .207; mid c03 .545, mean .277; overall c03 .690, mean .380). It does **not** satisfy the
current full far-preserved rule (absolute guard and B0-relative thresholds fail), so it is not
the rule-selected early anchor and a candidate anchored at R140 is not eligible for final
adoption unless it also meets the full B0-reference far-preserved rule. Its role is the
**far-overfitting versus legibility trade-off branch**: Stage A evaluates R140 candidates at the
same frozen tolerance as B0, reports anchor-relative no-degradation separately from B0-relative
adoption, and measures clarity against B0 and R210. Local clarity metrics (no victim eval):
G0 same-adjacency .669, G0 midtone fraction .319, full edge density .056, full HF share .093;
for comparison B0 is .828/.194/.032/.083 and R210 is .867/.042/.032/.082. Contact sheets are in
`results/temporal/scale_multiplex/oc_route/stage_a/anchor_audit/`.

**Early anchor — rule and provisional r210.** The early anchor is the **earliest checkpoint on
the same D3a strict const/seed2024 trajectory that satisfies the current full far-preserved
rule** under the five-seed CRN evaluator. The current rule (same as Route 1b / H/P) is:

- far guard: c03 ≥ .90, mean ≥ .410, min ≥ .273;
- relative to the anchor: far c03 ≥ anchor c03, far mean ≥ anchor mean − .005,
  far min ≥ `.273 + 0.5·(anchor_far_min − .273)`.

From the available single-seed D3a `effect.csv` trajectory:

- **r200** is the first checkpoint meeting the absolute far guard (c03 .917, mean .432,
  min .290), but its far c03 .917 is below B0's 1.000 and its min .290 is below the B0 margin
  floor .2926, so it is **not** far-preserved under the current rule;
- **r210** is the first checkpoint meeting all far-preserved clauses on that curve
  (c03 1.000, mean .435, min .315).
- r250 is the already-selected B0 (far c03 1.000, mean .432, min .303 single-seed curve).

**Provisional early anchor = r210**, pending five-seed CRN confirmation in Stage A. The full
D3a strict `d3as_const_s2024` checkpoint set (including r140/r200/r210) is now available
locally. Stage A evaluates r200 and r210 baselines, applies the same rule and freezes the
earliest passing checkpoint; if no earlier checkpoint passes, the early-anchor branch is
dropped and B0 remains the sole far-preserving anchor. R140 remains a separate user-requested
onset/trade-off anchor regardless of this rule.

Reference controls: **H r060** (old-logic far-safe/mid-effective) and **P r060** (far-leaking)
from the archived old-logic report.

---

## 5. Three-stage archive

| stage | status | document | entry / exit |
|---|---|---|---|
| **Stage A** — forward-only observation audit | **implemented (CPU core + server runner + self-tests); local anchor audit done; server operator/victim run pending** | [`stage_a/protocol.md`](stage_a/protocol.md), [`stage_a/implementation.md`](stage_a/implementation.md) | no training; build operator, audit rank/nullspace and tolerance, project structured/random clear targets, forward-evaluate; go/no-go and freeze operator/anchor/tolerance |
| **Stage B** — minimal training proof | **gated plan archived; not started** | [`stage_b/protocol.md`](stage_b/protocol.md) | only after Stage A go; full 32×45 unit inside the frozen far-consistent set; small pre-registered arm set, no large scan |
| **Stage C** — extension | **outline archived; not started** | [`stage_c/protocol.md`](stage_c/protocol.md) | only after Stage B positive; anchor/legibility trade-off, clarity styles, multi-distance/robustness, later physical/cross-model tests |

**Stage A entry condition:** user has confirmed the choices above; the protocol and runner are
implemented. The full server operator/victim run is pending.
**Stage B entry condition:** Stage A technical pass and user visual review; operator, anchors,
exact/tolerance setting and tolerance value frozen. **Stage C entry condition:** at least one
Stage B arm passes far observation consistency, far victim safety, mid-positive, overall and
user visual clarity, with holdout report-only.

---

## 6. Fixed evaluation and attack context

- Geometry: unit 32×45 design px, N=4 tiling, board 128×181 (181st column pad), `area4`,
  continuous tone, DeepPruner.
- Frames: evaluation window 270–306 (37); training far 270–276, 281–285 (12); training mid
  286–290, 295–300 (11); near 301–306 (6); holdout 277–280, 291–294 (8).
- Victim evaluation: five seeds 0–4 with common random numbers; suppression
  `1 − mean(pred_disp)/mean(gt_disp)`; coverage c03 = fraction of frames with suppression ≥ .30.
- Mid-positive rule: mid mean gain ≥ .02 and (mid c03 gain ≥ 1 training frame or max failing-mid
  frame gain ≥ .10); failing mid frames 297, 298, 300. In Stage B gains are paired to the
  anchor used (for B0 this is the old rule); B0-relative numbers are also reported.
- Holdout never selects; near is reported only; no near gradient; no far data loss in Stage B.
- Old Route 1b settings and results remain archived; the old 10-arm scan must not be resumed.

---

## 7. File index

| file | content |
|---|---|
| [`observation_consistency_design.md`](observation_consistency_design.md) | active route rationale, confirmed definition and design summary |
| [`stage_a/protocol.md`](stage_a/protocol.md) | Stage A forward-only operator/tolerance/forward audit protocol |
| [`stage_a/implementation.md`](stage_a/implementation.md) | Stage A implementation record: code, commands, self-tests, local anchor audit and pending server run |
| [`stage_b/protocol.md`](stage_b/protocol.md) | Stage B minimal training plan (gated) |
| [`stage_c/protocol.md`](stage_c/protocol.md) | Stage C extension outline (gated) |
| [`../d2/legibility_route1b_result.md`](../d2/legibility_route1b_result.md) | archived Route 1b result and postmortem |
| [`../../src/utils/d2_stage1_sampling.py`](../../../src/utils/d2_stage1_sampling.py) | existing far-observation sampling operator to reuse/extend |
| [`../../src/utils/d2_oc.py`](../../../src/utils/d2_oc.py) | Stage A core: native far-pixel operator, rank/nullspace audit, tolerance/box projection, target panel, residual batch |
| [`../../experiments/probes/scale_multiplex/oc_route/d2_oc_stage_a.py`](../../../experiments/probes/scale_multiplex/oc_route/d2_oc_stage_a.py) | Stage A runner (anchor-audit / prepare / eval / report) |
