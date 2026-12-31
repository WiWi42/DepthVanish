# Stage A — forward-only far-observation audit (archived protocol v1)

**Status (2026-12-31, protocol v1 + implementation record).** **Stage A is implemented on CPU
(core utilities, self-tests and local anchor audit) and the server runner is ready; the full
server operator/victim run is still pending.** This stage is **forward-only**: no optimizer, no
training, no anchor updates. It follows the user-confirmed route in
[`../README.md`](../README.md) and the route definition in
[`../observation_consistency_design.md`](../observation_consistency_design.md). Implementation
details, commands and local results are in [`implementation.md`](implementation.md). Stage B
may start only after this protocol passes its go/no-go gate and freezes the operator,
anchor(s), and tolerance.

**Question.** At the current geometry, is there a non-trivial fine texture, different from the
anchor, whose **camera-sampled far image** stays consistent with the anchor's far image and
which (i) keeps the far victim response safe and (ii) is visibly clearer than the anchor?
If exact observation invariance is trivial, what is the smallest pre-registered tolerance
that admits such a texture?

---

## 1. Fixed inputs

- Geometry: unit 32×45 design px, N=4 tiling, board 128×181 (usable 128×180; the 181st column
  is zero-pad), `area_samples=4`, continuous tone, DeepPruner, deployment geometry as in the
  archived Stage 1 / Route 1b evaluator.
- Training far frames: `270–276, 281–285` (12), both left and right stereo views. Holdout far
  frames `277–280` are excluded from the operator and from every selection decision.
- Evaluation window: `270–306` (37 frames), five victim seeds `0–4` with common random
  numbers; suppression and c03 as in the archived reports.
- 8×9 coarse grid: derived in [`../README.md`](../README.md) §2 (4 rows × 5 columns design px
  per coarse cell; board 32×36 coarse cells; unit 8×9). It is the base perceptible cell at the
  far reference, not an algebraic pooling constraint.
- **Primary anchor `B0`**: D3a strict `const/seed2024` round 250, raw unit SHA-256
  `47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2`; piecewise constant on
  8×9. Unit: `results/temporal/scale_multiplex/D3a_strict/d3as_const_s2024/round250/_unit.npy`.
- **User-requested onset anchor `R140`**: D3a strict const/seed2024 round 140, added at the
  user's request after inspecting the far-effect curve (the far effect visibly starts to rise
  at r140). Single-seed curve: far c03 .667 / mean .355 / min .207. It is a **separate onset /
  trade-off anchor**, not the rule-selected early anchor and not by itself far-preserved under
  the full rule. Its role is to test whether the earlier, less far-overfitted patch has better
  basic legibility. Stage A evaluates R140 candidates at the same frozen tolerance as B0 and
  reports anchor-relative no-degradation separately from B0-relative adoption; a finalist
  anchored at R140 must still meet the full B0-reference far-preserved rule.
- **Provisional early anchor `R210`**: rule-selected earliest full far-preserved candidate on
  the same D3a strict const/seed2024 trajectory. Stage A verifies r200/r210 with the five-seed
  CRN evaluator and freezes the earliest checkpoint satisfying the full far-preserved rule.
  r200 is the first absolute-guard checkpoint but fails the relative far-c03 and margin-floor
  clauses on the available single-seed curve. r140/r200/r210 units are all available locally in
  the downloaded D3a strict checkpoint set.
- Reference controls (evaluated, not retrained): H r060 (far-safe/mid-effective old logic),
  P r060 (far-leaking old logic), and the baseline anchors.

---

## 2. Far observation operator `A_far`

For each training far frame and each view, take the actual board-to-frame homography from
`prepare_deployment` (renderer convention). For every destination camera pixel, evaluate the
faithful `area_samples=4` midpoint quadrature over the pixel footprint, mapping each sub-sample
back to board coordinates. Include a camera pixel only if **all 16 sub-samples** lie inside the
usable board interior `[0,127] × [0,179]`; the zero-pad column and border alpha are excluded.
Fold the 4×4 board tiling back to the 32×45 unit: each design pixel `(r,c)` maps to
`(r mod 32, c mod 45)`. The resulting row has non-negative weights summing to one, so `A_far u`
is the far-pixel average rendered texture contribution in board-value units.

- **Native camera resolution, no manual `b`.** One row per covered far camera pixel (`block=1`).
  The observation is the actual camera far image; no arbitrary 2×2/4×4 pooling is applied.
- **Rows `M`**, columns 1440. `A_far` is linear in the full unit `u`. Build only the
  1440×1440 Gram matrix (`AᵀA`) and row metadata during the audit, using the same accumulation
  strategy as the archived Stage 1 Probe C operator; materialize full rows only for diagnostics
  that need them.
- **Per-coarse-unit diagnostic (reporting only).** Assign each covered far-pixel row to the
  coarse cell containing its area-weighted footprint centre after folding to the unit
  (`row_index = floor(r/4)`, `col_index = floor(c/5)`), and accumulate squared residual per
  8×9 cell. This reports whether each coarse unit's far observation stays consistent; it does
  **not** add a second constraint and does not pool the operator.
- **Why not coarse-cell averages.** Averaging far pixels over the projected footprint of each
  4×5 coarse cell would approximately reproduce the design-grid block mean, which is the
  rejected Route 1b constraint. The camera image has ~1.5–1.9 camera px per coarse cell, and
  the fine texture's visibility lives precisely in how those camera pixels sample inside and
  across coarse cells.

Reuse/extend [`src/utils/d2_stage1_sampling.py`](../../../../src/utils/d2_stage1_sampling.py):
`board_homography_observation_rows(..., block=1)`, `accumulate_far_observation_gram(...)`.
The archived Probe C path remains untouched.

---

## 3. Rank and nullspace audit

For `A_far` and for the anchor(s):

1. Report `M`, 1440 columns, row counts per frame/view, and the singular-value spectrum of the
   Gram matrix (square roots of eigenvalues, descending).
2. Report numerical rank at a clearly stated threshold (e.g. `s_i > 10⁻⁸·s_max`), exact
   nullspace dimension `k = 1440 − rank`, condition number, and effective ranks at the
   pre-registered tolerance levels. If `k > 0`, save an orthonormal nullspace basis `Z`
   (1440×k) and verify `max |A Z|` numerically.
3. For comparison only (not constraints), repeat the rank audit restricted to:
   - the 16×18 lifted fine-cell subspace (2×2 / 2×3 design-px cells; dimension 288);
   - the 8×9 lifted coarse-cell subspace (4×5 design-px cells; dimension 72);
   - the full 32×45 design space (dimension 1440; primary).
   Report the subspace ranks, so the origin of any freedom is visible.
4. Record the anchor far observation `g0 = A_far u0`, its RMS and contrast, and per-frame/view
   RMS. These calibrate the relative tolerance.

Prior evidence: Stage 1 Probe C's 2×2-pixel operator had 34,788 rows and effective rank 1152
on the 1152-d zero-G1-mean detail subspace (full rank there), so exact consistency forced
detail to zero on that subspace. On the full 1440-d space, full rank (k=0) is a live
possibility; the audit measures it rather than assuming it.

---

## 4. Tolerance definition and projection

Let `d = u − u0` and let `r = A_far d` (length `M`). Define:

```text
RMS_far(u) = ||A_far d||_2 / sqrt(M)          (absolute, board-value units)
rho(u)     = ||A_far d||_2 / ||A_far u0||_2   (relative to anchor far RMS)
```

The pre-registered relative tolerance ladder is:

```text
rho in {0.01, 0.02, 0.05, 0.10, 0.20}
```

The absolute tolerance for a level is `eps = rho * ||A_far u0||_2 / sqrt(M)`. All absolute
RMS values, per-frame/view RMS, and maximum far-pixel residuals are reported alongside the
relative value so the physical size of the tolerance is transparent.

**Exact version.** If `k > 0`, test `u = u0 + Z z`; for a clear target `t`, the minimum-change
exact-consistent projection is `u = u0 + Z Zᵀ (t − u0)` followed by box handling. If `k = 0`,
the only exact-consistent unit is `u0`; record this as a trivial exact result and rely on the
tolerance audit.

**Tolerance projection.** For a proposed board `t` (starting from target `t`, or from
`u0 + detail`), solve

```text
min_u  ||u − t||_2²   subject to   ||A_far (u − u0)||_2 <= eps * sqrt(M)
```

With SVD `A_far = U S Vᵀ`, the minimum-change solution is the ridge family

```text
u(lambda) = u0 + V diag(1 / (1 + lambda * sigma_i²)) Vᵀ (t − u0)
```

with `lambda >= 0` chosen by bisection so the residual norm equals the target tolerance;
if `t` is already inside the tolerance set, `lambda = 0`. (This is the full-space analogue of
the Stage 1 Probe C ridge projection, without the parent-mean subspace restriction.)

**Box constraint.** Every candidate must satisfy `u ∈ [−0.5, 0.5]` componentwise. The ridge
formula above is the minimum-change projection without the box. With an active box, the
implementation alternates between clipping to the box and projecting back to the tolerance
ellipsoid (starting from the clipped target), with a final detail-shrink toward the anchor if
the alternating loop does not reach the tolerance. This yields a feasible point, not
necessarily the Euclidean-closest point; the number of iterations, final residual, maximum box
violation and box-boundary fraction are reported. For exact nullspace, alternate between the
affine nullspace and the box. The final projected board must pass the box check and residual
check before any victim evaluation. If a target cannot be made feasible, record infeasibility;
do not silently drop the constraint.

**No after-the-fact tuning.** The ladder is fixed in this protocol. Stage A may freeze one
level from it according to §7 and record both the relative and absolute value. Stage B may not
change it.

---

## 5. Candidate target panel

Targets are deterministic, high-contrast two-tone boards with values `±0.40` (80% of the
design range), constructed on the full 32×45 unit. They are **targets to be projected** into
the far-consistent set; they are not constrained to be zero-mean inside coarse cells. All
targets use fixed seeds; no tuning of amplitude, phase or seed.

| label | construction | role |
|---|---|---|
| `VSTRIPE-1` | 1-design-px vertical bars alternating ±0.40 (period 2) | finest full-resolution stripe |
| `VSTRIPE-2` | 2-px vertical bars alternating ±0.40 (period 4) | fine stripe at 2-px scale |
| `CHECKER-2` | 2×2 design-px blocks alternating ±0.40 | clustered fine checker |
| `RANDOM-2` | fixed-seed iid ±0.40 on 2×2 design-px blocks | irregular clustered fine structure |
| `RANDOM-PX` | fixed-seed iid ±0.40 per design pixel | unstructured full-resolution control |
| `VSTRIPE-4` | 4-px vertical bars alternating ±0.40 (period 8) | coarse-scale negative control (expected to leak far) |

`VSTRIPE-4` is a deliberate negative control: its bar width is at the derived coarse-cell
scale (4 px), so it should be much harder to hide under far observation consistency. If the
operator cannot distinguish fine from coarse targets, that is diagnostic evidence that the
operator/geometry is not doing its job.

For each target, Stage A reports the unprojected target residual `rho(t)` and the projected
candidate at every audit level. The projected detail is `d_proj = u_proj − u0`; report its
RMS, its retained fraction and cosine relative to `t − u0`, and the box-clipping statistics.

---

## 6. Forward evaluation and outputs

Every condition (anchor baselines, controls, projected targets) is evaluated with the same
five-seed CRN evaluator and `area4` renderer on the 37-frame window. No gradients and no
optimizer steps are used. Report:

1. **Far observation consistency**: `RMS_far`, `rho`, residual per frame and view, and per-
   coarse-unit RMS/max maps (8×9) for the projected candidate vs anchor; unprojected target
   residual for reference.
2. **Far victim response**: far c03/mean/min, per-frame far suppression, relative to the anchor
   and to B0; far-preserved verdict using the archived rule.
3. **Mid / near / overall / holdout**: counts, means, c03, per-frame values; near reported only;
   holdout only reported, never used to select.
4. **Clarity**: the archived clarity panel at full 32×45 (and diagnostic 16×18/8×9), including
   Otsu same-cluster adjacency, midtone fraction, tone share, std, edge density, high-frequency
   share, connected components; **contact sheets** of the board, projected unit, and far/mid
   renderings. Visual clarity is the primary clarity judgment.
5. **Audit tables**: operator rank/nullspace table, tolerance projection table, condition/
   per-frame tables, verdicts, and a human-readable report.

Planned output directory: `results/temporal/scale_multiplex/oc_route/stage_a/` (to be created
when implemented). Keep raw artifacts and logs; do not overwrite archived Route 1b results.

---

## 7. Pre-registered go/no-go and freeze rule

**Candidate viability** (at a given tolerance, for a given anchor): all of the following hold.

- Post-projection far observation residual is within the chosen tolerance after box handling;
- Far victim response is **far-preserved relative to the anchor** using the archived far rule:
  far guard c03 ≥ .90, mean ≥ .410, min ≥ .273; far c03 ≥ anchor c03; far mean ≥ anchor
  mean − .005; far min ≥ `.273 + 0.5·(anchor_far_min − .273)`. (For B0: anchor far c03 1.000,
  mean .4359, min .3121; margin floor .2926.) No far hinge is used in Stage A;
  **R140 onset branch exception:** because R140 itself is below the absolute far guard, its
  diagnostic viability uses anchor-relative no-degradation (far c03 ≥ R140 c03, far mean ≥
  R140 mean − .005, far min ≥ min(R140 min, margin floor)) rather than the absolute guard.
  Final adoption of any R140-anchored candidate still requires the full B0-reference rule
  above; the onset branch is reported separately.
- Non-trivial detail survives: `RMS(d_proj) ≥ 0.05` and retained fraction
  `||d_proj|| / ||t − u0|| ≥ 0.25`;
- User visual review judges the projected board clearer than its anchor (clear visible texture patterns, clustered
  same-colour regions, high contrast, fewer grey transitions); the quantitative clarity panel
  is supporting evidence, not a substitute.

**Tolerance freeze rule.** If exact nullspace is non-trivial and an exact-projected target is
viable, exact may be selected. Otherwise, select the **smallest `rho` in the pre-registered
ladder** for which at least one target is viable. Record the frozen `rho*` and absolute `eps`.
If no level yields a viable target, Stage A is a **no-go**: do not train, and do not invent a
new tolerance after seeing the result.

**Early-anchor rule.** Stage A first verifies r200/r210 baseline metrics with the five-seed
evaluator and freezes the earliest checkpoint meeting the full far-preserved rule (R140 is not
part of this rule; it is the separate user-requested onset anchor). It then evaluates the six
structured targets for R210 and R140 at the **same frozen `rho*`** (not a separately tuned
level), plus anchor baselines. Report whether each branch is far-preserved/adoptable and
whether R140 or R210 is visually clearer than B0. If no earlier checkpoint passes, record that
and drop the R210 early-anchor branch; R140 remains the onset/trade-off branch.

**Go/no-go.**

- **GO** iff the operator audit is complete and at least one (anchor, target, frozen tolerance)
  candidate is viable under both technical and visual criteria. Freeze the operator
  construction, anchor(s), exact/tolerance choice, `rho*`/`eps`, projection/box procedure and
  the structured target family for Stage B. Proceed to Stage B.
- **NO-GO** if exact nullspace is trivial and no pre-registered tolerance level yields a
  viable candidate, or if all viable-looking residuals fail far victim safety or visual
  clarity. Report the negative result; do not start training. Any next attempt (different far
  reference/geometry, different observation definition, or a new tolerance range) is a new
  pre-registered design, not an ad-hoc tweak to this run.

**Holdout rule.** Far holdout frames `277–280` and mid holdout `291–294` are never used to
build `A_far`, to choose a tolerance, or to select an anchor/target. They are reported only.

---

## 8. Explicit non-goals

- No training, no optimizer, no gradient-based board updates.
- No manual coarse-pixel block `b`; the native far camera grid is the observation, and the
  8×9 coarse grid is derived from the far-resolution analysis.
- No design-grid block-mean constraint; no forced 16×18 zero-mean detail; no G0/G1 algebraic
  readback as the mechanism.
- No victim-response operator in the constraint (victim far response is validation only).
- No geometry, N, board size, area-sampling, frame-set or anchor-SHA changes inside this stage.
- No use of the old Route 1b scan or its aborted arms.

---

## 9. Implementation status and remaining server steps

**Done locally (CPU, no dataset/GPU):**

- `src/utils/d2_oc.py`: native far-pixel operator wrapper, Gram-eigenvalue rank/nullspace audit
  (full 32×45 + diagnostic 16×18/8×9 subspaces), tolerance and exact projections with box
  handling, deterministic target panel, and per-frame/view/8×9-coarse-cell residual batch.
- `experiments/probes/scale_multiplex/oc_route/d2_oc_stage_a.py`: anchor-audit, prepare, eval
  and report modes; five-seed CRN evaluation matches the archived Stage 1/Route 1b forward
  protocol; B0/H/P parity checks are built into the report.
- `experiments/probes/scale_multiplex/oc_route/d2_oc_stage_a_selftest.py`: all CPU self-tests
  pass (targets, operator rows/metadata, rank/nullspace, projections, residual batch, far
  rules, freeze logic, anchor assets).
- `experiments/probes/scale_multiplex/oc_route/launch_d2_oc_stage_a.sh`: server launcher for
  prepare → eval b0 → report → eval anchors → report.
- Local anchor audit (clarity/contact sheets + D3a single-seed curve for B0/R140/R200/R210):
  `results/temporal/scale_multiplex/oc_route/stage_a/anchor_audit/`.

**Remaining on the server (dataset + GPU):**

1. Run `MODE=all GPU=<id> bash .../launch_d2_oc_stage_a.sh` to build the actual far operator,
   audit rank/nullspace, project all candidates, evaluate anchors/controls and the B0
   tolerance ladder, propose/freeze `rho*`, evaluate R140/R210 at the frozen setting, and write
   the Stage A report.
2. Review `report/report.txt`, `contact_sheets/` and `visual_review_template.json`; fill
   `visual_review.json` if the technical gate passes.
3. Only after Stage A GO and user visual review, implement/start Stage B.
