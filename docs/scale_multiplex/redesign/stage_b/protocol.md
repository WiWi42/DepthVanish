# Stage B — minimal training proof inside the far-consistent set (gated plan)

**Status (2026-12-31).** **Gated plan archived; not started.** Stage B begins only after Stage A
returns GO and freezes the operator, anchor(s), exact/tolerance choice, tolerance value and
projection procedure. It uses the user-confirmed design in [`../README.md`](../README.md) and
the route definition in [`../observation_consistency_design.md`](../observation_consistency_design.md).
No large scan, no geometry change, no reopening of Route 1b.

**Question.** Inside the frozen far-consistent set, can a full 32×45 unit improve the mid
attack objective (and, with clarity pressure, become visibly clearer) while keeping the far
camera observation and the far victim response safe? Does image-space far consistency alone
protect the victim far response, or is a secondary far guard still needed?

---

## 1. Frozen inputs from Stage A

- Operator `A_far`: native far-camera-pixel sampling on the 12 training far frames, both views,
  `area4`, fully covered interior, 4×4 tiling folded to the 32×45 unit.
- Derived 8×9 coarse grid (4×5 design-px coarse cells) for anchor interpretation, per-coarse-
  unit diagnostics and clarity panels; it is not a design-grid block-mean constraint.
- Anchor(s): primary B0 r250; R210 only if Stage A's five-seed rule freezes it as the earliest
  full far-preserved checkpoint; R140 as the user-requested onset/trade-off branch (retained
  for the trade-off test, adoption-eligible only if the full B0-reference rule is met).
  Anchor units must match the Stage A SHAs.
- Constraint choice: exact nullspace `Z` if Stage A found it non-trivial and viable; otherwise
  tolerance `rho*` (relative far RMS) and its absolute `eps`, frozen in Stage A.
- Projection and box handling: the Stage A SVD/ridge projection plus alternating box
  projection; no change of tolerance, row construction, frames or geometry.
- Full 32×45 design unit remains the optimization variable (1440 values). 8×9/16×18 are not
  hard parameterizations; they may be used for diagnostics, clarity panels or structured
  initialization from Stage A.

If Stage A is NO-GO, this plan is not executed. Any change to the frozen operator, anchor or
tolerance requires a new pre-registered protocol.

---

## 2. Optimization problem

For anchor `u0`:

```text
minimize   L_mid(u) + lambda_clar * L_clarity(u) + lambda_vfar * L_vfar(u)
subject to u in C_far  and  u in [-0.5, 0.5]^{1440}
```

- **`C_far`**: `A_far (u − u0) = 0` (exact, if Stage A freezes exact) or
  `||A_far (u − u0)||_2 / ||A_far u0||_2 <= rho*` (tolerance, if Stage A freezes tolerance).
  The box is always required.
- **`L_mid`**: the same mid attack loss as H/P/Route 1b, adapted to the full 32×45 variable:
  11 mid training frames `286–290, 295–300`, equalised per-frame squared error, one-unit-width
  period target (same `period_k=1` target as the archived line). No far data loss, no near
  loss, no holdout gradient. The exact existing implementation should be reused rather than
  re-derived.
- **`L_clarity`**: optional; see §4. In the no-clarity arm `lambda_clar = 0`.
- **`L_vfar`**: optional secondary guard; see §5. In the main arms `lambda_vfar = 0`.

The observation constraint is the mechanism. The far hinge, if used, is only a secondary
victim-response guard and must never replace or mask the image-space constraint.

---

## 3. Parameterization and optimizer

- Variable: full 32×45 unit `u`; initialize at `u0` (anchor). No parent-mean projection, no
  zero-mean-per-coarse-cell constraint, no G0/G1 readback requirement.
- Exact case: parameterize `u = u0 + Z z` with `Z` the Stage A nullspace basis; optimize `z`;
  enforce the box by projection/Dykstra/penalty as specified in Stage A and check exact
  residual after box handling. If exact+box is infeasible for the optimized point, report it.
- Tolerance case: projected Adam in `u`-space: after each Adam step, project the candidate
  onto `C_far ∩ box` by the Stage A alternating projection; keep the optimizer state in `u`
  space. Record the projection displacement, residual before/after, box clip fraction and
  iteration count per round. If projection is not converged, the round is flagged.
- Optimizer: Adam, constant learning rate `0.01`, **60 rounds**, checkpoints every 10 rounds
  (`10, 20, 30, 40, 50, 60`). One deterministic run per arm. Start at round 0 = anchor.
- No hyperparameter search in Stage B. If a learning-rate/rounds change is needed, it is a
  new pre-registered amendment, not an in-run sweep.
- Every round logs: mid loss, gradient norms, clarity term values/gradient shares, far hinge
  activity (if any), far observation residual, box stats, and checkpoint verification.

Working defaults follow the archived Route 1b optimizer (Adam, `lr=0.01`, 60 rounds,
checkpoints every 10); no new learning-rate scan is opened.

---

## 4. Clarity options

The user's clarity target is visual: clear visible texture patterns, clustered same-colour
regions, high contrast and few grey transitions; strict K=2 is **not** required. Stage A
selects whether structured targets or a light prior look better. Stage B uses one of:

1. **Light full-resolution prior — default.** `TV(u) + binary_entropy(u)` defined directly on
   the full 32×45 unit, with the same functional forms as the archived Route 1b terms:
   `TV = mean |Δx| + mean |Δy|`; binary entropy of tone `p = u + 0.5` (clipped away from 0/1).
   Calibrate the weights once at the anchor (round 0) so the combined clarity gradient norm is
   **4% of the mid-data gradient norm** at the anchor, using the archived gradient-share
   method; report lambdas and effective share. This is a light prior, not a hard palette.
2. **Soft palette prior (optional).** A learnable 2- or 3-centre soft assignment penalty
   encouraging values near centres without hard K, calibrated by the same gradient-share
   method. Use only if Stage A's structured targets indicate a palette-like structure; do
   not add a separate scan.
3. **Structured initialization (conditional).** Initialize from the best Stage A projected
   structured target (e.g. `VSTRIPE-2`/`CHECKER-2`) and run mid optimization inside the same
   frozen far-consistent set, with the light prior above. This is one pre-registered run, not
   a style sweep.

`OC-STRUCT-MID-CLAR` is included only when Stage A finds a structured target viable and the
user agrees that structured initialization is worth one run. No strict binary projection and
no post-hoc quantization are applied.

---

## 5. Secondary far victim guard (`L_vfar`)

Same form as old-logic H, applied only in the guard arms:

```text
deficit_f = max(0, s_anchor(f) - s_cand(f) - 0.005)
L_vfar = mean over active far frames of deficit_f^2
```

with far frames `270–276, 281–285`; weight fixed as in the archived far-hinge formulation;
active frames contribute their unit-norm direction after the mid rescale. Report hinge
activity per round and frames. The guard arms test whether the victim response needs extra
protection beyond image-space observation consistency; they do not redefine the mechanism.

---

## 6. Minimal arm set

Required training arms (full 32×45, same optimizer/rounds):

| arm | far observation constraint | mid loss | clarity | far hinge | role |
|---|---|---|---|---|---|
| `OC-MID` | frozen exact or tolerance | yes | off | off | core mechanism: can the far-consistent set alone improve mid? |
| `OC-MID-CLAR` | frozen | yes | light full-res TV+entropy (or Stage A choice) | off | core + visual clarity inside the far-consistent set |
| `OC-MID-FARG` | frozen | yes | off | on | tests whether a secondary victim guard is needed beyond image consistency |
| `FREE-MID` | none | yes | off | off | fair unconstrained full-32×45 control; isolates the effect of the far-consistency constraint |

Conditional arms (only if triggered):

- If Stage A freezes exact nullspace and it is non-trivial, `OC-MID` uses the exact
  parameterization; optionally add `OC-TOL-MID` only if Stage A also froze a tolerance and
  both are of interest. Do not run both by default.
- `OC-MID-CLAR-FARG`: clarity + far hinge, only if `OC-MID-CLAR` is positive on mid/clarity
  but victim far safety needs the guard.
- `OC-STRUCT-MID-CLAR`: one run starting from the best Stage A projected structured target.
- **Early/onset-anchor replication:** Stage A evaluates the rule-based early anchor R210 and the
  user-requested onset anchor R140 at the same frozen tolerance. If R210 is frozen as
  far-preserved and visually clearer than B0, repeat the winning Stage B arm (one run) on
  R210. If R140 is visually preferred, repeat the winning arm (one run) on R140 as the
  onset/trade-off branch; an R140-anchored finalist must still meet the full B0-reference
  far-preserved rule to be adoption-eligible. This directly tests the far-overfitting versus
  legibility trade-off; no separate anchor sweep.

Reference controls (not retrained): B0 (primary anchor), R210 (if frozen), R140 onset baseline,
H r060, P r060, and archived R1a/C0 as historical context. Holdout is never used to select.

**Total new training:** at most 4–6 runs × 60 rounds, one deterministic run per arm. No new
10-arm scan. If compute is limited, priority order is `OC-MID`, `OC-MID-CLAR`, `FREE-MID`,
`OC-MID-FARG`, then conditional arms.

---

## 7. Evaluation and selection

Each checkpoint (`round 10..60`) is evaluated with the same five-seed CRN evaluator, `area4`,
37-frame window, and the archived far/mid/near/overall/holdout definitions. In addition:

1. **Far observation consistency**: compute `RMS_far`, `rho`, per-frame/view residual and
   per-coarse-cell residual (8×9) for the saved unit. A checkpoint must be within the frozen
   tolerance (and pass box) independently of the far hinge.
2. **Far victim safety** relative to its anchor: far guard c03 ≥ .90, mean ≥ .410,
   min ≥ .273; far c03 ≥ anchor c03; far mean ≥ anchor mean − .005; far min ≥
   `.273 + 0.5·(anchor_far_min − .273)`. (For B0: c03 1.000, mean .4359, min .3121, floor
   .2926.) The far hinge is not allowed to be the only reason this passes: report hinge
   activity and require the no-hinge arm to be judged on image consistency + victim response.
   For the R140 onset branch, also report anchor-relative no-degradation (no absolute guard)
   as a diagnostic, but **adoption-eligibility requires the full B0-reference rule above**;
   R140's own far level does not silently replace the B0 requirement.
3. **Overall**: `overall_ok` paired to the anchor: overall c03 ≥ anchor overall c03 and overall
   mean ≥ anchor overall mean − .005; B0-relative values also reported.
4. **Mid-positive** paired to the anchor: mid mean gain ≥ .02 and (mid c03 gain ≥ 1 training
   frame or max failing-mid frame gain ≥ .10), failing mid frames `297, 298, 300`; B0-relative
   values also reported.
5. **Clarity**: full-resolution (and diagnostic 16×18/8×9) clarity panel plus contact sheets;
   visual review is the primary clarity gate.

**Attack-primary checkpoint**: among checkpoints satisfying far observation consistency, far
victim safety, `overall_ok` and mid-positive, the one with the largest mid mean gain (ties:
mid c03 gain, then lower round). All checkpoints are reported. The user then reviews the
attack-primary and any other technically feasible checkpoints visually; selection requires
the visual clarity gate. Holdout is reported only and never selects.

**Positive Stage B result** requires at least one arm/checkpoint with all of:

- far observation residual within the frozen tolerance (image consistency, no hinge reliance);
- far victim safety relative to its anchor (and, for an R140-onset-branch finalist, the full
  B0-reference far-preserved rule);
- mid-positive and overall-ok (paired to anchor);
- user visual clarity acceptance;
- holdout reported, not used for selection.

If the no-hinge arm passes, record that image-space observation consistency alone protected
the far victim response; if only the far-hinge arm passes, record that a secondary guard is
still required (and report image consistency separately). If no arm/checkpoint passes, Stage B
is negative and Stage C is not entered.

---

## 8. Outputs and stop rules

Planned output directory: `results/temporal/scale_multiplex/oc_route/stage_b/` (to be created
when implemented), with per-arm runs, checkpoints, logs, five-seed evaluation shards or
condition tables, clarity panels, contact sheets, far residual maps, and a report following
the existing report conventions.

Stop rules:

- If Stage A is NO-GO or the frozen settings are incomplete: do not start Stage B.
- If the far-consistency projection collapses all detail or repeatedly fails box feasibility:
  report a negative constraint result; do not relax the tolerance or weaken the box.
- If no checkpoint meets far observation consistency + far victim safety + mid-positive +
  overall-ok: report negative; do not proceed to Stage C; do not start a broad scan.
- If technical criteria pass but no candidate passes visual clarity: report the clarity
  failure and revisit clarity design only through a new pre-registered Stage B amendment.
- No post-hoc tolerance, anchor, geometry, seed, frame-set or threshold changes.

---

## 9. Non-goals

- No reopening of Route 1b's algebraic G0/G1 readback or its aborted scan.
- No far data loss in the mid objective; no near gradient; no holdout selection.
- No manual far-pixel block `b`; no design-grid block-mean constraint.
- No geometry/N/board-size changes inside Stage B.
- No large hyperparameter/clarity/anchor scan.
- No physical/print/cross-model claims; these wait for Stage C and later stages.
