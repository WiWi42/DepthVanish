# Scale multiplex — observation-consistency route (active design)

**Status (2026-12-31).** Active scale-multiplex experimental route for detailed design;
**not frozen and not implemented**. The three-stage A/B/C structure is accepted in discussion;
constraints and optimization settings below are to be finalized with the user. It follows the
postmortem of Route 1b ([result](../d2/legibility_route1b_result.md)) and the user's
clarification that the intended mechanism is **far-observation consistency**, not algebraic
design-grid block averaging. Route 1b and its naive scan are archived/superseded.

---

## 1. Why the previous line is superseded

Route 1b enforced:

- exact algebraic parent readback: the area-weighted average of the four fine cells in each
  coarse cell equals the coarse value;
- a one-sided far hinge relative to B0;
- a soft clarity loss.

The default result was negative for the intended goal: trainable-G0 arms R1b and C0 failed far
at every checkpoint; the only far-safe arm, R1a, froze G0 and left the grey coarse layout
unchanged. A far hinge is a response-level penalty, not an observation-invariant constraint;
old-logic P and Stage 1 Probe C both show that exact block means can still leak far. Therefore
these experiments do not answer the intended question.

The user's statement of the goal:

> Fine values inside a coarse unit may be optimized, provided that the coarse unit result
> computed through the camera sampling process remains unchanged as distance changes. Just as
> different sharp images may blur to the same out-of-focus image, the map from fine detail to
> far observation is many-to-one.

This is an **observation-consistency / approximate-nullspace** problem. The redesign is built
around that definition.

---

## 2. New core definition

Let `T` be the full design texture (the 128×181 board, or the 32×45 unit tiled 4×4). Let
`O_far` be a **far observation operator** mapping the design texture to what is observed at the
training far frames. Then:

1. **Coarse target**: `O_far(B0)` — the far observation of the chosen far-effective anchor B0
   (or of a later chosen envelope; B0 is the initial default).
2. **Feasible refinement**: a texture `T` is far-consistent if `O_far(T)` is equal to
   `O_far(B0)` (exact version) or within a pre-registered tolerance (approximate version).
3. **Fine freedom**: fine detail is free to vary in the approximate nullspace of `O_far`; its
   design-grid block mean need not be zero.
4. **Attack and clarity**: within that feasible set, optimize the mid attack objective and
   desired visual clarity; near is report-only; holdout never selects.
5. **Victim far response** is evaluated as the real endpoint. Image-space consistency may be used
   as the training constraint; actual far suppression/coverage must also remain safe. The far
   hinge may remain only as a secondary safety guard, not as the primary mechanism.

The phrase “coarse unit” in this redesign means the **far-observed result** (e.g., a far image or
a pooled far-pixel block), not an unconditional 8×9 block average in the design file.

---

## 3. Key choices to confirm before implementation

| choice | options | recommended starting point | why |
|---|---|---|---|
| far observation operator | (a) camera image-space operator: homography + 4×4 area sampling + far-pixel pooling; (b) victim-response operator: far suppression/feature map; (c) both | **(a) as the constraint, (b) as validation/guard** | (a) is deterministic, differentiable and matches the “different sharp images blur to same image” analogy; (b) is nonlinear/stochastic but is the actual endpoint |
| coarse target | far observation of B0; H r060; a new clear anchor | **B0 far observation** | B0 is the existing far-effective anchor and preserves comparability; H is an attack upper bound/control |
| fine parameterization | full 32×45 unit; 8×9 coarse + 16×18 fine; 8×9 + 16×18 + 32×45; full board 128×181 | **full 32×45 unit first** (no forced block-mean constraints); add a hierarchy only if needed for regularization/printability | removes the accidental algebraic constraint; tests whether observation-consistent fine freedom exists at the current unit resolution |
| consistency strength | exact `O_far(T)=O_far(B0)`; relative tolerance; residual penalty | **Stage A measures the full operator rank/nullspace first; then freeze exact or a single tolerance before training** | Stage 1 Probe C found the operator full-rank on the G2 parent-nullspace; exactness may force detail toward zero, so the nullspace/tolerance must be measured before choosing |
| geometry / base | current 32×45 / 4×4 / B0 r250 / area4; or revisit print size/geometry | **keep current line for Stage A**, so the mechanism test is not confounded by geometry; revisit geometry only if observation feasibility fails | isolates the concept; prior D0/D1 scale facts remain applicable |
| far victim protection | none; far safety evaluation only; far hinge as secondary guard; two-sided far constraint | **evaluate far safety; add hinge only as a secondary guard after image-space consistency** | prevents confusing hinge protection with observation invariance |
| clarity objective | none in first feasibility test; TV/entropy; visual-targeted; structural prior | **first test whether any nontrivial far-consistent fine detail exists that also looks clearer; add clarity pressure only after feasibility** | avoids optimizing an unfeasible set; clarity is the user's primary gate but should be tested inside the far-consistent set |
| rollback / base change | fixed B0 only; allow new coarse anchors | **fixed B0 first; no base sweep** | one variable at a time; revisit only after a positive mechanism signal |

If the user's intended standard is strictly “different clear textures blur to the same far image”
at image level, option (a) with an exact/approximately nullspace is the direct implementation;
victim response is then an independent validation, not the definition.

---

## 4. Proposed staged plan (do not jump to a large scan)

### Stage A — Forward-only observation audit (first, no training)

Goal: determine whether nontrivial far-consistent fine structure exists and how much freedom
there is.

1. Build the far observation operator `O_far` for the current line:
   - training far frames 270–276, 281–285 (12 frames), both left/right views;
   - actual per-frame board-to-frame homographies from `prepare_deployment`;
   - 4×4 midpoint area sampling, matching the faithful renderer;
   - far destination pixels grouped into aligned 2×2 (or other pre-registered) far-pixel blocks,
     fully board-covered interior only; fold the 4×4 board tiling back to the 32×45 unit;
   - reuse/extend Stage 1 Probe C implementation in
     [`src/utils/d2_stage1_sampling.py`](../../../src/utils/d2_stage1_sampling.py).
2. Measure `O_far` on the **full 32×45 unit space** (no forced zero-mean parent constraint), and
   separately on 16×18 / 8×9 design grids; report row count, singular values, effective rank,
   nullspace dimension, and conditioning.
3. Construct deterministic test details:
   - random patterns projected into the exact/approximate nullspace;
   - structured clear patterns (stripes/blocks/checker-like) projected into the nullspace;
   - compare their far observation residual with B0 and with unprojected patterns.
4. Evaluate forward-only under the same evaluator:
   - far image residual and far victim suppression/coverage;
   - mid/near victim response;
   - visual clarity panel + contact sheets.
5. Go/no-go: is there a nontrivial fine pattern (different from B0) that (i) preserves far
   observation/victim response and (ii) is visually clearer than B0? If exact nullspace is
   trivial or only yields invisible/useless detail, test tolerance or revisit geometry/print
   scale before any training.

Deliverable: forward-only operator audit with rank/nullspace table, residual-vs-clarity
tradeoff, and a pre-registered choice of exact or tolerance constraint for Stage B.

### Stage B — Minimal training proof (only if Stage A is feasible)

Start from B0; optimize the full 32×45 unit (or the Stage A-chosen parameterization) with:

- far observation consistency (projection/penalty with the Stage A-frozen operator and
  exact/tolerance setting);
- mid attack objective on the 11 mid training frames (same frame sets/equalization as before,
  but the loss is allowed to change only inside the far-consistent set);
- optional light clarity pressure only after far-consistency is working; visual clarity is the
  primary gate;
- far victim safety evaluated, not assumed; hinge may be a secondary guard;
- no near gradient; holdout report-only.

Minimal arms (pre-registered, small):

1. observation-consistent full-unit refinement (exact or frozen tolerance);
2. same with no far hinge (to see whether observation consistency alone protects far);
3. same with far hinge as secondary guard;
4. controls: B0, H r060, R1a (old fine-only), C0 (unconstrained trainable-unit control).

If the minimal arm is positive on far observation + far victim + mid + visual clarity, then
expand clarity styles/scale tests. If it is negative, report what constraint/operator failed;
do not run a 10-arm scan first.

### Stage C — Only after a positive minimal proof

- expand clarity objective/style and mid strength within the observation-consistent set;
- test physical distance/PSF/print robustness (later stages);
- re-evaluate cross-model/base generalization.

---

## 5. Metrics and selection under the redesign

- **Far observation consistency**: relative residual between `O_far(T)` and `O_far(B0)` on the 12
  training far frames and both views; report per-frame/per-block residual, effective rank and
  nullspace dimension; plus a separate far victim summary (c03/mean/min).
- **Far victim safety**: existing far guard and far-preserved checks remain as validation.
- **Mid**: existing mid mean/c03/failing-frame criteria.
- **Overall / holdout**: existing definitions; holdout report-only.
- **Clarity**: visual review primary; clarity panel at full design grid (and 16×18/8×9 only if a
  hierarchy is used); no block-mean proxy as a gate.
- **Selection**: user visual clarity acceptance + far observation consistency + far victim safety
  + mid gain; holdout never selects. A checkpoint cannot pass on hinge protection alone if
  far observation is inconsistent.
- The old Route 1b thresholds and feasibility rules may be reused for attack reporting, but
  **observation consistency is a new required axis**, not an optional extra.

---

## 6. What is retained and what is retired

**Retained (infrastructure / evidence, not as scale-multiplex proof):**

- B0 r250 anchor; H r040/r060 and P r060 controls; old-logic evidence that far needs protection;
- D0/D1/D3 scale/distance facts (far lives at coarse scale; near content-free; mid board-dependent);
- faithful renderer, deployment geometry, `area4`, evaluator, five-seed CRN, readback tooling;
- Stage 1 Probe C actual-far observation operator and its tolerance formulation;
- Stage 0 negative result on post-hoc K-tone quantization (a warning, not a route).

**Retired / archived:**

- Route 1b as a test of scale multiplex: exact G0/G1 block-mean readback as the core mechanism;
- the Route 1b default packet/scan as target experiments (default closed; scan aborted);
- G0/G1 zero-mean parent constraint as a hard requirement for any future observation-consistent
  design (may be used as an optional parameterization only if justified);
- S6 / clear G0 initialization and the old route-specific scan arms;
- the assumption that “coarse=far, fine=mid” is a law rather than a hypothesis.

---

## 7. Immediate next actions

1. **Do not resume** the old Route 1b scan; treat remaining compute as available for Stage A.
2. Freeze this design after user confirmation of §3 choices (especially operator, target, and
   parameterization).
3. Implement Stage A operator audit first; no training until the nullspace/tolerance is known.
4. Only after Stage A go/no-go, implement the minimal Stage B training arm.

Open questions for the user are listed in §3. The author's recommended defaults are:
image-space camera operator as constraint + victim far response as validation; B0 far
observation target; full 32×45 unit with no forced block-mean constraint; current geometry for
Stage A; exact-vs-tolerance decided by the audit and then frozen; far hinge only as a secondary
guard.

---

## 8. Concrete constraint and optimization design (for discussion)

This section makes the route concrete enough to implement. All settings here are proposals;
the first forward-only audit (Stage A) is designed to measure which of them are feasible before
any training.

### 8.1 Variables and far observation operator

Let:

- `u` be the **32×45 design unit** (full resolution, 1440 values), in `[-0.5, 0.5]`;
- `u0 = B0` be the frozen anchor unit;
- `A_far` be a linear observation operator built from the actual deployment geometry:
  - training far frames `270–276, 281–285` (12 frames), left and right views;
  - per-frame board-to-frame homography from `prepare_deployment`;
  - 4×4 midpoint area sampling, matching the faithful renderer;
  - far destination pixels grouped into aligned `b × b` far-pixel blocks (`b` = 1, 2, or 4),
    only blocks whose sub-samples all map inside the usable board interior; fold the 4×4 board
    tiling back to the 32×45 unit;
  - one row per covered far block, so `A_far u` is the vector of far block averages.
- `g0 = A_far u0` be the target far observation of B0 (coarse result).

The operator is linear in `u`. The candidate's far observation is `g = A_far u`. The target is
to keep `g` equal to `g0` (exact) or within a pre-registered tolerance (approximate).

### 8.2 Constraint forms

**Exact observation consistency**

```text
A_far (u − u0) = 0
```

Let `Z` be an orthonormal basis of the nullspace of `A_far` (dimension `k = 1440 − rank(A_far)`).
Every exact feasible candidate is

```text
u = u0 + Z z
```

with `z ∈ R^k`. Optimize `z` directly; far observation is then invariant by construction (up to
floating-point error). If `k = 0`, exact consistency allows only `u = u0`; that is a decision
point for tolerance or a different observation resolution/geometry.

**Approximate observation consistency**

```text
RMS_far(u) = ||A_far (u − u0)||_2 / sqrt(M) <= ε
```

where `M` is the number of far block rows and `ε` is a value tolerance in unit units (or use a
relative form `||A_far (u−u0)||_2 <= ε_rel ||A_far u0||_2`). The tolerance must be fixed from the
Stage A audit and then frozen; no after-the-fact tuning.

Projection onto the tolerance set for a proposed candidate `v`:

```text
min_u ||u − v||_2^2   subject to   ||A_far (u − u0)||_2 <= ε sqrt(M)
```

This is an ellipsoid projection. With SVD `A_far = U S V^T`, it is solved by the ridge family
`d = V diag(1/(1+λσ²)) V^T (v−u0)` with `λ` chosen so the residual norm hits the target; if the
proposed `v` is already inside the set, no change. This is the full-space analogue of the
Stage 1 Probe C ridge projection. A box constraint `u ∈ [-0.5,0.5]` is handled by alternating
projection between the box and the far-consistency set (Dykstra / a few alternating projections),
or by a box penalty plus a final feasibility check.

**Operator resolution (to measure in Stage A)**

- `b = 1`: every far camera pixel block (strongest constraint; least freedom);
- `b = 2`: aligned 2×2 far-pixel blocks (matches Stage 1 Probe C; natural starting point);
- `b = 4`: coarser 4×4 far-pixel blocks (more freedom, weaker guarantee for victim response);
- optionally separate left/right views and/or per-frame worst-case residual.

Stage A reports rank/nullspace and forward victim response for each `b`; the operator is then
frozen for Stage B.

### 8.3 Stage B optimization objective

Recommended first Stage B formulation for a full 32×45 unit:

```text
minimize   L_mid(u; θ) + λ_clar L_clarity(u) + λ_vfar L_vfar(u)
subject to far-observation consistency (exact Z or tolerance ε)
           u ∈ [-0.5, 0.5]
```

where:

- `L_mid`: the same equalized mid attack loss used by H/P (11 mid training frames, one-unit-width
  period target); no far data loss; near report-only; holdout report-only.
- `L_clarity`: a clarity prior chosen for the user's visual target. Proposed options for
  discussion:
  1. **Full-resolution TV + binary entropy**: `λ_tv TV(u) + λ_ent H(u)` on the full 32×45 unit
     (or on a chosen design grid), without any block-mean parent constraint; calibrated small
     relative to the mid gradient, visual acceptance primary.
  2. **Soft palette prior**: a learnable 2- or 3-tone soft assignment penalty
     `mean(min_k ||u − c_k||^2)` (continuous, not hard K-tone; K=2 or 3; strict K=2 not required).
     This encourages clustered, high-contrast regions while allowing intermediate values.
  3. **Structured candidates projected into the feasible set**: start from deterministic clear
     patterns (stripes/blocks/checker-like) projected into the exact/tolerance far-consistent set,
     then optimize mid; visual review selects among candidates.
  - Stage A's forward test can compare these options before full training.
- `L_vfar`: optional secondary victim-far guard (one-sided hinge relative B0, or a two-sided
  far-response deviation). It is a guard, not the primary consistency mechanism; report image-space
  residual and far victim response separately.
- For exact nullspace, optimize `z` with `u = u0 + Z z`; for tolerance, after each optimizer
  update project onto the tolerance set and box (projected Adam or gradient projection).
- Start at `z = 0` (`u = u0`); one deterministic training run per arm; five evaluation seeds;
  optimizer/rounds to be fixed after Stage A (working default: Adam, constant lr, 30–60 rounds,
  checkpoints every 10; no search until the minimal arm works).

### 8.4 Stage A forward-only audit outputs

For each operator resolution `b ∈ {1,2,4}` and each candidate unit resolution (full 32×45,
lifted 16×18, lifted 8×9):

1. row count `M`, singular values, effective rank, nullspace dimension `k`, condition number;
2. exact/tolerance projection statistics for random and structured patterns (far residual,
   retained detail RMS, cosine to original);
3. forward victim evaluation (five seeds CRN): far c03/mean/min, far image residual, mid c03/mean,
   near, holdout;
4. clarity panel and contact sheets;
5. a go/no-go table: is there a non-trivial detail with far observation residual below target
   and far victim safety, and with better visual clarity than B0?

No training is run in Stage A. If exact nullspace is zero or produces no useful detail, the
tolerance option (or a coarser observation block / different geometry) is selected before Stage B.

### 8.5 Stage B minimal arms (after Stage A go)

Pre-register a small set, not a large scan:

1. **OC-exact** (if `k > 0`): exact far-observation nullspace parameterization, mid loss, no far
   hinge, no clarity loss — tests whether the nullspace alone can improve mid while far stays
   invariant.
2. **OC-tolerance**: tolerance projection (frozen ε), mid loss, no far hinge.
3. **OC + clarity**: OC-exact or OC-tolerance + chosen clarity prior; visual clarity gate.
4. **OC + far guard**: OC + secondary far victim hinge (or two-sided guard); tests whether
   victim response needs extra protection beyond image-space consistency.
5. Controls: B0, H r060, R1a (old fine-only), C0/unconstrained trainable unit (no far constraint).

Selection requires: far observation consistency within frozen setting + far victim safety + mid
gain + user visual clarity acceptance. Holdout never selects.

### 8.6 Decisions needed before Stage A/B implementation

1. **Operator**: image-space camera operator as constraint + victim far response as validation;
   or victim-response operator directly? (Recommended: image-space constraint + victim validation.)
2. **Target**: B0 far observation vs H r060 far observation? (Recommended: B0.)
3. **Unit resolution**: full 32×45 first; nested 8×9/16×18 only as an optimization or
   regularization choice later? (Recommended: full 32×45 first, no forced parent means.)
4. **Observation block**: test b=1,2,4 in Stage A and choose from data? (Recommended: yes; b=2 is
   the initial analogue of Stage 1 Probe C.)
5. **Exact vs tolerance**: Stage A rank audit first; if exact nullspace is trivial, use a frozen
   tolerance. Do not choose tolerance before seeing the rank/structure.
6. **Clarity prior**: TV+entropy vs soft palette vs structured candidates; visual acceptance is
   primary. (Recommended: test structured candidates and a mild full-resolution clarity prior in
   Stage A/B, compare visually.)
7. **Geometry/print base**: keep current 32×45 / 4×4 / B0 / area4 for Stage A and the minimal
   Stage B proof? (Recommended: yes, to isolate the mechanism; only revisit geometry/print size
   if observation consistency is infeasible.)
