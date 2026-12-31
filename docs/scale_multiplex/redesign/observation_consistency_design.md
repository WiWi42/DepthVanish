# Scale multiplex redesign — observation-consistency route (draft for confirmation)

**Status (2026-12-31).** Draft design, **not frozen** and not implemented. It follows the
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
