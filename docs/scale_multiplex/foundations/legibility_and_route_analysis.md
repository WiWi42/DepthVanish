# High-legibility scale multiplex within the current line: route analysis and settings to freeze

**Status (2026-12-31, revision 2).** Design/strategy note; proposed routes and open settings, not
an implementation protocol. It records the user's clarified high-legibility target and compares
three routes **within the current scale-multiplex line**: 32×45 / N=4 / base r250 / G0 8×9 /
G1 16×18 / faithful `area4`. No route, metric, palette, regularizer or training setting is
decided here; no experiment is launched. **Protocol v1 now freezes the default settings
(including a bounded naive scan) in
[`../d2/legibility_stage0_route1_protocol.md`](../d2/legibility_stage0_route1_protocol.md)**;
this note remains the route rationale, and §7 records the pre-freeze discussion. It supplements
and qualifies the
[existence review](../00_scale_channel_existence_review.md): high legibility is a primary target,
not only a downstream Gate B prior. H r060, CAP81 and B1 are **not** legibility witnesses.

> **Revision note (same day).** The first draft of this note incorrectly treated the old
> `bandwidth` boards (CAP8×9 r230/r280, CAP16×18 r100/r120, 32×36 / N=5 / point-sampled) as
> candidate anchors and discussed switching geometry. That is **not** the plan: `bandwidth` is a
> **visual/conceptual reference only**, not an anchor source. The current scale-multiplex line
> stays on 32×45 / N=4 / `area4`; its far-effective anchors are B0 r250 and H r060.

**One-sentence position.** Within the current line, the far effect is real (B0/H far c03 1.0) and
H shows that a G0+G1 composite with a far hinge can add mid, but **the existing far-effective
anchors are not high-legibility**: B0's coarse layout is grey bars/blocks and H adds grainy G1
detail. The task is to choose between **Route 1: start from B0/H and reconstruct a clear,
clustered, high-contrast coarse + interior texture while protecting far**, and **Route 2:
enforce clarity constraints from the start and optimize far → far+mid under an envelope
schedule**, with Route 0 (attack-only optimization) as the upper bound/control.

---

## 1. Target definition and scope

### 1.1 Scope correction: `bandwidth` is a concept reference, not an anchor

- The user's `bandwidth` r100 patches illustrate what "high legibility" means visually: clear,
  spatially clustered纹路, high contrast, few grey transition zones, near-binary but not strict
  K=2.
- They are **not** candidates for the current scale-multiplex experiments and do not justify a
  geometry switch. The current line remains **32×45 / N=4 / r250 / G0 8×9 / G1 16×18 / `area4`**.
  Old `bandwidth` results are used only for conceptual calibration and as historical warnings
  about regularizers/binarization.
- The first draft's anchor table and geometry options based on CAP8×9/CAP16 are withdrawn.

### 1.2 What "high legibility" means here (2026-12-31)

The user's operational description is visual and structural:

1. **Spatial clustering/purity**: pixels of the same colour form large contiguous regions; black
   areas are black, white areas are white; black and white are not mixed into fine speckle.
2. **High contrast, few transitions**: strong contrast between regions and relatively few grey
   transition zones.
3. **Clear visible pattern**: the eye can see a clear纹路/motif, not just a noisy field.

Important qualifications from the user:

- **Strict K=2 is not required.** The `bandwidth` r100 patches are the visual reference; they are
  near-binary/clear, not literally two-valued.
- DepthVanish's **total variation (TV)** and **entropy** are **means** to maintain clarity and
  contrast, not an end in themselves. The end goal is a patch that keeps attack effectiveness
  across distances **while** maintaining texture clarity/contrast.
- This is **not** the same as "low-frequency energy" or "high G0 energy". CAP81 r300, B1 r300 and
  H r060 are low-HF/coarse by some proxies, but the user does not accept their visual clarity.
  `hf_share` and G0-energy were the wrong proxies and must not be used as the legibility gate.

### 1.3 Working proxies (to calibrate, not frozen)

No single scalar has been agreed. For discussion, a legibility panel should combine:

- **Spatial clustering**: fraction of horizontal/vertical neighbours with the same sign/colour;
  3×3 majority uniformity; connected-component sizes and counts of bright/dark regions.
- **Tonal purity**: fraction of pixels near the two (or few) colour clusters; midtone fraction
  such as `|u| < 0.15`; fraction of pixels in extreme clusters; contrast (`std`, range).
- **Pattern structure**: edge/boundary coherence, region size, absence of isolated speckle;
  visual review of the rendered board at deployment scale.
- **Pareto reporting**: keep legibility and attack readouts separate; do not merge them into one
  score before the user has reviewed the tradeoff.

Evaluation should be done at **three levels**: the G0 cell grid (8×9 coarse layout), the G1/G0
interior layer, and the full 32×45 board. A clean G1 over a grey, bar-like G0 can still fail the
user's test; conversely, a clear G0 with grainy G1 may fail at full-board scale.

Calibration references for the visual concept only: r100 patches (what the user accepts);
B0/H (current geometry, not accepted); hand-built interval boards (clustered/high contrast but
far/mid dead, a clarity-only negative control). Do **not** use old-geometry boards as anchors or
threshold sources; calibrate the current-line metric on current-line assets.

---

## 2. Current-line evidence

### 2.1 Distance/scale facts (applicable to the current line)

- The far effect lives at the **legal coarse scale, about 4–6 board px**; 5–6 starts to fall,
  8–9 is effectively dead, and 1-px detail-only far coverage is 0 (D0). At 15 m, a 4 board-px
  cell is only ~1.5 image px; the far carrier is at the camera-resolution edge.
- Near is **content-free**: envelope, detail and full boards all reach near coverage .83–1.00.
  A separate near stage is not a meaningful constraint.
- Far-trained boards transfer to mid/near; near-trained boards do not transfer to far. Different
  distance bands are **not independent channels**.
- Mid can be carried by coarse structure alone (D1 B1 far .88 / mid .60) or improved by a finer
  G1 layer (B0 mid .73 → H r060 mid .91). The fine layer is exactly the component that creates
  the legibility problem.

### 2.2 Current anchors: B0, H, P

From the current 32×45 / N=4 / `area4` old-logic experiment:

- **B0 r250** (G0 only): far c03 1.000 / mean .436 / min .312; mid c03 .727 / mean .341; overall
  c03 .897. It is far-effective and mid-decent, but its 8×9 coarse layout is grey bars/checker
  blocks with gradients — **not high-legibility**.
- **H r060** (B0 + G1 + far hinge): far c03 1.000 / mean .447 / min .325; mid c03 .909 / mean
  .483; overall c03 .966; holdout c03 1.000. It adds ~11% of variance in G1 2×2/2×3 detail
  (216 zero-mean DOF) on top of B0; **H is continuous-tone and grainy, not high-legibility**.
- **P r060** (G0 + G1, no far hinge): mid .909 / far c03 .917 / far min .277; far leaks, no
  feasible far-preserved checkpoint. It is the control demonstrating that the far hinge — not
  the G0 anchor alone — keeps far safe.
- H's hinge is active in 58/60 rounds / 121 of 720 frame-rounds; H r040 is 5/5-seed far-safe,
  H r060 4/5 (seed 2 frame 270 = .2969 vs B0 .2712). H/P/B0 are single-base, one deterministic
  run per arm, five *evaluation* seeds; no EOT/PSF, no G2, no physical or cross-model evidence.

**Consequence:** the current line has a far-effective coarse anchor (B0) and proof that G1 +
hinge can add mid (H), but **no anchor that satisfies the user's clarity criterion**. B0's G0
layout is the first thing to reconstruct; H's G1 is both the mid carrier and the main source of
visual grain.

### 2.3 What we borrow from `bandwidth` (concept only)

- In the old point-sampled runs, clear arch/grid-like纹路 and far/mid effectiveness **can coexist**
  (e.g. CAP16×18 s1 r100/r120; CLEAR phases occur near transitions). This supports the idea that
  clarity and attack need not be mutually exclusive.
- However, clarity was often transient, most clear checks were near-only, transitions were
  stochastic/late, and late checkpoints often became less clear. A clarity-aware objective or
  constraint is still needed.
- Old entropy/TV/binary pressure is a warning: strong entropy/STE binarization killed far/mid;
  success correlated with de-binarization; TV results were non-monotonic; raw α/γ weights were
  inert. Entropy can yield fragmented binary blobs rather than clear纹路.
- These observations are **conceptual/methodological**, not evidence about the current 32×45
  area4 geometry; they should not be used to select current anchors.

### 2.4 Geometry and evaluation status

- Current geometry: **32×45, N=4, G0 8×9 (4×5 cells), G1 16×18 (2×2/2×3), `area4`**.
- B0/H/P are evaluated under area4 clean forward; that is the base for current comparisons.
- `bandwidth` clear patterns are 32×36 / N=5 / point-sampled and are not current candidates.
- Physical far robustness is at the resolution edge: moderate PSF (σ≈.6 frame px) can preserve
  far coverage on a coarse N=4 board, while σ≈1 and the farthest frames are much harder.
  No current anchor has physical or cross-model validation.

---

## 3. Current anchors and their tradeoffs

| anchor | geometry | legibility status | far c03 / mean / min | mid c03 / mean | role |
|---|---|---|---|---|---|
| **B0 r250** | 32×45, G0 8×9, 4×5 cells | grey bars/checker; not clear | 1.000 / .436 / .312 | .727 / .341 | strongest far anchor; G0 layout must be reconstructed for clarity |
| **H r060** | 32×45, G0+G1 | coarse bars + fine grain; not clear | 1.000 / .447 / .325 | .909 / .483 | attack upper bound / G1-reference; not a clarity witness |
| **P r060** | 32×45, G0+G1, no hinge | grey bars + grain | .917 / .434 / .277 | .909 / .492 | far-leak control; no feasible far-preserved checkpoint |

**Central anchor problem (current line):** B0 gives far but its G0 is not clear; H gives mid but
its G1 is grainy; P shows G1 without far protection leaks far. Therefore any legibility route
must either:

1. reconstruct B0's coarse G0 layout (and G1) into clear/clustered/high-contrast structure while
   keeping/regaining the far response (Route 1b), or
2. optimize a clear coarse far layout from the constraints (Route 2a), then add mid.

Simply cleaning G1 while leaving B0's grey coarse layout unchanged (Route 1a) is far-safe but may
still fail the user's legibility test.

---

## 4. The three routes within the current line

### Route 0 — optimization only, no legibility objective

**Idea.** Optimize far/mid directly (D0/D1/D3, Stage 1, H/P); select checkpoints by attack
coverage.

**Strengths.** Best known attack numbers (H: far 1.0 / mid .91); already implemented; useful upper
bound and source of anchors.

**Limits.** Clarity is accidental; selected checkpoints are grainy/grey; H's mid gain depends on
G1 detail and far safety on a hinge; pure optimization cannot guarantee the user's legibility
target. It can still be used with legibility-aware checkpoint selection, but that is luck-
dependent.

**Role.** Keep as upper bound/control and anchor source; not the primary final route.

### Route 1 — start from the far-effective patch, reconstruct clarity, then improve mid

**Idea.** Start from B0 r250 (far effective) or H r060. Reconstruct the coarse G0 texture to be
clear, clustered and high contrast, and/or clean/construct the G1 interior under clarity
constraints; optimize mid while a far hinge protects the actual far response.

**Two sub-variants.**

- **1a (far-first, conservative).** Freeze B0's G0; add/clean G1 detail with clarity constraints;
  optimize mid with far hinge. Far risk is lowest, but the final coarse layout is inherited from
  B0 and likely remains grey/bar-like; useful as a far-safe clarity control, not expected to meet
  the full legibility bar.
- **1b (anchor-and-reconstruct; aligned with the user's Route 1).** Keep B0's far function/layout
  as the starting anchor, but allow **G0 cell values** (8×9) to be sharpened/reconstructed under
  clarity/clustering/high-contrast constraints, and optimize G1 mid under the same clarity
  constraints, with the far hinge. This is the direct interpretation of "从 far-effective patch
  出发，对粗纹理进行清晰、成片、高对比的构造，再提升 mid 并维持 far". It can change far, but the
  anchor + hinge gives a strong initial state; far risk is moderate and must be checked.

**Technical notes.**

- B0's G0 is cell-constant on 8×9 (4×5 px); pixel-level "inside-block" TV/entropy is vacuous. It
  must act on **G0 cell values** and/or **G1 subcells** (2×2/2×3); to add纹路 inside large blocks,
  one needs G1 or a re-thresholded cell pattern.
- Entropy can produce fragmented binary blobs (old ENT30) rather than clear纹路; TV can flatten or
  grey-out structure. A combined cell-level clarity constraint or a K-tone parameterization is
  more promising than blindly copying DepthVanish's α/γ.
- Far hinge and the actual-far term must stay; otherwise mid optimization can leak far (P).
- Controls: B0 (no mid), H/P (no clarity), and 1a vs 1b separate the costs of clarity, G1 and G0
  reconstruction.

**Feasibility/potential.** Highest near-term feasibility: far is anchored (B0 far 1.0), H/P
protocol/harness exists, and H gives mid headroom (.91). If 1b can make the G0 layout clear while
keeping far, it can produce a genuinely high-legibility, far-safe board; the main challenge is
that B0's coarse layout may not survive clarity reconstruction without losing far. If 1a/1b
cannot make G0 clear, Route 2a is needed.

### Route 2 — clarity constraints from the start, envelope/curriculum

**Idea.** Enforce clarity/clustering/high contrast during optimization for both far and mid,
following the envelope order: far first, then far+mid, then optionally near. No explicit
hand-built pattern; constraints and hierarchy define the search. Two versions:

- **2a (staged).** Optimize a clear coarse/far carrier first (G0 8×9, clarity constraint + far
  hinge), freeze/strongly anchor it, then unlock G1 mid under clarity constraints and far
  protection. This is effectively "Route 2 far stage + Route 1 mid stage".
- **2b (joint).** Optimize far and mid layers jointly under clarity constraints, with a
  far-dominant then all-frame schedule. Harder to debug.

**Strengths.** Can create what Route 1 lacks if B0's layout cannot be made clear: a clear
far-effective coarse layout optimized for clarity rather than inheriting B0's grey bars.
Aligns with non-independence of distance bands; highest ceiling for a truly clear, multi-distance
board.

**Risks.**

- **Regularizer vs attack transition.** Strong entropy/STE binary pressure killed far/mid in
  old tests; success correlates with de-binarization. Hard clarity from the first step may stop
  the optimizer from entering the far/mid basin.
- **Curriculum far forgetting.** D1 phase 2 dropped far (.62→.38, .50→0.00); D1b all-frame from
  round 1 (far .88 / mid .60) beat far-only→phase2; D3 found no clean objective winner. "far then
  far+mid" must use far hinge/all-frame protection/rollback, not naive phase 2.
- **Far scale window.** Clarity must be achieved at 4–6 board px; coarsening beyond that kills
  far. A clear far layout may not reach H-level coverage.
- **Near is not binding.** Near is content-free; do not spend a third stage on it.
- **Cost/search space.** More variables and a high chance of a long, low-signal search.

**Feasibility/potential.** Lower near-term feasibility than Route 1; highest theoretical ceiling
because it can generate a clearer far carrier. It is best used as **2a** (far-stage generator)
followed by Route 1, not as a large joint sweep.

### Hybrid recommendation: Route 1b first; Route 2a as far-anchor fallback

1. If B0's coarse layout can be reconstructed to clear/clustered/high-contrast **and** far stays
   safe under the hinge, Route 1b is sufficient; H/P provide mid/no-clarity controls.
2. If 1b cannot make G0 clear without losing far, use **Route 2a** to optimize a clear G0 far
   carrier (far-first, clarity constraint, far hinge), then freeze/strong-anchor it and use
   **Route 1** to add/regularize G1 mid.
3. Route 0 stays as the upper-bound/control arm throughout.

This split uses Route 2 only where it has comparative advantage (finding a clear far layout when
B0's layout cannot be reconstructed) and keeps Route 1's far-anchor advantage for the mid stage.

---

## 5. Comparison

| dimension | Route 0: optimization only | Route 1: B0/H anchor + clear rebuild | Route 2: constraints + envelope |
|---|---|---|---|
| starting point | B0 / H, no clarity term | B0 or H (current far patch) | clear G0 envelope / from scratch or B0 init |
| clarity control | none | high if G0 is reconstructed (1b); low if G0 frozen (1a) | high, but may block optimization |
| far risk | low (can protect) | low–medium (anchor + hinge) | medium–high |
| mid potential | high (H .91) | medium–high (G1 may be weakened by clarity) | medium–high (joint) |
| evidence | strong (H/P), D0–D3 | H/P, B0 G0, current-line protocol | indirect; negative entropy/STE evidence |
| cost | low (done) | medium | high |
| near-term feasibility | high (not final clarity) | **medium-high** | low–medium |
| final-goal ceiling | low alone | medium-high | **high if it works** |
| best role | upper bound/control | first legibility mainline; final mid stage | far-anchor generator; high-ceiling fallback |

---

## 6. Recommended decision order

1. **Stage 0 — current-line forward-only legibility audit (no training).**
   - Freeze a legibility panel and measure B0, H, P at G0, G1 and full-board levels. Confirm
     quantitatively which levels fail and how much grey/grain is in G0 vs G1.
   - Render/compose clear visual references: r100-style concept (not as candidates), B0/H/P
     (current), interval binary (clarity-only negative control).
   - Run forward-only clarity transformations on B0/H where possible: cell-level K=2/K=3
     quantization of B0's 8×9 cells; quantization/regularization of H's G0/G1; evaluate `area4`
     far/mid/near and clarity. This tests whether a clear version of the current far anchor can
     keep its attack before spending training.
   - Decide whether Route 1b can start from B0/H, or whether Route 2a is needed for the far anchor.
2. **Route 1b pilot (if B0/H can support it).** Anchor B0's far response/layout; reconstruct G0
   cell values and G1 under clarity constraints; optimize mid with the far hinge; compare
   against B0, H, P and a 1a (frozen G0) control. Do not change base/geometry.
3. **Route 2a (if Route 1b cannot supply a clear far anchor).** Far-only clear coarse (G0)
   optimization with far hinge and clarity constraint; then Route 1 mid. Avoid full 2b joint
   optimization and avoid a broad hyperparameter search until 2a produces a usable far carrier.
4. **Controls and gates.** B0/H/P and Route 0 remain controls; near is included in evaluation but
   not a separate stage; physical/cross-model evaluation follows only after a clear, area4-valid
   far/mid board exists.

Stopping signals: if B0/H clarity reconstruction loses far or mid under `area4`, or Route 1
regularization cannot make G0 clear, the strict clarity+attack target is in tension; then decide
whether to relax palette (K=3/near-binary) or try Route 2a rather than escalating sweeps.

---

## 7. Settings to discuss and freeze

These were the settings discussed before protocol v1; the defaults are now frozen in
[`../d2/legibility_stage0_route1_protocol.md`](../d2/legibility_stage0_route1_protocol.md).
The list is retained as the rationale; where it says a setting is open, protocol v1 supersedes it.

1. **Clarity metric and acceptance bar.** Which proxies (same-colour adjacency, connected
   components, midtone fraction, contrast, visual review) are primary? What numeric targets and
   how much grey/speckle is acceptable? Evaluate G0 (8×9 cell grid), G1/full board separately;
   use Pareto, not one score. Calibrate on current-line assets and the r100 visual concept, not
   by importing old-geometry thresholds. A possible starting target is around the accepted r100
   direction (e.g. same-colour adjacency ≥ .90, midtone `|u| < .15` ≤ ~.20, contrast std ≥ ~.28,
   plus visual review), but these are proposals to calibrate, not gates.
2. **Anchor.** B0 r250 (far 1.0, mid .73, coarser/cleaner G0) vs H r060 (far 1.0, mid .91,
   grainier G0+G1) vs both. Recommendation: B0 as Route 1 anchor, H as upper bound/G1 reference,
   P as far-leak control. Confirm whether H should also be a starting point.
3. **G0 policy: freeze vs reconstruct.** Is Route 1a (freeze B0 G0, clean G1 only) an acceptable
   fallback, or must the coarse G0 layout be reconstructed (1b)? Recommendation: 1b is the main
   route because B0's grey G0 is likely to fail the user's visual bar; 1a is a control.
4. **Palette and regularizer.** No strict K=2; is near-binary/K=3 acceptable? Start with
   cell-level K=2/K=3 quantization and/or mild TV at G0/G1; entropy is the higher-risk term and
   should be low/optional, not the first move. Which level is constrained (G0 cells, G1 subcells,
   full board)? Freeze a small number of strength options and an interpretation rule.
5. **Mid layer and energy budget.** Is G1 (2×2/2×3) allowed, and how much of total variance/fine
   energy may it carry? H's G1 is ~11% of variance and carries mid; should Route 1 cap G1 energy,
   require G1 clarity, or allow continuous low-energy G1? Is H-level mid required, or is a
   mid improvement over B0 enough at this stage?
6. **Order and far protection.** Confirm far → far+mid (near not a separate stage), with far hinge
   and all-frame/rollback protection. Is the coarse layer frozen during mid, strongly anchored,
   or co-adapted (1a vs 1b)? Is naive phase-2 allowed at all? (D1/D1b/D3 argue no.)
7. **Evaluation packet and scale.** Clean `area4`, per-distance far/mid/near, clarity panel at
   G0/G1/full, worst-frame/min margins, B0/H/P/interval controls, checkpoint-selection protocol.
   How many arms, seeds and rounds are allowed for the first pilot? Seed count should not be
   confused with physical robustness; cross-model and PSF/print remain downstream.
8. **Decision gates and scope.** What result would select Route 1b, switch to Route 2a, relax from
   strict clarity, or stop? Pre-register in advance: e.g. the B0/H anchor must retain acceptable
   far and clarity after forward-only clarity checks; Route 1 must preserve far and improve mid
   relative to B0; do not add new bases/hyperparameters in response to a failed arm.

---

## 8. Related documents

- Protocol v1: Stage 0 / default Route 1b / bounded naive sensitivity scan:
  [`../d2/legibility_stage0_route1_protocol.md`](../d2/legibility_stage0_route1_protocol.md).
- Stage 0 result (no clear K-tone candidate; S6 skipped):
  [`../d2/legibility_stage0_result.md`](../d2/legibility_stage0_result.md).
- Route 1b / scan exact settings and implementation map (implemented, not yet run):
  [`../d2/legibility_route1b_settings.md`](../d2/legibility_route1b_settings.md).
- Existence-gate logic (supplemented/qualified by this note):
  [`../00_scale_channel_existence_review.md`](../00_scale_channel_existence_review.md).
- Physical-deployment definition and DepthVanish priors:
  [`distance_robustness_and_depthvanish_priors.md`](distance_robustness_and_depthvanish_priors.md).
- Resolution edge/fragility and design:
  [`resolution_edge_and_fragility.md`](resolution_edge_and_fragility.md),
  [`video_attack_design.md`](video_attack_design.md).
- Completed current-line evidence:
  [`../history/D0_scale_frontier.md`](../history/D0_scale_frontier.md),
  [`../history/D1_legal_envelope.md`](../history/D1_legal_envelope.md),
  [`../history/D3_trajectory_objective.md`](../history/D3_trajectory_objective.md).
- Old-logic H/P and Stage 1:
  [`../d2/oldlogic_coarse_anchored_refinement.md`](../d2/oldlogic_coarse_anchored_refinement.md),
  [`../d2/D2_multiscale_decoupling.md`](../d2/D2_multiscale_decoupling.md),
  [`../d2/stage1/03f_probe_c_settings.md`](../d2/stage1/03f_probe_c_settings.md).
- Bandwidth context (visual/conceptual reference only) and old binary/TV evidence:
  [`../../background/bandwidth_cap_experiments.md`](../../background/bandwidth_cap_experiments.md),
  [`../../background/patch_scale_design.md`](../../background/patch_scale_design.md),
  [`../../background/far_range_experiments/08_project_roadmap.md`](../../background/far_range_experiments/08_project_roadmap.md).
- Decision log:
  [`../decisions/P2_decision_tree.md`](../decisions/P2_decision_tree.md).
