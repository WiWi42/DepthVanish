# High-legibility scale multiplex: route analysis and settings to freeze

**Status (2026-12-31).** Design/strategy note; proposed routes and open settings, not an
implementation protocol. It records the user's clarified high-legibility target, compares three
candidate routes, and lists the choices that must be discussed and frozen before a protocol or
run. No route, geometry, metric, palette or regularizer setting is decided here; no experiment is
launched. It supplements and qualifies the
[existence review](../00_scale_channel_existence_review.md): high legibility is a primary target,
not only a downstream Gate B prior. H r060, CAP81 and B1 are **not** legibility witnesses.

**One-sentence position.** The evidence supports a **legibility-constrained** scale-multiplex
route, not an attack-only route: far is carried by coarse 4–6 board-px structure; H shows a
coarse+fine composite can be far-safe and mid-effective but is grainy; the immediate task is to
choose between **anchoring a far patch and reconstructing clarity (Route 1)** and **enforcing
clarity during envelope/curriculum optimization (Route 2)**, while first testing the untested
bridge — coarse-cell/tone constraints under faithful `area4` on the existing clear-ish anchors.

---

## 1. Target definition

### 1.1 What "high legibility" means here (2026-12-31)

The user's operational description is visual and structural:

1. **Spatial clustering/purity**: pixels of the same colour form large contiguous regions; black
   areas are black, white areas are white; black and white are not mixed into fine speckle.
2. **High contrast, few transitions**: strong contrast between regions and relatively few grey
   transition zones.
3. **Clear visible pattern**: the eye can see a clear纹路/motif, not just a noisy field.

Important qualifications from the user:

- **Strict K=2 is not required.** The `bandwidth` patches around round 100 are the user's
  reference for acceptable legibility; those are near-binary/clear, not literally two-valued.
- DepthVanish's **total variation (TV)** and **entropy** are **means** to maintain clarity and
  contrast, not an end in themselves. The end goal is a patch that keeps attack effectiveness
  across distances **while** maintaining texture clarity/contrast.
- This is **not** the same as "low-frequency energy" or "high G0 energy". CAP81 r300, B1 r300 and
  H r060 are low-HF/coarse by some proxies, but the user does not accept their visual clarity.
  `hf_share` and G0-energy were the wrong proxies and must not be used as the legibility gate.

### 1.2 Working proxies (to calibrate, not frozen)

No single scalar has been agreed. For discussion, a legibility panel should combine:

- **Spatial clustering**: fraction of horizontal/vertical neighbours with the same sign/colour;
  3×3 majority uniformity; connected-component sizes and counts of bright/dark regions.
- **Tonal purity**: fraction of pixels near the two (or few) colour clusters; midtone fraction
  such as `|u| < 0.15`; fraction of pixels in extreme clusters; contrast (`std`, range).
- **Pattern structure**: edge/boundary coherence, region size, absence of isolated speckle;
  visual review of the rendered board at deployment scale.
- **Pareto reporting**: keep legibility and attack readouts separate; do not merge them into one
  score before the user has reviewed the tradeoff.

Calibration references:

- **Positive direction**: the user explicitly accepts the raw `bandwidth` patches around r100;
  `CAP16×18 s1 r100/r120` and `CAP8×9 s1 r230/r280` are candidate positives to confirm visually.
- **Negative (not accepted as legibility witnesses)**: CAP81 r300, B1 r300, H r060.
- **Negative control for clarity-only**: hand-built interval boards are clustered and high
  contrast but fail far/mid; clarity alone is not sufficient.

TV is not equivalent to clarity: CAP81 r300 has low TV but is visually grainy/bar-like, while
r100 grids have higher TV yet clearer纹路. Entropy is not equivalent to clustering: ENT30 reaches
98% near-binary but is fragmented (see §2.3).

In all cases, measure clarity at **both** the coarse/envelope level and the full board. A clean
G1 layer over a grey, bar-like G0 can still fail the user's test.

---

## 2. What the experiments already fix

### 2.1 Distance/scale facts

- The far effect lives at the **legal coarse scale, about 4–6 board px**; 5–6 starts to fall,
  8–9 is effectively dead, and 1-px detail-only far coverage is 0 (D0). At 15 m, a 4 board-px
  cell is only ~1.5 image px; the far carrier is at the camera-resolution edge.
- Near is **content-free**: envelope, detail and full boards all reach near coverage .83–1.00.
  A separate near stage is not a meaningful constraint.
- Far-trained boards transfer to mid/near; near-trained boards do not transfer to far. Different
  distance bands are **not independent channels**.
- Mid can be carried by coarse structure alone (CAP81 mid .87; B1 far .88 / mid .60) or improved
  by adding a finer G1 layer (B0 mid .73 → H r060 mid .91). The fine layer is exactly the
  component that creates the legibility problem.

### 2.2 Route 0 evidence (optimization only)

- H r060 is a strong digital attack point: far c03 1.000, far mean/min .447/.325, mid c03 .909,
  mid mean +.142, overall c03 .966, holdout 1.000; P is the far-leaking no-hinge control.
- H is continuous-tone and grainy; its mid gain comes from G1 2×2/2×3 detail (G1 is ~11% of
  variance), and far safety depends on the one-sided far hinge (active 58/60 rounds).
- The old `bandwidth` runs show that pure optimization can pass through clear纹路 phases: all four
  runs that eventually enter far/mid have a visually clear arch/grid-like checkpoint near their
  transition (CAP16×18 s1 r100/r120; CAP16×18 s0 r230; CAP8×9 s1 r230; FULL s1 r280). However:
  - most clear r100 boards are near-only; at r100 only CAP16×18 s1 has real far/mid;
  - onset is seed-dependent (r80 for CAP16×18 s1, r220–240 for the other transitioned runs);
  - late checkpoints often simplify into less clear bar/gradient layouts;
  - the bandwidth numbers are point-sampled, not faithful `area4`.
- Route 0 therefore supplies an attack upper bound, controls, and anchors, but does not by itself
  target the user's clarity requirement.

### 2.3 What entropy/TV/binary pressure did (old 32×36 geometry)

These are older point-sampled results; they are not a direct test of current 32×45/`area4`, but
they are the strongest warning against assuming a regularizer will preserve the attack:

- The configured α/γ weights contributed only ~0.003% of the board gradient (effectively inert);
  a target-gradient-share sweep was needed.
- Baseline mean .447; `TV01` .055; `TV10` .469; `ENT01` .054; `ENT10` .070; `ENT30` .040.
  `ENT10/ENT30` reached 84%/98% near-{0,1} but the attack was dead. Successful runs **de-binarize**
  (contrast falls as suppression rises).
- Straight-through binary boards: far .048 vs continuous .304; mid .040 vs .443; all-37 .120 vs
  .447. The conclusion was that an effective binary board did not exist at `u_px` 13–45 on that
  geometry.
- Hand-built interval boards (24 single + 16 nested), which are clean clustered black/white,
  produced far coverage 0 and mid ≤ .07; nested binary layers also failed far/mid.
- Contrapositive evidence: quantizing trained boards to 2–3 tones kept about half the effect;
  halving contrast kept ~92%. So moderate tone/contrast reduction is not automatically fatal;
  strict purity is the risky end.

### 2.4 The clear-transition evidence in `bandwidth`

Under point-sampled forward, clear纹路 and far/mid effectiveness did coexist in the transition
region. Representative checkpoints (far 16 frames / mid 15 / near 6; c03 = coverage@0.3):

| checkpoint | visual form | spatial clustering | midtone | contrast | far c03 / mean / min | mid c03 / mean |
|---|---|---:|---:|---:|---:|---:|
| CAP16×18 s1 r100 | arch/grid纹路 | .905 | .184 | .336 | .56 / .29 / .11 | .80 / .38 |
| CAP16×18 s1 r120 | bright grid+lines | .916 | .191 | .301 | .69 / .31 / .11 | .93 / .46 |
| CAP8×9 s1 r230 | coarse grid | .961 | .097 | .338 | .50 / .30 / .01 | .60 / .29 |
| CAP8×9 s1 r280 | clustered bars/blocks | .966 | .069 | .284 | .75 / .31 / .04 | .80 / .34 |
| FULL s1 r280 | arch grid+fine texture | .834 | .149 | .322 | .62 / .33 / .15 | .93 / .37 |

Spatial clustering = fraction of horizontal/vertical neighbours with the same sign; midtone =
fraction `|u| < .15`. All values are DeepPruner, point-sampled, clean.

Key readings:

- These boards are **clearer than H/CAP81/B1**, and some already have far/mid; CAP8×9 r230/r280 are
  especially relevant because they are coarse 4×4 clusters, not 2-px speckle.
- None is pure K=2: r280 still has a dark-grey band, r100/r120 have ~18–19% midtone and fine
  edges. They are near-binary/clear, not strictly two-cluster.
- **Forward caveat**: D0 showed that full-resolution boards (EQDP/FULL1) lose far effect under
  faithful `area4` (far mean −15–25%; farthest frames fall to .03–.11), while leaf-capped CAP81
  (4×4) reproduces its point-sampled far. CAP8×9 r230/r280 is therefore the most promising clear
  anchor for `area4`; CAP16×18 (2 px cells) and FULL must be rechecked and may lose far.
- No accepted clear checkpoint has yet been evaluated under `area4`, physical blur/print, or
  cross-model.

### 2.5 Geometry and setup gaps

- Current D2/old-logic geometry is **32×45, N=4, G0 8×9, G1 16×18, area4** (B0/H/P).
- The clear bandwidth anchors are **32×36, N=5, leaf 8×9 (4×4 cells), point-sampled**; CAP16×18
  uses 2×2 cells. D0's `area4` sanity was done for CAP81 r300 (32×36, 4×4) and held; CAP16/FULL
  were not.
- The two geometries cannot be mixed as if identical. A route must state whether it works on the
  current 32×45/N=4 target, or whether the 32×36/N=5 clear anchors are the intended starting
  geometry; `area4` re-evaluation comes before either choice is treated as real.
- Physical far robustness is at the resolution edge: moderate PSF (σ≈.6 frame px) can preserve
  far coverage on a coarse N=4 board, while σ≈1 and the farthest frames are much harder. No
  clear anchor has physical validation; cross-model transfer is untested (only DeepPruner so far).

---

## 3. Candidate anchors and their tradeoffs

| anchor | geometry | legibility status | far / mid | role |
|---|---|---|---|---|
| **B0 r250** | 32×45, G0 4×5 | grey bars/blocks; not clear | 1.00 / .73 (area4) | strongest far anchor; not a legibility witness |
| **H r060** | 32×45, G0+G1 | coarse bars + fine grain; not clear | 1.00 / .91 (area4) | attack upper bound / mechanism control |
| **CAP8×9 s1 r230** | 32×36, N=5, 4×4 | clear coarse grid; clustering .961, midtone .097 | .50 / .60 (point) | best clear coarse anchor; far only moderate |
| **CAP8×9 s1 r280** | 32×36, N=5, 4×4 | clustered/high contrast; .966, .069; still grey bands | .75 / .80 (point) | closest clear + far/mid success; candidate to quantize |
| **CAP16×18 s1 r120** | 32×36, 2×2 | clear arch/grid; .916, .191 | .69 / .93 (point) | clear纹路 candidate; 2-px/`area4` risk |
| **CAP16×18 s1 r100** | 32×36, 2×2 | user's r100 reference; .905, .184 | .56 / .80 (point) | clarity reference; far/mid moderate |

**Central anchor problem:** no existing board is simultaneously H-level far (c03 ~1.0) and
accepted clear. B0/H give far but not clarity; CAP8×9 r230/r280 give clarity/clustering but far
.50–.75 (point-sampled, `area4` unverified) and are in the older geometry. This tradeoff is the
main reason not to assume Route 1 can reach the final target without either (a) allowing the
coarse layout itself to be sharpened/reconstructed, or (b) using Route 2 to generate a clearer
far carrier.

---

## 4. The three routes

### Route 0 — optimization only, no legibility objective

**Idea.** Optimize far/mid directly (D0/D1/D3, Stage 1, H/P); select checkpoints by attack
coverage.

**Strengths.** Best known attack numbers (H); simple; already implemented; useful upper bound
and source of anchors.

**Limits.** Clarity is accidental; the final/selected checkpoints tend to be grainy, grey or
bar-like; H's mid gain depends on G1 detail and its far safety on a hinge; pure optimization
cannot guarantee the user's legibility target. It can still be used with legibility-aware
checkpoint selection, but that is luck-dependent.

**Role.** Keep as upper bound/control and anchor source; not the primary final route.

### Route 1 — far anchor + clear reconstruction + mid refinement

**Idea.** Start from an existing far-effective patch. Preserve/regularize its coarse layout to
be clear, clustered and high contrast (cell-level K-tone / TV / entropy), then optimize mid under
that clarity constraint while a far hinge protects the actual far response.

**Two sub-variants.**

- **1a (far-first, conservative).** Freeze the far-effective G0; add/clean G1 or subcell detail
  with clarity constraints; optimize mid with far hinge. Far risk is lowest, but the final coarse
  layout is inherited from the anchor. If the anchor's G0 is grey/bars, clarity may remain
  unsatisfactory.
- **1b (clarity-first).** Treat the anchor's layout as initialization/prior but allow the coarse
  cell values/levels to be sharpened/reconstructed under clarity constraints; protect far with a
  hinge and checkpoints. This can improve coarse clarity but may change far; far risk is moderate.

**Technical notes.**

- In a 4×4 or 4×5 cell-constant board, pixel-level "inside-block" TV/entropy is vacuous; it must
  act on **cell values / G1 subcells**. To add纹路 inside large blocks, one needs a finer level
  (e.g., H's G1 2×2/2×3) or a re-thresholded cell pattern.
- Entropy can produce fragmented binary blobs (ENT30) rather than clear纹路; TV can flatten or
  grey-out structure. A combined, cell-level clarity constraint or a K-tone parameterization is
  better than blindly copying DepthVanish's α/γ.
- Far hinge and the far-response term must stay; otherwise mid optimization can leak far (P).
- At least two controls are needed: no-clarity (Route 0/H/P) and no-mid (anchor itself), so the
  cost of clarity and benefit of mid are separately visible.

**Feasibility/potential.** Highest near-term feasibility among the legibility routes because
far is anchored and the harness exists. If CAP8×9 r230/r280 survive `area4` and K=2/K=3
quantization, Route 1 can start from a real clear anchor. Its final ceiling is limited by the
anchor's coarse clarity/far tradeoff; it may deliver a clear, far-safe, moderately improved mid
board, but may not reach H-level far+mid without sharpening G0 (1b) or re-optimizing the coarse
layout (Route 2).

### Route 2 — clarity constraints from the start, envelope/curriculum

**Idea.** Enforce clarity/clustering/high contrast during optimization for both far and mid,
following the envelope order: far first, then far+mid, then optionally near. No explicit
hand-built pattern; constraints and hierarchy define the search. Two versions:

- **2a (staged).** Optimize a clear coarse/far carrier first; freeze or strongly anchor it; then
  unlock a mid layer under clarity constraints and far protection. This is effectively "Route 2
  far stage + Route 1 mid stage".
- **2b (joint).** Optimize far and mid layers jointly under clarity constraints, with a
  far-dominant then all-frame schedule. Harder to debug.

**Strengths.** Can create what Route 1 lacks: a clear far-effective coarse layout optimized for
clarity instead of inheriting B0/CAP81's grey bars. Aligns with non-independence of distance
bands; highest ceiling for a truly clear, multi-distance board.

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

### Hybrid recommendation: Route 2a far + Route 1 mid

1. If an existing clear coarse anchor (CAP8×9 r230/r280 in its native geometry, after `area4` and
   K=2/K=3 screening) already meets the clarity far anchor requirements, skip Route 2 and start
   Route 1.
2. If no existing anchor is both clear enough and far-effective enough, use **Route 2a** to
   optimize a clear coarse far carrier (far-first, far hinge), then freeze it and use **Route 1**
   to add/regularize mid.
3. Route 0 stays as the upper-bound/control arm throughout.

This split uses Route 2 only where it has comparative advantage (finding a clear far layout) and
keeps Route 1's far-safety advantage for the mid stage.

---

## 5. Comparison

| dimension | Route 0: optimization only | Route 1: far anchor + clear rebuild | Route 2: constraints + envelope |
|---|---|---|---|
| starting point | any base / far-only | existing far-effective patch | coarse envelope / from scratch |
| clarity control | none | high, but anchor-limited | high, but may block optimization |
| far risk | low (can protect) | low–medium (freeze + hinge) | medium–high |
| mid potential | high (H .91) | medium–high (G1 may be weakened) | medium–high (joint) |
| evidence | strong (H/P), clear bandwidth phases | H/P, CAP8×9 clustering, TV10, quantization | indirect; negative entropy/STE evidence |
| cost | low (done) | medium | high |
| near-term feasibility | high (not final clarity) | **medium-high** | low–medium |
| final-goal ceiling | low alone | medium-high | **high if it works** |
| best role | upper bound/control/anchors | first legibility pilot; final mid stage | far-anchor generator; high-ceiling fallback |

---

## 6. Recommended decision order

1. **Stage 0 — forward-only legibility/`area4` audit (no training).**
   - Freeze a legibility panel and calibrate it on the user-accepted r100 direction and candidate
     positives (r100/r120/CAP8×9 r230), CAP81/B1/H (negative), interval binary
     (clarity-pass/attack-fail).
   - Re-evaluate the clear anchors under faithful `area4`; choose the geometry (see §7).
   - Quantize coarse anchors (CAP8×9 r230/r280, optionally B0) to K=2/K=3 at cell level and
     evaluate far/mid/near and clarity.
   - If an anchor survives with acceptable clarity and far, it becomes the Route 1 starting point.
2. **Route 1 pilot (if Stage 0 gives an anchor).** Freeze/strongly anchor the coarse far
   carrier; add clarity-constrained G1/cell refinement; optimize mid with the far hinge; compare
   against H/P/B0 and the anchor itself. Start with 1a; allow 1b only if the coarse layout itself
   fails the clarity bar.
3. **Route 2a (if Stage 0/Route 1 cannot supply a clear far anchor).** Far-only clear coarse
   optimization with far hinge and clarity constraint, then Route 1 mid. Avoid full 2b joint
   optimization and avoid a broad hyperparameter search until 2a produces a usable far carrier.
4. **Controls and gates.** H/P/B0 and Route 0 remain controls; near is included in evaluation but
   not a separate stage; physical/cross-model evaluation follows only after a clear, area4-valid
   far/mid board exists.

Stopping signals: if coarse K=2/K=3/regularized anchors lose far/mid under `area4`, or Route 1
regularization loses mid, the strict clarity+attack target is in tension; then decide whether to
relax palette (K=3/near-binary), change geometry/print/range, or try Route 2a rather than
escalating sweeps.

---

## 7. Settings to discuss and freeze

These are intentionally **not decided**. They should be settled before writing a protocol:

1. **Geometry / representation.** Current target is 32×45/N=4/G0 8×9/G1 16×18/`area4`; the clear
   anchors are 32×36/N=5/4×4/point-sampled (CAP8×9 r230/r280) or 2×2 (CAP16). Options:
   (a) stay on 32×45/N=4 and use Route 2a to make a clear anchor; (b) screen CAP8×9 r230/r280 in
   their native geometry under `area4`, and only then decide whether to switch; (c) compare both
   in a small forward-only screen. Do not mix geometries in one claim.
2. **Legibility metric and acceptance bar.** Which proxies (same-colour adjacency, connected
   components, midtone fraction, contrast, visual review) are primary? What are the numeric
   screening targets, and how much grey/speckle is acceptable? Evaluate coarse level and full
   board separately; use Pareto, not a single score. A starting calibration target could be
   around the accepted r100/CAP8×9 r230 regime (e.g. same-colour adjacency ≥ .90, midtone
   fraction ≤ ~.20, contrast std ≥ ~.28, plus visual review), but these numbers are proposals to
   calibrate, not gates.
3. **Anchor and palette.** Which anchor(s) start Route 1: B0/H (far-strong, not clear), CAP8×9
   r230/r280 (clear-ish, far moderate), or both? Which palette: continuous + clarity regularizer,
   soft K-tone, or hard cell-level K=2/K=3? Is K=3 / near-binary acceptable? Recommendation for
   the first test: forward-only K=2/K=3 cell-level quantization of CAP8×9 r230/r280, plus a
   continuous control; do not start with a full K sweep.
4. **Entropy/TV definitions and strengths.** At which level (cell grid, G1, full board) are they
   applied? What is the normalization (raw α/γ were inert; target loss/gradient share was used
   before)? Entropy is the higher-risk term for far/mid; TV moderate may help coherence. Freeze a
   small number of strength options and an interpretation rule before running.
5. **Mid layer and energy budget.** Is G1 (2×2/2×3) allowed, and how much of total variance/fine
   energy may it carry? H's G1 is ~11% of variance and carries mid; should Route 1 cap G1 energy,
   require G1 clarity, or allow a continuous low-energy G1? Is mid gain relative to anchor/H/P
   the endpoint?
6. **Order and far protection.** Confirm far → far+mid (near not a separate stage), with far
   hinge and all-frame/rollback protection. Is the coarse layer frozen during mid, strongly
   anchored, or co-adapted (1a vs 1b)? Is naive phase-2 allowed at all? (D1/D1b/D3 argue no.)
7. **Evaluation packet and scale.** Clean `area4`, per-distance far/mid/near, clarity panel,
   worst-frame/min margins, H/P/B0/interval controls, checkpoint selection protocol. How many
   arms, seeds and rounds are allowed for the first pilot? Seed count should not be confused with
   physical robustness; cross-model and PSF/print remain downstream.
8. **Decision gates and scope.** What result would select Route 1, switch to Route 2a, relax from
   strict clarity, or stop? Pre-register in advance: e.g. coarse anchor must retain acceptable
   far and clarity after `area4`/K-tone; Route 1 must preserve far and improve mid relative to
   anchor; do not add new bases/hyperparameters in response to a failed arm.

---

## 8. Related documents

- Existence-gate logic (supplemented/qualified by this note):
  [`../00_scale_channel_existence_review.md`](../00_scale_channel_existence_review.md).
- Physical-deployment definition and DepthVanish priors:
  [`distance_robustness_and_depthvanish_priors.md`](distance_robustness_and_depthvanish_priors.md).
- Resolution edge/fragility and design:
  [`resolution_edge_and_fragility.md`](resolution_edge_and_fragility.md),
  [`video_attack_design.md`](video_attack_design.md).
- Completed evidence:
  [`../history/D0_scale_frontier.md`](../history/D0_scale_frontier.md),
  [`../history/D1_legal_envelope.md`](../history/D1_legal_envelope.md),
  [`../history/D3_trajectory_objective.md`](../history/D3_trajectory_objective.md).
- Old-logic H/P and Stage 1:
  [`../d2/oldlogic_coarse_anchored_refinement.md`](../d2/oldlogic_coarse_anchored_refinement.md),
  [`../d2/D2_multiscale_decoupling.md`](../d2/D2_multiscale_decoupling.md),
  [`../d2/stage1/03f_probe_c_settings.md`](../d2/stage1/03f_probe_c_settings.md).
- Bandwidth context and old binary/TV evidence:
  [`../../background/bandwidth_cap_experiments.md`](../../background/bandwidth_cap_experiments.md),
  [`../../background/patch_scale_design.md`](../../background/patch_scale_design.md),
  [`../../background/far_range_experiments/08_project_roadmap.md`](../../background/far_range_experiments/08_project_roadmap.md).
- Decision log:
  [`../decisions/P2_decision_tree.md`](../decisions/P2_decision_tree.md).
