# Scale-multiplex existence review (v2): from a candidate witness to mechanism and distance-robust realization

**Status (2026-12-30, revision 2).** Active existence-gate document. **Stage 1.5 is on hold.**
This revision supersedes the pre-old-logic v1 (retained in git history) after (i) the old-logic
H/P experiment and (ii) the clarification that physical deployment means distance robustness
with DepthVanish prior intent. It records logic, not an implementation protocol; the core
packet in §6 is to be frozen separately before any run.

**One-sentence position.** The old-logic H/P probe now supplies a far-safe, mid-effective
coarse+fine **witness** (H r060; P is its far-leaking control), so existence is no longer a blank
search. The remaining question is **(A) whether that success is genuinely scale-compositional
rather than constrained fine-tuning**, and **(B) whether it can be realized as a distance-robust,
DepthVanish-prior-compatible temporal texture rather than only as a continuous-tone clean-digital
point**.

> **Legibility update (2026-12-31). This qualifies the witness and Gate B framing of revision 2.**
> The user clarified "high legibility" as clear, spatially clustered, high-contrast visible纹路
> with few grey transition zones — `bandwidth` r100-style near-binary textures, not strict K=2;
> entropy/TV are means, not the requirement. High legibility is a **primary target**, not only a
> downstream Gate B prior. H r060, CAP81 and B1 are **not legibility witnesses**; the route
> analysis (optimization-only vs far-anchor + clarity rebuild vs clarity-constrained
> envelope/curriculum) and the settings that must be frozen are in
> [`foundations/legibility_and_route_analysis.md`](foundations/legibility_and_route_analysis.md).
> It stays within the current **32×45 / N=4 / r250 / G0+G1 / area4** scale-multiplex line;
> `bandwidth` r100 is a visual reference only, not an anchor source or geometry switch.
> Protocol v1 freezes the default Stage 0 / Route 1b / naive-scan settings in
> [`d2/legibility_stage0_route1_protocol.md`](d2/legibility_stage0_route1_protocol.md); no
> experiment has been run yet.
> Gate A's mechanism question remains relevant for whichever witness is selected, but the witness
> choice and Gate B definition are to be re-scoped after those settings are agreed. No new
> experiment has been launched; **Stage 1.5 remains on hold**.

---

## 1. What changed in revision 2

| new input | what it adds | what it does not add |
|---|---|---|
| **Old-logic H/P** | A concrete far-safe/mid-effective composite: fixed G0 + optimized G1 + one-sided far hinge (H r060 far c03 1.000, mid c03 .909, mid mean +.142, overall c03 .966). P gives a far-leaking control (far c03 .917, min .277) with the same mid gain. | Not proof of scale-channel composition, not a base-general result, not a physical/distance-robustness result. |
| **Hinge activity / G1 far cross-talk** | Far losses in P are on the same hard far frames that H's hinge protects (270–273); hinge active 58/60 rounds. G1 is not far-invisible; G0 and G1 are coupled. | Not a clean separation of far/mid channels; not automatic far safety from the G0 anchor alone. |
| **Physical-deployment clarification** | "Physical deployment" here primarily means **distance robustness** across the trajectory; DepthVanish naive priors (black/white, sparse, high distinguishability) are design heuristics to carry into temporal candidates. | H r060 is continuous-tone and clean-area4; it is not evidence of distance robustness or a deployable binary/sparse texture. |

Consequences for this review:

1. **H is an input/witness, not the verdict.** The old-logic branch is completed and archived at
   user direction; H/P/B0 are now reused as **forward-only stimuli** for the revised existence
   test, not retrained.
2. **The existence target now has two parts:** scale-composition mechanism (Gate A) and
   distance-robust realization under the DepthVanish priors (Gate B). Both are needed before
   calling a scale-multiplex success deployable.
3. **Stage 1.5 and downstream stages remain on hold.** Neither H nor this review reopens them.

---

## 2. New evidence: what H/P and the physical clarification establish

### 2.1 Old-logic H/P/B0

From the formal five-seed CRN report
(`results/temporal/scale_multiplex/D2/oldlogic/report/`):

| arm | far c03 / mean / min | mid c03 / mean | overall c03 / mean | holdout c03 |
|---|---|---|---|---|
| B0 (r250 G0 only) | 1.000 / .4359 / .3121 | .7273 / .3405 | .8966 / .4377 | .750 |
| P (G0+G1, no far term) | .9167 / .4338 / .2770 | .9091 / .4915 | .9310 / .4993 | 1.000 |
| H r060 (G0+G1 + far hinge) | **1.000 / .4471 / .3247** | **.9091 / .4829** | **.9655 / .4992** | **1.000** |

Key readings:

- Both P and H improve mid substantially (B0 8/11 → 10/11; mid mean +.151/+.142), and P's mid
  mean is slightly higher; **the mid gain is not created by the hinge**.
- P leaks far; H preserves/improves far. **The hinge's role is far compatibility**, not the
  source of the mid gain.
- H's hinge is active in **58/60 rounds**, on **121/720 frame-rounds** (16.8%), with activity on
  frames 270 (10), 271 (51), 272 (27), 273 (26), 275 (4), 281 (3); P's far losses concentrate on
  the same hard frames (271 −.038, 273 −.050, 272 −.020, 270 −.009). G1 detail has real far
  cross-talk; the hinge protects it.
- H r040 is a conservative companion: all **5/5** evaluation seeds have far c03 1.000 (far min
  ≥ .3011), while H r060 has 4/5 (seed 2 frame 270 = .2969, still better than B0's .2712). H
  r060 is the pre-registered mean-selected primary; do not silently swap it.
- H r060 is **continuous-tone**, single-base (r250), one deterministic optimization run per arm,
  five **evaluation** seeds, no G2, and clean-area4 only. `c03` denotes coverage@0.3. These are
  **clean-digital distance profiles** (far/mid/near), not physical distance-robustness results.

### 2.2 Physical deployment = distance robustness

The user's clarification is recorded in
[`foundations/distance_robustness_and_depthvanish_priors.md`](foundations/distance_robustness_and_depthvanish_priors.md):

- "Physical deployment effect" primarily means **distance robustness of the texture** — one
  printed texture stays effective across the trajectory, not just at one clean digital or
  print-capture point. PSF, print tone, illumination and capture are measurement channels, not
  the definition.
- The DepthVanish naive principles — **black/white (binary), sparse texture, high
  distinguishability** — were the user's original heuristic for physical deployment and should
  be considered for temporal candidates. They are **priors/hypotheses**, not established laws:
  earlier binary/entropy/TV attempts on the 32×36 geometry lost the mid effect, so they must be
  tested with scale legality, not imposed blindly.
- H r060 is not a compliant physical candidate: it is continuous-tone, not forced binary or
  sparse, and evaluated under clean area4. It gives a **clean-digital distance profile**, not
  evidence that a prior-compatible printed texture would retain the effect across distance. Its
  value is the **digital multiplex-feasibility** signal.

### 2.3 Earlier D0/D1 evidence that still constrains the question

The pre-old-logic evidence base still bounds what a new witness can mean. From D0's area4
training-frame coverage@0.3 on the native 32×36 boards:

| board | detail-only far | envelope far | detail-only mid | envelope mid | full mid |
|---|---:|---:|---:|---:|---:|
| EQDP | .000 | .312 | .067 | .267 | 1.000 |
| FULL1 | .000 | .438 | .000 | .467 | .933 |
| CAP81 | .000 | .562 | .200 | .867 | .867 |
| FAR1 | .000 | .500 | .067 | .667 | .600 |

Reading:

1. **The far channel is coarse.** Detail-only far coverage is zero on all four boards; the
   envelope carries far, and the far frontier collapses above ~5 board px (4 board px is the
   tested legal boundary).
2. **Fine detail alone is not a mid channel.** Detail-only mid coverage is .000–.200.
3. **Single-scale can carry both far and mid.** CAP81's envelope mid .867 equals its full mid
   while retaining far .562; FAR1's envelope mid .667 exceeds its full .600. H_single remains a
   live possibility.
4. **Mid can be a coarse–fine interaction.** For EQDP/FULL1, envelope mid is .267/.467 and
   detail-only mid is near zero, yet full mid is 1.000/.933. This is an H_syn signal.
5. **Near is content-free** (all conditions .83–1.00 coverage in D0). The core question is far
   versus mid and their scale composition, not a three-band stack.

**Geometry caveat.** These D0 boards are 32×36 (4×5 tiles), whereas H/P/B0 are 32×45
(G0 8×9, G1 16×18) and B1 is 32×45 (G0 8×9, single-scale coarse). D0/D1 establish the scale
physics and source behavior; they do not directly supply 32×45 band units. CAP81/EQDP/FULL1
enter a 32×45 test only through the Stage 1 resampling/readback convention (or are reported
separately), and the native D0 boards have no D2 G2 hierarchy.

### 2.4 What is settled vs open

**Settled enough to change the question:**

- A far-safe, mid-effective coarse+fine composite exists on r250 under a far-response hinge (H),
  and the parent-only control fails far (P). This side-provides a **multiplex success
  possibility**.
- G1 detail has far cross-talk and the hinge is doing real protective work; far and mid are not
  cleanly independent in this construction.

**Still open (the revised existence question):**

- Is the H effect genuinely **scale-compositional** (H_ind/H_syn), or is it constrained
  fine-tuning / single-scale sufficiency (H_single) that would also be captured by a single
  composite or a free fine-level control?
- Can the composition be realized as a **distance-robust**, binary/sparse/high-distinguishability
  temporal texture (subject to P0's `c*`/K and P1's physical distance sweep), or only as a
  continuous-tone clean-digital board?
- How much is base-specific (r250), hinge-specific, G1-specific, and geometry-specific
  (32×45 vs 32×36)?

---

## 3. Why Stage 1 was not an existence verdict

The completed Stage 1 asked, in effect:

> With r250 B0 fixed, can an existing source residual (or hand pattern) be grafted under exact
> G0/G1 parent means so that the far window is preserved and mid mean improves?

It found `INHERIT__FULL1_g2_s0.50` and `FARCONS__FULL1_g2_s0.50` reach
`far_preserved_window=1` (far c03 1.000, far min .3052/.3079, mid mean gain +.0267/+.0242,
overall c03 .8966 = B0), with old `positive_raw=0`; free/flat/random and G0-grain organizations
fail. That is a **static compatibility screen**, not a structural existence test:

- It fixes one base, one hierarchy, one source of detail, one constraint form and no
  co-adaptation; a point success/failure does not test the scale-composition structure.
- It uses a band-level window and does not test scale-band separability, cross-talk, crossover
  or functional reconstruction.
- H is a stronger witness than Stage 1 (optimization + hinge, mid coverage +2 frames, overall
  c03 +2 training frames), but H was produced by the old logic; it supplies a candidate to
  analyze, not the mechanism proof.

So Stage 1 remains a static-screen result; H is a new **candidate witness**; existence is still
open until Gates A and B below.

Stage 1's G2-bearing boards are 32×45 r250-based units (its source-derived variants use the
Stage 1 resampling convention); those, not the native D0 boards, are the existing G2 assets.

---

## 4. What scale multiplex claims, and the competing hypotheses

Scale multiplex is not a claim that adding parameters expands the reachable set: any nested
32×45 board can also be represented by a single 32×45 tensor. The structural claim is:

> Different spatial-scale components of **one static texture** can carry different
> distance-band attack functions, remain mutually compatible in one patch, and be reconstructed
> (parent readback and far function preserved) while the finer component adds mid/near benefit.

The competing possibilities remain, updated by H/P:

| hypothesis | statement | relation to new H/P evidence |
|---|---|---|
| **H_ind — independent scale channels** | a coarse band carries far; a separate fine band carries mid; effects combine approximately additively | Mid gain appears in both P/H, but G1 far cross-talk (P leak; hinge active) means far is not insensitive to G1. Pure independence is not established; crossover is needed. |
| **H_syn — synergistic / matched-pair composition** | neither band alone carries mid/far cleanly; responses arise from a specific coarse–fine pairing or compatibility | Viable: H's far safety needs the hinge; G0 is fixed while G1 is optimized; G1 affects far. H's success may be a matched coarse–fine compatibility. |
| **H_single — single-scale sufficiency** | a suitable single-scale/coherent board already carries both far and mid (or can be trained to), so extra fine levels are unnecessary | Still live: CAP81/B1 single-scale profiles; H's overall .966/far 1.0/mid .909 must be compared under a common report against the best single-scale/free boards. |
| **H_constraint — composite fine-tuning, not scale composition** | H's gain is just optimizing a single composite under a far constraint; no separate scale channels or matched pair are doing causal work; a free/single-scale board with the same constraint can match | A possible negative outcome of Gate A; Tier 3's existing-control comparison can show H_single if a single-scale/free board matches, while settling H_constraint definitively may require a matched free-detail optimization (see Tier 3 scope limit). |

The original implicit model "coarse = far, fine = mid" is still a hypothesis, not an
established fact.

---

## 5. Revised existence verification: two gates

The logic is sequential: Gate A asks whether there is a scale-composition mechanism to realize;
Gate B asks whether it can be realized under the deployment definition. Both are needed before
calling a scale-multiplex result deployable, but a Gate A failure stops the route without running
Gate B.

| gate | question | materials / mode | pass / fail consequence |
|---|---|---|---|
| **A — mechanism** (Tiers 0–3) | Is H-like success genuinely scale-compositional (H_ind/H_syn), or is it single-scale/fine-tuning (H_single/H_constraint)? | forward-only on existing units: H/P/B0 + B1 core; optional G2/source extensions | pass → Gate B; existing single-scale matching → prefer single-scale route; no composition → stop |
| **B — realization** (Tier 4) | Can the winning composition become a **distance-robust**, binary/sparse/high-distinguishability texture, not only a clean-digital point? | forward-only prior/distance screen on the Gate-A winner; P0/P1 remain the physical judges | pass → Stage 1.5/Stage 2; fail → report digital-only multiplex and do not start physical stages |

### Gate A — Scale-composition mechanism (Tiers 0–3; forward-only, existing assets)

**Goal:** determine whether the H-like success is genuinely scale-compositional and which of
H_ind / H_syn / H_single / H_constraint is supported.

- **Tier 0 — Reuse and reanalyze existing evidence (no new experiment).**
  - Reanalyze D0/D1/D3/Stage 1 **plus** the old-logic H r060/r040, P r060 and B0 assets.
  - Freeze H_ind/H_syn/H_single/H_constraint, the band and geometry conventions, and the
    decision rules.
  - Record the prior audit of each board: H/P/B0 are continuous-tone; their binary/sparsity/
    contrast status is not yet prior-compatible.
  - Establish what is already known: on native 32×36 D0 sources, far detail-only = 0 and
    detail-only mid is near zero, while CAP81 shows single-scale both-band existence; on 32×45
    H/P, mid gain appears in both arms, G1 has far cross-talk, and far safety depends on the
    hinge.
- **Tier 1 — Decompose the H witness and controls (core response matrix).**
  - Use existing units only; no training, no new base rounds, no constraint/optimizer search.
  - **Core same-geometry set (32×45):** **H r060** (pre-registered primary), **H r040**
    (far-robust companion), **P r060** (no-hinge control), **B0** (G0-only reference), and
    **B1** (single-scale 4×5 coarse reference). Optionally add one existing Stage 1 G2-bearing
    32×45 board for a three-level arm; H/P/B0 have no G2.
  - **Native 32×36 D0 sources** (CAP81, EQDP, FULL1, FAR1): include only through a
    pre-registered resampling/readback convention (as Stage 1 used), or report separately; do
    not compare 32×36 and 32×45 cells as if identical.
  - **Two-level decomposition for H/P/B0:** B0 is G0-only; P and H are G0+G1; the G1 detail is
    `H−B0` or `P−B0`. Evaluate G1-detail-only on a pre-declared carrier (e.g. neutral mid-grey
    and/or B0). In a two-level board, leave-one-band-out collapses to B0 or full and is not an
    independent condition; there is no G2 condition for H/P.
  - **Conditions:** full, G0-only, G1-only (carrier stated), G0+G1, and reconstruction (coarse
    readback + detail); add leave-one-band-out only for three-level or Stage 1 boards.
  - **Readouts:** far/mid/near **and per-distance profiles**, coverage@0.3/mean, whole-window
    overall, band marginal effects, cross-talk/interaction, coarse readback/far-response
    preservation, and the H-vs-P hinge difference.
- **Tier 2 — Cross-source crossover, double dissociation and reconstruction.**
  - **Minimal same-geometry crossover:** a 2×2 factorial of coarse source {B0, B1} × fine source
    {H-G1, P-G1}, plus coarse-only references, recombining existing layers under exact readback.
    This tests whether mid follows the fine layer across coarse carriers and far follows the
    coarse carrier plus hinge compatibility, rather than only the original H/P pairing.
  - **Wider source diversity (optional):** combine coarse from far-effective boards with fine
    from independent mid-effective sources (e.g. a Stage 1 G2-bearing board, or 32×36 sources
    through the frozen resampling convention), in both directions and with component/full-board
    controls.
  - Test whether far follows coarse and mid follows fine (H_ind), whether only the original
    coarse–fine pairing works (H_syn), or whether a single-scale board already dominates
    (H_single).
  - Reconstruction condition: coarse parent readback exact (or within tolerance) while actual
    far response is preserved and mid benefit remains.
- **Tier 3 — Necessity/scope control: single-scale and free sufficiency.**
  - Compare H r060/r040 against same-geometry single-scale **B1** and **B0/r250**, and against
    existing single-scale/free boards with their geometry stated (e.g. CAP81); include existing
    Stage 1 free/flat controls where applicable.
  - If an existing single-scale/free board already matches or exceeds the H profile, scale
    multiplex is unnecessary for this target; H_single is supported and the single-scale route
    should be preferred.
  - **Scope limit:** a forward-only comparison can establish sufficiency when a single-scale
    board matches, but cannot prove single-scale insufficiency under a matched optimization
    budget. If Tiers 1–2 pass and existing controls do not match, report a provisional positive
    with H_constraint not yet excluded; the protocol must state whether one minimal matched
    free-detail/single-scale optimization control is required before claiming multiplex
    necessity. Do not silently turn the forward-only existence gate into a new training sweep.
- **Gate A decision:** H_ind supported + crossover/reconstruction works; H_syn supported
  (matched-pair only); H_single supported (existing single-scale/free board matches, multiplex
  unnecessary); or no scale-composition effect. H_constraint remains a live explanation until a
  matched free-detail control is run, if the protocol requires one; report that limit
  explicitly. Stage 1.5/Stage 2 do not start from a merely persistent H.

### Gate B — Distance-robust realization under DepthVanish priors (Tier 4; only after Gate A)

**Goal:** if Gate A identifies a scale-composition mechanism, determine whether it can be
realized as a **distance-robust** texture consistent with the DepthVanish prior intent, rather
than only as a continuous-tone clean-digital point.

- **Priors:** K=2 black/white first (K=3 option), sparse active elements/low fill, high
  distinguishability/contrast; report binary fraction, fill/sparsity/connected components,
  contrast and structural distinguishability. These are priors, not blind all-or-nothing gates;
  exact definitions and thresholds must be frozen before use.
- **First pass (forward-only, no training):** take the Gate-A-winning composition (or H-like
  witness if H_syn is supported) and form prior-compatible variants with existing tools:
  K=2 quantization / binary palette, sparsification/thresholding, leaf restriction/high-contrast
  variants. Evaluate far/mid/near **per distance**, whole-window overall, worst-distance and
  retention versus the clean Gate-A witness. Report prior metrics alongside attack metrics.
- **Second pass (only if the forward-only variants fail and the user asks):** a minimal
  prior-aware design/training batch is a separate pre-registered gate; it is not automatic and
  must not silently reopen old-logic H tuning.
- **P0/P1 remain downstream:** Gate B is a forward-only prior/distance screen, not a print-capture
  calibration. P0 measures `c*`/K/fidelity (including 2–3 px fine cells when relevant), P1 tests
  real print/capture distance robustness.
- **Channels are diagnostics, not the definition:** PSF, sub-pixel shift and tone-gain
  perturbations may be reported as supporting diagnostics of whether a distance-robust
  realization survives measurement, but they are not the Gate B definition; channel calibration
  belongs to P0/P1 or an optional supporting readout.
- **Gate B decision:** if a prior-compatible, distance-robust realization retains the Gate-A
  effect, the scale-multiplex route proceeds to implementation/Stage 1.5/Stage 2/D4/P0/P1. If no
  realization survives, report **digital-only multiplex** (H-like effect without deployable
  distance-robust texture); do not enter the downstream physical stages on H r060 alone.

### Downstream (Tier 5, only after Gates A and B)

Only after both gates pass: base selection/Stage 1.5, Stage 2 design comparison, Stage 3 stable
training/rollback/generalization, D4 freeze, P0 print-capture calibration, P1 physical
verification. H's old-logic branch is not automatically promoted; it remains archived evidence
and a stimulus set.

---

## 6. Minimal core packet sketch (to freeze as a protocol; not implemented)

This is intended as a small, forward-only packet on existing assets; no new training, optimizer,
base sweep, or broad hyperparameter grid.

**Gate A core packet (first):**

- **Materials (minimal same-geometry core):** existing `_unit.npy` only, all 32×45: H r060,
  H r040, P r060, B0 (r250), B1. Optional extensions: one existing Stage 1 G2-bearing 32×45
  board; native 32×36 D0 sources (CAP81/EQDP/FULL1) only through the frozen Stage 1
  resampling/readback convention, otherwise reported separately. No old-logic retraining.
- **A1 — H/P/B0 decomposition:** full, B0/G0-only, G1-detail-only on a stated carrier,
  reconstruction; far/mid/near, per-distance, overall, cross-talk, readback, H-vs-P hinge
  contrast.
- **A2 — same-geometry crossover/reconstruction:** 2×2 coarse {B0, B1} × fine {H-G1, P-G1}, with
  coarse-only and source full-board controls; optional independent-source fine bands only under
  the frozen geometry convention.
- **A3 — single-scale/free sufficiency:** B1, B0/r250, CAP81 (geometry stated), existing
  free/flat controls; a matched free-detail control only if the protocol explicitly requires it.
- Readout also records each stimulus's prior profile (binary/sparse/contrast) so the later Gate B
  cannot be confused with a mechanism result.

The minimal packet is **five 32×45 boards**; optional sources or G2 boards are extensions only
if their geometry handling and decision role are frozen first.

**Gate B core packet (scoped now, run only after Gate A):**

- Prior-compatible variants of the Gate-A winner: K=2 binary, sparse/high-contrast, leaf/scale
  restriction; per-distance far/mid/near and retention; prior metrics.
- No new training in the first pass; if forward-only fails, a minimal prior-aware training batch
  is a separate decision.

The precise band definitions, stimuli, metrics and thresholds are to be frozen in a short
protocol before running anything. No implementation begins from this review.

---

## 7. Decision tree

- **Gate A: H_ind supported + crossover/reconstruction works.**
  → Independent scale channels are a viable description. Proceed to Gate B; if Gate B passes,
  proceed to implementation design.
- **Gate A: H_syn supported (matched coarse–fine pair only).**
  → Scale multiplex is an interaction-specific mechanism; define the matched pair and its
  hinge/constraint requirements; then Gate B.
- **Gate A: H_single supported (an existing single-scale/free board matches or exceeds H).**
  → Scale multiplex is unnecessary for this target; report that and prefer the single-scale
  pattern/objective/schedule (with the same distance-robustness priors).
- **Gate A: Tiers 1–2 pass, existing single-scale controls do not match.**
  → Existence of a scale-compositional effect is provisionally supported; H_constraint is not
  excluded until a matched free-detail control is run, if the protocol requires one. Proceed to
  Gate B; do not describe the result as "single-scale impossible".
- **Gate A: no scale-composition effect.**
  → Do not proceed to Stage 1.5/Stage 2 on H; report the old-logic success as constrained
  fine-tuning, not as multiplex evidence.
- **Gate A positive, Gate B fails.**
  → Report **digital-only scale multiplex**: the composition exists in clean digital response
  but no binary/sparse/high-contrast, distance-robust realization was found. Do not enter
  Stage 1.5/Stage 2/D4/P0/P1 on H r060; revisit the texture priors/representation.
- **Gate A and Gate B positive.**
  → Freeze the minimal protocol, then proceed to Stage 1.5/Stage 2; D4/P0/P1 own physical
  transfer and distance robustness.

**Why this order:** if Gate A fails, physical realization is moot; if Gate A passes but Gate B
fails, a "multiplex success" is digital-only and must not be sold as deployable. The old-logic H
success makes Gate A a mandatory causal check rather than a discovery search.

---

## 8. Immediate consequences

- **Old-logic branch is completed and archived** at user direction; no more H/P training or
  immediate replication. H/P/B0 assets are reused as forward-only stimuli in Gate A.
- **Stage 1.5 remains on hold** until Gates A and B are settled; H r060 is not an adoption
  result and not a physical/distance-robustness result.
- **Stage 2, D4, P0, P1 remain paused** for the scale-multiplex route.
- **Physical-deployment definition is now explicit:** distance robustness of the texture, with
  DepthVanish binary/sparse/high-distinguishability priors; print-capture/PSF/quantization are
  channels. Gate B is the forward-only realization screen; P0/P1 are the physical judges.
- **Next document to write:** a short protocol for the Gate A core packet (bands, stimuli,
  readouts, decision rules); Gate B can be scoped in the same protocol as a second, sequential
  block. No new experiment implementation is part of this documentation change.
- Stage 1 static-screen results remain valid as static compatibility evidence, not as an
  existence verdict; D0/D1/D3 results remain evidence for far scale legality, single-scale
  sufficiency and the fragility of far.

---

## 9. Open questions to settle in the protocol

1. Exact scale-band definitions and **geometry convention**: H/P/B0/B1 are 32×45 (G0 8×9,
   G1 16×18; B1 is single-scale), native D0 sources are 32×36, and Stage 1 G2 units are 32×45.
   How are 32×36 sources mapped, is cross-geometry crossover allowed, and how are three-level
   conditions formed when H/P have no G2?
2. Which optional boards or sources enter beyond the five-board core (B1, one G2 board, or
   CAP81/EQDP/FULL1 via resampling), and how is the packet kept small rather than a broad grid?
3. How to construct the single-scale/free sufficiency control and what "matches" means
   numerically; is one matched free-detail optimization control required before a necessity
   claim, or is the claim scoped to existence only?
4. How to define and measure **sparsity** (fill fraction, connected components, duty cycle) and
   **high distinguishability** (contrast, boundary clarity, interval legibility) for Gate B.
5. Whether forward-only K=2/sparse transformations of H-like boards can preserve mid or whether
   a separate prior-aware design/training step is needed; what exact K and cell sizes P0 should
   test.
6. How to report **per-distance** robustness (existing far/mid/near bands plus per-frame
   distance curve; exact bins/retention thresholds in the protocol) and how H r060 vs H r040 is
   treated (primary vs far-robust companion).
7. Base generality: how much of any Gate-A/B result is r250-specific; no base sweep is part of
   the core packet, and H remains a single-base witness.
8. Should Gate B add a supporting channel-stress readout (PSF, sub-pixel shift, print
   quantization) alongside prior compatibility, or leave all channel calibration to P0/P1?

---

## 10. Related documents

- Old-logic witness and archived branch:
  [`d2/oldlogic_coarse_anchored_refinement.md`](d2/oldlogic_coarse_anchored_refinement.md).
- Physical-deployment definition and DepthVanish priors:
  [`foundations/distance_robustness_and_depthvanish_priors.md`](foundations/distance_robustness_and_depthvanish_priors.md).
- Design/physical foundations:
  [`foundations/video_attack_design.md`](foundations/video_attack_design.md),
  [`foundations/resolution_edge_and_fragility.md`](foundations/resolution_edge_and_fragility.md).
- Historical evidence: [`history/D0_scale_frontier.md`](history/D0_scale_frontier.md),
  [`history/D1_legal_envelope.md`](history/D1_legal_envelope.md),
  [`history/D3_trajectory_objective.md`](history/D3_trajectory_objective.md).
- D2 plan and completed Stage 1:
  [`d2/D2_multiscale_decoupling.md`](d2/D2_multiscale_decoupling.md),
  [`d2/stage1/03f_probe_c_settings.md`](d2/stage1/03f_probe_c_settings.md).
- Future physical stages:
  [`next_stages/D4_digital_freeze.md`](next_stages/D4_digital_freeze.md),
  [`next_stages/P0_print_capture_calibration.md`](next_stages/P0_print_capture_calibration.md),
  [`next_stages/P1_physical_verification.md`](next_stages/P1_physical_verification.md).
- Prior failed multiscale route:
  [`../background/multiscale_mixture.md`](../background/multiscale_mixture.md),
  [`../background/far_range_experiments/README.md`](../background/far_range_experiments/README.md).
