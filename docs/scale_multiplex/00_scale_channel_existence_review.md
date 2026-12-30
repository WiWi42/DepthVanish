# Scale-multiplex existence review: scale-channel feasibility before implementation

**Status (2026-12-30).** Active existence-gate document. **Stage 1.5 is on hold.** This review
re-frames what "scale-multiplex existence" must mean before any base selection, source choice,
constraint tuning, optimizer, or training is designed. It records the agreed logic, not an
implementation protocol; the core test sketch in §6 is to be frozen separately before any run.

**One-sentence position.** The completed Stage 1 is a **static compatibility screen on fixed
r250**, not a reliable existence test for scale multiplex: it shows that a constrained G2
residual can be compatible with the present far window on one base, but it does not test whether
the attack response has the scale-composition structure that scale multiplex requires.

---

## 1. Why the current Stage 1 result is underdetermined

The completed Stage 1 asked, in effect:

> With r250 B0 fixed, can an existing source residual (or hand pattern) be grafted under exact
> G0/G1 parent means so that the far window is preserved and mid mean improves?

What it found:

- `INHERIT__FULL1_g2_s0.50` and `FARCONS__FULL1_g2_s0.50` both pass the pre-registered
  `far_preserved_window` (far c03 1.000, far min .3052/.3079, mid mean gain +.0267/+.0242,
  overall c03 .8966 = B0).
- Old `positive_raw=0` everywhere; mid coverage stays .7273; no failing mid frame crosses .3;
  overall c03, all-37 c03 and holdout c03 are unchanged from B0.
- G1-only, G1+G2, G0-grain organizations and free/flat/random controls do not open a window;
  `FARCONS__HSTRIPE_g2_s1.00` recovers the far guard but does not reach the full window.

This is useful as a **static compatibility signal**, but it cannot carry an existence verdict:

- It fixes one late far-saturated base (r250), one hierarchy (G0/G1/G2), one source of detail
  (FULL1/EQDP residuals or patterns), one constraint form (exact parent means, later a 0.50
  actual-far tolerance), and no co-adaptation.
- It tests a point (or a few points) in a narrow subset of the intended design space. Failure of
  those points does not mean a scale-multiplex refinement does not exist; success of one point
  does not show that multi-scale structure, rather than a local perturbation of r250, is doing
  the work.
- It uses a band-level existence window rather than the project's stated primary target
  (whole-trajectory overall effect) and does not test scale-band separability, cross-talk or
  functional reconstruction.

Accordingly, the earlier phrase "constrained existence/carrier signal" should be read only as
**Stage 1 static-screen result**. Scale-multiplex existence is **reopened / underdetermined**
until the core structure below is tested.

---

## 2. What scale multiplex actually claims

Scale multiplex is not a claim that adding parameters expands the reachable set: any nested
32x45 board can also be represented by a single 32x45 tensor. The structural claim is:

> Different spatial-scale components of **one static texture** can carry different
> distance-band attack functions, remain mutually compatible in one patch, and be reconstructed
> (parent readback and far function preserved) while the finer component adds mid/near benefit.

There are three distinct, competing possibilities:

| hypothesis | statement | consequence if true |
|---|---|---|
| **H_ind — independent scale channels** | a coarse band carries far; a separate fine band carries mid; their effects can be combined approximately additively | nested coarse+fine construction is natural; identify and combine bands |
| **H_syn — synergistic / matched-pair composition** | neither band alone carries mid (or far) cleanly; band responses arise from a specific coarse-fine pairing, interaction or coherence | scale multiplex is real only as a matched pair; sources/constraints must preserve the pairing; independent-channel reasoning is wrong |
| **H_single — single-scale sufficiency** | a suitable single-scale/coherent board already carries both far and mid (or can be trained to), so extra fine levels are unnecessary | scale multiplex is not required; focus on single-scale pattern/objective/schedule |

The current Stage 1 evidence does not discriminate among these. Its implicit model
"coarse = far, fine = mid" is itself a hypothesis, not an established fact.

---

## 3. What historical evidence already implies

The D0 envelope/detail decomposition ([`D0_scale_frontier.md`](history/D0_scale_frontier.md) §7)
is the most relevant existing evidence. Under the faithful `area4` forward, training-frame
coverage@0.3 is:

| board | detail-only far | envelope far | detail-only mid | envelope mid | full mid |
|---|---:|---:|---:|---:|---:|
| EQDP | .000 | .312 | .067 | .267 | 1.000 |
| FULL1 | .000 | .438 | .000 | .467 | .933 |
| CAP81 | .000 | .562 | .200 | .867 | .867 |
| FAR1 | .000 | .500 | .067 | .667 | .600 |

Reading:

1. **The far channel is coarse.** Detail-only far coverage is zero on all four boards; the
   envelope carries far. This part of the scale-dependence intuition is strongly supported.
2. **Fine detail alone is not a mid channel.** Detail-only mid coverage is .067/.000 on
   EQDP/FULL1 and .200/.067 on CAP81/FAR1. Mid is not explained by an independent fine band.
3. **Single-scale can carry both far and mid.** CAP81's envelope alone already reaches mid .867
   (same as full) while retaining far .562; FAR1's envelope mid .667 exceeds its full .600.
   This is direct evidence for H_single as a live possibility in at least some patterns.
4. **Mid can be a coarse-fine interaction.** For EQDP/FULL1, envelope mid is .267/.467 and
   detail-only mid is near zero, but full mid is 1.000/.933. The full coherent board does
   something neither part does alone; this is an H_syn signal.
5. **Near is content-free** (all conditions .83-1.00 coverage in D0). The core existence
   question is about **far vs mid and their scale composition**, not a three-band layer stack.

These facts led to the fresh angle below. They also explain why the previous proposal
(base-panel replication, co-adaptation first, constraint/source tuning) was an incremental
extension rather than a new existence test: it proposed how to search within the existing
framing instead of first asking whether the framing's scale structure exists.

---

## 4. Fresh angle: scale-response decomposition and crossover

Change the object of study:

- **Old view (builder / optimizer):** fix a base, choose a fine detail/source/constraint, graft
  or optimize it, and check the far window + mid mean.
- **New view (analyst / causal response):** treat a texture as a composition of spatial-scale
  bands and the victim/distance as a set of band-selective decoders. Measure the scale-to-band
  response, cross-talk, and whether band components can be recombined and reconstructed.

Core questions:

1. **Scale selectivity:** does removing or isolating a scale band change far, mid and near
   responses in a band-specific way? Is there a mid-selective band at all?
2. **Cross-talk / interaction:** does the fine component alter far beyond the coarse carrier?
   Does the coarse component change the fine component's mid response? Are responses additive,
   synergistic, or identity-bound?
3. **Crossover / double dissociation:** if coarse content comes from a far-effective board and
   fine content comes from a mid-effective board (and vice versa), do far and mid follow the
   scale components or the original board identities?
4. **Reconstruction:** can a coarse+fine composition return the coarse parent exactly (or within
   tolerance) **and** preserve its actual far response, while adding mid benefit?
5. **Necessity:** can a coherent single-scale/free board already match the best combined
   response? If yes, scale multiplex is not needed for the target.

This is a fresh angle because it tests a **structural property of one texture's scale
composition**, independent of base choice, optimizer, source and constraint implementation.
Those implementation factors can only turn a feasible structure into a found/retained one; they
cannot create a scale-selective composition if it does not exist.

---

## 5. Importance hierarchy and experiment order

The ordering principle is: test first the propositions whose failure makes later variables
irrelevant.

### Tier 0 — Reuse existing evidence (no new experiment)

- Build the scale-band response matrix from existing D0/D1/D3 data and the completed Stage 1
  results.
- Establish what is already excluded: far detail-only = 0; detail-only mid near zero; CAP81
  single-scale both-band existence; r250 static G2 gain small and overall coverage unchanged.
- Freeze the competing hypotheses H_ind / H_syn / H_single and the decision tree below.

### Tier 1 — Core premise: scale-band decomposition and response matrix

Forward-only, no training, no new base panel, no constraint tuning:

- Use representative existing boards as scale-composition probes, not as a base sweep:
  far-effective coarse boards (e.g. CAP81, r250/B0, B1 with its balance),
  full/mid-effective boards (e.g. EQDP, FULL1, CAP81).
- Decompose each into a small pre-registered set of scale bands tied to the D0 resolution map
  (coarse ~4-5 board px, intermediate ~2-4 board px, fine ~1-2 board px; exact definitions to
  freeze in the protocol).
- Conditions: band-only, leave-one-band-out, coarse+fine crossover, and reconstruction.
- Readouts: far/mid/near coverage and mean, whole-window overall, band marginal effects,
  cross-talk/interaction terms, coarse readback and functional response preservation.
- Gate: if no mid-selective scale response exists, or mid only arises in a board-specific pair
  that does not transport across crossovers, then independent-channel scale multiplex is not
  supported; proceed only under H_syn or stop/revise.

### Tier 2 — Core existence: cross-source crossover, double dissociation and reconstruction

- Combine the far-effective coarse band and the mid-effective fine band in both directions
  (coarse_F + fine_M, coarse_M + fine_F), plus each component alone and the source full boards.
- Test whether far follows coarse and mid follows fine (H_ind), whether only the original
  pairing works (H_syn), or whether a single-scale board already dominates (H_single).
- Require actual far preservation (continuous margins, not only a binary guard) and a
  reconstruction check: coarse readback plus actual far response recover the carrier.
- Only a successful crossover/composition gives a genuine scale-multiplex existence witness.

### Tier 3 — Necessity control: single-scale / free sufficiency

- Include the best existing single-scale boards (CAP81, B1, r250) and, if needed, a
  same-complexity free/single-scale control.
- If these already match or exceed the crossover's whole-window/far profile, scale multiplex is
  unnecessary for the target; the real question becomes single-scale pattern/objective/schedule.
- This control is part of the core gate, not a later implementation arm.

### Tier 4 — Implementation and robustness (only after Tiers 1-3)

Only if Tiers 1-3 identify a genuine scale-composition signal:

- base replication panel (r140/r150-170/r200/r250) and carry-over;
- detail source vs constructed/optimized detail;
- active far constraint (exact parent mean vs actual-far tolerance) and co-adaptation;
- nested multi-level vs single fine level vs free detail;
- whole-trajectory training, seeds, holdout and physical PSF/print validation;
- then Stage 1.5 base selection and Stage 2 design comparison.

These are enablers and robustness checks. They stay downstream of the core structure test.

---

## 6. Minimal core-test sketch (to be frozen as a protocol; not implemented yet)

This is the intended first core experiment, not a training run and not a base selection:

- **Materials:** existing units/checkpoints only; no new optimizer, no new base rounds, no
  constraint tuning.
- **Stimuli:** a small pre-registered set combining one far-effective coarse carrier (e.g.
  r250/B0, CAP81) and one mid-effective board/detail source (e.g. EQDP/FULL1/CAP81), plus the
  necessary band-only and full-board references.
- **Scale bands:** pre-registered in the protocol from the D0 resolution map; do not sweep
  freely and do not introduce broad hyperparameter search.
- **Conditions:** full, envelope/coarse-only, fine-only, leave-one-band-out, cross-source
  crossover (both directions), coarse+fine reconstruction.
- **Readouts:** per-frame far/mid/near profiles, coverage@0.3 and mean, whole-window
  overall, cross-talk/interaction, coarse readback error and far-response recovery.
- **Decision tree:**
  - H_ind supported + crossover/reconstruction works → proceed to implementation design.
  - H_syn supported (matched pair only) → scale multiplex is an interaction-specific mechanism;
    define the matched pair before any base/source/optimizer work.
  - H_single supported (single-scale matches) → do not build multi-level; reassess the target
    and single-scale route.
  - No mid-selective scale response and no composition gain → report a core-premise negative
    for the tested textures/observer; do not enter Stage 1.5/Stage 2 on the current static
    window.

The precise band definitions, stimuli, metrics and thresholds are to be frozen in a short
protocol before running anything. No implementation begins from this review.

---

## 7. Immediate consequences

- **Stage 1.5 is paused** until the core scale-channel existence test is defined and, if it
  proceeds, completed. It must not be used to rescue or bypass the core question.
- Separately, a bounded **old-logic** probe (coarse-anchored G1 mid refinement, with/without a
  far hinge) is complete and archived at user direction; see
  [`d2/oldlogic_coarse_anchored_refinement.md`](d2/oldlogic_coarse_anchored_refinement.md). It
  found H (far hinge) positive at r060 (far c03 1.000, mid c03 .909, mid mean +.142) and P
  (parent-only) negative (far leak), side-providing a multiplex success possibility. It is a
  single-base digital signal, not physical/distance-robustness evidence; no immediate follow-up
  is planned. It tests only the old optimize-under-coarse-anchor route, does not unhold Stage
  1.5, and does not replace the Tier 0–4 core test. See
  [`foundations/distance_robustness_and_depthvanish_priors.md`](foundations/distance_robustness_and_depthvanish_priors.md)
  for the clarified physical-deployment definition (distance robustness) and DepthVanish
  binary/sparse/high-distinguishability priors.
- Current Stage 1 results remain valid as a static compatibility screen and as evidence for far
  constraints, but they are not an existence verdict for scale multiplex.
- The earlier Stage 1 protocol, settings and results remain in
  [`d2/stage1/`](d2/stage1/) and the D2 plan in
  [`d2/D2_multiscale_decoupling.md`](d2/D2_multiscale_decoupling.md); their status notes are
  updated to point to this review.
- The next document to write is the frozen protocol for the Tier 1-3 core test (bands,
  materials, readouts, decision rules). No new experiment implementation is part of this
  documentation change.

---

## 8. Related documents

- Foundations: [`foundations/resolution_edge_and_fragility.md`](foundations/resolution_edge_and_fragility.md),
  [`foundations/video_attack_design.md`](foundations/video_attack_design.md).
- Historical evidence: [`history/D0_scale_frontier.md`](history/D0_scale_frontier.md),
  [`history/D1_legal_envelope.md`](history/D1_legal_envelope.md),
  [`history/D3_trajectory_objective.md`](history/D3_trajectory_objective.md).
- Current D2 plan and completed Stage 1:
  [`d2/D2_multiscale_decoupling.md`](d2/D2_multiscale_decoupling.md),
  [`d2/stage1/03f_probe_c_settings.md`](d2/stage1/03f_probe_c_settings.md).
- Prior failed multiscale route and evidence:
  [`../background/multiscale_mixture.md`](../background/multiscale_mixture.md),
  [`../background/far_range_experiments/README.md`](../background/far_range_experiments/README.md).
