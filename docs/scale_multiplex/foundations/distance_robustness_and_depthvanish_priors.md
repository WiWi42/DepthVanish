# Physical deployment as distance robustness — DepthVanish priors for temporal patches

**Status (2026-12-30; legibility clarification added 2026-12-31).** Clarification note recording
the user's direction. It is not a new result and launches no experiment. It fixes the meaning of
"physical deployment" used in this project and the design priors that should be carried into
future temporal-patch candidates.

> **Update (2026-12-31) — legibility does not require strict K=2.** The user accepts
> `bandwidth` r100-style patches: near-binary, spatially clustered, high-contrast textures with
> clear visible纹路 and a limited amount of grey transition. DepthVanish's entropy and TV are
> **means** to maintain clarity/contrast, not a requirement to binarize. The black/white, sparse
> and high-distinguishability items below remain design priors, not hard gates; see
> [`legibility_and_route_analysis.md`](legibility_and_route_analysis.md) for the route analysis
> and [`../d2/legibility_stage0_route1_protocol.md`](../d2/legibility_stage0_route1_protocol.md)
> for the frozen default protocol (within the current 32×45/N=4 line; bandwidth r100 is a
> visual reference only).

**Core statement.** Here, **physical deployment effectiveness primarily means distance
robustness of the texture**: one printed texture has to remain effective across the deployment
distance range (and over the moving trajectory), not merely score well in a clean digital render
or survive one fixed print-capture setting. Print resolution, PSF, tone quantization,
illumination and capture are **channels and measurements** of whether that distance robustness
survives; they are not the definition of physical deployment by themselves.

---

## 1. The DepthVanish naive principles (the user's original design intuition)

When the static DepthVanish patch was being designed, three properties were treated as the naive
requirements for physical deployment:

1. **Black and white (binary)**: force the texture to use black/white rather than continuous
   tones (K=2; a small K-tone palette is the general form);
2. **Sparse texture**: use few, clear active elements rather than dense, fine-grained texture;
3. **High distinguishability**: keep strong contrast / clear separation between elements so the
   structure remains legible after printing and at distance.

These were **naive design principles believed to ensure physical deployment effectiveness**, not
measured universal laws. For the temporal attack the same thinking should be considered again:
if a single patch must work across distances, sparse, high-contrast black/white structure is a
natural prior for distance robustness, not an afterthought.

Why this intuition is plausible:

- A binary high-contrast element survives print dot gain, contrast loss and camera blur better
  than a low-contrast continuous-tone pattern;
- Sparse, well-separated elements are less likely to be averaged into grey or confused by
  neighbouring fine structure;
- High distinguishability preserves an unambiguous period/interval structure as distance grows
  and the pattern is minified.

The static-pair setting only had to hold at one operating distance. A temporal patch must hold
across 3.1–14.5 m (and the physical range 3–15 m); therefore these priors must be checked
**per distance/scale**, not at a single point.

---

## 2. Existing evidence and the tension with earlier results

The principles are priors, not automatic wins in this repo:

- D0/D1 established that the far carrier sits at the legal coarse leaf scale (4 board px ≈
  3.1 cm); detail-only far coverage was 0.000, and the legal envelope alone can carry far. Far
  coverage collapses above roughly 5 board px cells. So coarse/clear structure is indeed what
  reaches far.
- The earlier printability attempts on the 32×36 geometry are a caution: entropy/TV pressure
  towards binarity and straight-through binarization made the mid effect collapse
  (`patch_scale_design.md` §9–12; `bandwidth_cap_design.md`). The printability problem was tied
  to the cell size being near the resolution edge. A binary/sparse prior cannot be imposed
  blindly; it has to be reconciled with scale legality, the multi-distance window and the
  temporal objective.
- The old-logic H r060 probe uses continuous-tone G1 detail, not a forced binary/sparse pattern.
  It is a positive **digital multiplex-feasibility** signal (H positive, P negative), not
  evidence for distance robustness or physical deployment. Its branch is closed for now; see
  [`../d2/oldlogic_coarse_anchored_refinement.md`](../d2/oldlogic_coarse_anchored_refinement.md).

So the right status is: **DepthVanish's binary/sparse/high-distinguishability principles are
design priors for temporal physical deployment, to be tested alongside scale legality and
distance coverage, not established gates yet.**

---

## 3. What this means for temporal-attack candidates

### 3.1 Candidate design

- Treat **K=2/K=3 or near-binary** palettes as candidate design points, not a mandatory strict
  binary gate; the user accepts r100-style clear/clustered textures with some grey transitions
  (see the 2026-12-31 update above and the route analysis).
- Treat **sparsity** as a design variable to report and test: active/filled fraction, number of
  high-contrast elements, connected-component density, duty cycle.
- Treat **distinguishability** as more than global std: element-to-background and
  element-to-element contrast, unambiguous boundaries, and preserved interval/period structure
  at distance.
- Apply the priors at the relevant scale(s): a coarse far carrier may be binary/sparse/clear;
  fine levels used only at mid/near need their own distance-legality and legibility checks.
- Keep the existing scale-legality and far/mid/near evaluation; the priors are an additional
  design axis, not a replacement for coverage, stability or the new existence logic.

### 3.2 Evaluation and reporting

Report the priors together with the usual band metrics:

- palette K / binary fraction / tone levels;
- active fill fraction or sparsity statistics;
- contrast and structural distinguishability;
- far/mid/near coverage and mean, **retention across distances** (not one operating point);
- worst-distance / worst-frame behavior and frame-to-frame stability.

If any of these becomes a hard gate, its exact definition and threshold must be pre-registered
in the corresponding stage/protocol before running.

### 3.3 Stage touchpoints

- **D4 digital candidate freeze:** print-ready artefact should start from K=2 (K=3 option) and
  record sparsity/contrast properties and the distance profile; keep 1–2 cell-size variants for
  P0. These are candidate priors, not retroactive changes to completed D1/D3 results.
- **P0 print-capture calibration:** calibrate whether black/white, sparse, high-contrast
  patterns and the candidate cell sizes survive print/capture across distances; determine
  `r_min`, K and `c*`. The test chart should include binary/sparse/high-contrast patterns and
  fine-level cells relevant to the candidate (e.g. 2–3 board px), in addition to the existing
  3/4/5/6/8 px sweep.
- **P1 physical verification:** the primary question is distance robustness of the printed
  candidate across 3/5/7/10/12/15 m and the moving trajectory; report retention by band and
  distance, alongside the candidate's priors.
- **Future temporal candidate:** if old logic is revisited, the candidate should be re-thought
  with these priors instead of inheriting the continuous-tone H r060 board as a physical claim.

---

## 4. Relation to the old-logic result and current priority

- The old-logic probe is **stopped here per user direction (2026-12-30)**: H r060 is a positive
  single-base digital signal and side-provides **multiplex success possibility**; P is negative.
  No immediate replication is planned; revisit if needed later.
- The result does **not** establish distance robustness or physical deployment; H r060 is
  continuous-tone and was trained/evaluated under area4 clean forward. Its value is the
  multiplex feasibility signal.
- The main existence question remains separate (Gates A and B in
  [`../00_scale_channel_existence_review.md`](../00_scale_channel_existence_review.md)).
  The physical-deployment clarification is recorded now so that future candidate design, D4,
  P0 and P1 do not silently treat print-capture fidelity or clean digital scores as the whole
  of physical deployment.

---

## 5. Open items

1. Exact definitions and report formats for **sparsity** and **distinguishability** (fill
   fraction, connected components, contrast, boundary clarity).
2. Whether binary/sparse/clear temporal candidates can retain mid gain under the multi-distance
   window; earlier binary attempts failed on the 32×36 geometry and must not be generalized
   blindly.
3. How the priors interact with scale multiplexing, per-scale legality, far hinge constraints
   and K=2/K=3 print calibration (P0).
4. Exact K, `c*`, `r_min` and distance-retention thresholds; these come from P0/P1 and future
   pre-registered protocols, not from this note.

---

## 6. Related documents

- [`video_attack_design.md`](video_attack_design.md) — design reference and physical premise.
- [`resolution_edge_and_fragility.md`](resolution_edge_and_fragility.md) — why the far end is
  physically fragile.
- [`../next_stages/D4_digital_freeze.md`](../next_stages/D4_digital_freeze.md),
  [`../next_stages/P0_print_capture_calibration.md`](../next_stages/P0_print_capture_calibration.md),
  [`../next_stages/P1_physical_verification.md`](../next_stages/P1_physical_verification.md).
- [`../d2/oldlogic_coarse_anchored_refinement.md`](../d2/oldlogic_coarse_anchored_refinement.md)
  — stopped old-logic probe and its positive H / negative P result.
- [`../../background/patch_scale_design.md`](../../background/patch_scale_design.md) — earlier
  printability/binarization evidence and its resolution dependence.
