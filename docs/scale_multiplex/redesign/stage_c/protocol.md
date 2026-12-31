# Stage C — extension after a positive minimal proof (gated outline)

**Status (2026-12-31).** **Outline archived; not started and not frozen.** Stage C is entered
only after Stage B produces a positive minimal proof: at least one checkpoint satisfying the
frozen far-observation consistency, far victim safety, mid-positive, overall-ok and user
visual clarity, with holdout report-only. Stage A/B settings are frozen; Stage C may not
change the Stage A/B tolerance, operator construction or anchor selection rule post hoc. Any
change to those is a new pre-registered protocol, not a Stage C scan.

**Purpose.** Extend a proven observation-consistent mechanism along the user's priorities:
the far-overfitting versus legibility trade-off across anchors, clarity style and strength,
distance/scale generalization, and later physical/cross-model robustness.

---

## 1. Entry and exit conditions

- **Entry:** Stage B positive (all criteria in [`../stage_b/protocol.md`](../stage_b/protocol.md) §7).
- **Exit:** a clearly characterized operating recipe (anchor, far reference/coarse grid,
  tolerance, clarity style/strength, training settings) with reported far/mid/near/holdout
  profiles, clarity, and robustness margins; or a recorded negative result for the extension
  question. No physical deployment claim without P0/P1 calibration and verification.

---

## 2. Questions and pre-registered extensions

Settings below are **not yet frozen**; each extension must be written as a small protocol
with its own go/no-go before running.

### 2.1 Far overfitting versus legibility across anchors

- Primary question raised by the user: does a checkpoint at the far-effect onset
  (the user-requested **R140** onset anchor) or a checkpoint that just reaches the far
  requirement (the rule-based early anchor, e.g. the r210 candidate from Stage A) have better
  basic legibility than the late, far-strong B0 r250, and does optimizing further for far
  trade off against legibility?
- Stage A/B already evaluate the early anchor and, conditionally, replicate the winning arm
  on it. Stage C may extend to a **small pre-registered set of checkpoints on the same D3a
  strict const/seed2024 trajectory** (e.g. the earliest far-preserved checkpoint, an
  intermediate far-safe checkpoint, and B0 r250), all under the same frozen observation
  operator/tolerance.
- Report: far margin and far-observation consistency, mid/near/overall, clarity panel and
  contact sheets, and the resulting trade-off curve. Do not select a new anchor by holdout.

### 2.2 Clarity style and strength

- Compare a small pre-registered set of clarity mechanisms inside the frozen far-consistent
  set: light full-resolution TV+entropy, soft 2/3-tone palette, structured initialization
  (stripes/checker/blocks) and their combination.
- User visual review remains the primary gate; quantitative clarity metrics are supporting
  evidence. Strict K=2 or hard quantization is not required and must not be imposed without a
  separate reason.
- No large clarity/hyperparameter scan until the minimal Stage B proof is positive; extension
  arms must be bounded and pre-registered.

### 2.3 Distance and scale generalization

- The current Stage A/B coarse grid is derived from the far reference (15 m; 4 design px base
  cell; 8×9 grid). Stage C may test whether the same fine texture/consistency holds when
  observation is evaluated at other distances across the trajectory, and whether a base
  resolution derived at a different far reference (e.g. 10 m or 14.5 m) changes the coarse
  grid and the feasible fine structure.
- A natural extension is a multi-distance observation constraint: require the far/near-far
  observations at pre-registered distances to be consistent with the anchor's coarse result.
  This must be derived from the camera footprint formula, not selected by hand; any new
  reference distance yields its own derived coarse grid and tolerance ladder.
- Report per-distance observation residual, victim profiles and clarity; do not silently
  redefine "far" or replace the fixed 12-frame training far set.

### 2.4 Physical, sampling and model robustness

- Only after digital mechanism and clarity success: print/calibration (P0), physical
  verification (P1), blur/PSF/sampling-phase sensitivity, quantization/print tone, lighting,
  cross-model/cross-seed transfer.
- These are channels determining whether the mechanism survives deployment, not part of the
  Stage A/B definition. Reuse the existing P0/P1/D4 plan where applicable; do not claim
  physical robustness from clean-area4 digital results.

---

## 3. Stop and integrity rules

- Do not start Stage C before Stage B is positive.
- Do not change the Stage A/B operator, derived coarse grid, anchor rule or frozen tolerance
  inside Stage C without a new protocol.
- Holdout frames (`277–280, 291–294`) remain report-only in every extension.
- Every Stage C extension must state its question, pre-registered settings, small condition
  list, go/no-go and stop rules before running. No open-ended scan.
- Physically deployable claims additionally require P0 calibration and P1 verification; the
  digital clean-area4 results are not a deployment verdict.
