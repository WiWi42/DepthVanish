# D2 Stage 1 — Probe C: inheritance/constraint attribution and actual-far tolerance: settings (v0.2.1-s5)

**Status (2026-12-30; result 2026-12-30).** Frozen before the run; **completed**
(`TECHNICAL: PASS`, 8 conditions, 345.9 s, git `031e2e0`). Result: no old positive
(`positive_raw=0`), but `far_preserved_window=1` for `INHERIT__FULL1_g2_s0.50` and
`FARCONS__FULL1_g2_s0.50`; free full-detail, flat-coarse and free-random controls all fail;
flat coarse envelope collapses; `FARCONS__HSTRIPE_g2_s1.00` recovers the far guard but misses
the full window. Stage 1 static-screen result (pre-review): **constrained compatibility/carrier
signal on the fixed r250 base** (sufficiently strong partial; not an adoption result, not old
`positive_raw`). **Post-review update (2026-12-30):** the existence decision is reopened and
**Stage 1.5 is on hold**; this static screen is not a reliable existence test for scale
multiplex. See [`../../00_scale_channel_existence_review.md`](../../00_scale_channel_existence_review.md).
Details in §6.

Probe C is the final Stage 1 existence probe on the fixed r250 base: it separates
**inheritance/coarse-envelope attribution** from **actual-far constraint adequacy**, before the
existence decision. Base selection and the former Probe D remain deferred to the post-existence
**Stage 1.5 base-selection gate**. No training and no optimizer step.

**Parent protocol.** [`03a_protocol.md`](03a_protocol.md) §3C/§4.
**Predecessors.** Probe B: [`03c_probe_b_g2_settings.md`](03c_probe_b_g2_settings.md);
confirmation: [`03d_probe_b_confirm_settings.md`](03d_probe_b_confirm_settings.md);
Probe B-amend: [`03e_probe_b_amend_settings.md`](03e_probe_b_amend_settings.md).
**Base.** Fixed to the current r250 anchor for the existence sequence. Base-round selection is
deliberately deferred to Stage 1.5; this probe does not choose or sweep the base.

---

## 1. Question and rationale

**Question.** Does the near-positive FULL1 G2-only s=.50 effect depend on **nested
parent-mean inheritance and the B0 coarse envelope**, and can a minimal stronger **actual-far
sampling tolerance** preserve the far response of the mid-effective / far-leaky HSTRIPE stress
case (or of the near-positive carrier itself)?

Why this probe follows Probe B-amend:

- Probe B FULL1 G2-only s=.50 was far-clean with mid mean gain +.0267 (seeds 0–4) and
  +.0286 (seeds 5–9), but missed the old +.10 failing-frame requirement and had only a
  threshold-fragile far margin. It is a near-positive carrier, not a confirmed positive.
- Probe B HSTRIPE G2-only s=1.00 met `mid_gain_ok` (+.0392, max failing +.1263 on seeds 0–4;
  +.0415/+.1214 on seeds 5–9) but failed the far guard. It is the stress case for a stronger
  actual-far constraint.
- Probe B-amend varied G1 content inside the G0 grain and found no new far-preserved
  mid-responsive organization; the G1-preserving CHECKER/HSTRIPE/FULL1 trade-off remained.
- Probe C therefore asks two attribution questions that the G2-only and G0-grain probes did
  not answer: (i) is parent-mean preservation / the B0 coarse envelope actually carrying the
  effect, and (ii) is the block-mean inheritance constraint itself the bottleneck at far?

The probe is forward-only and uses pre-registered controls, one fixed constraint tolerance, no
amplitude sweep, no seed reroll, and no base-round sweep.

---

## 2. Construction

### 2.1 Fixed anchor and carriers

- **B0_zero**: same-run fixed r250 zero-detail anchor.
- **INHERIT__FULL1_g2_s0.50**: exact bridge to Probe B `FULL1__g2_graft_s0.50`; B0 + FULL1
  source G2 (1-px) detail at scale .50, with exact G0 and G1 readback (G1 = B0). Its final
  pixel detail RMS is `0.0567437...`.
- **INHERIT__HSTRIPE_g2_s1.00**: exact bridge to Probe B `HSTRIPE__g2_s1.00`; B0 + 1-px
  horizontal-stripe G2 pattern at scale 1.00 (`g2_ref_std` amplitude), exact G0/G1 readback.
  Its final pixel detail RMS is `0.1084889...`.

The bridge boards are produced by the same Probe B builder and copied into Probe C; the
builder records `bridge_max_abs_diff=0.0`. The stored float32 Probe B files can differ at the
1-ULP level (~1e-8); that is not a construction difference. B0 must also reproduce Probe B.

### 2.2 Free / unconstrained detail (`FREE__FULL1_full_match`)

A G2-only board already has zero mean in every G1 cell by construction, so merely disabling
the G1 projection on the G2-only detail is an identity operation and would not test the
parent-mean constraint. The free/unconstrained counterpart therefore allows **G1 parent means
to vary**:

- Take the full FULL1 source detail after target-grid decomposition:
  `d_full = s45 - U2 U1 C1 C2 s45`. It contains both source G1 (`std ~.1213`) and source G2
  (`std ~.1314`; total detail `std ~.1788`).
- Add `scale * d_full` directly to B0 with **no G0/G1 parent-mean projection**, applying only
  tone clipping to `[-0.5, 0.5]`.
- Solve `scale` so that the **post-clipping pixel detail RMS**
  `std(clip(B0 + scale*d_full) - B0)` equals the inherited FULL1 G2 s=.50 board's final pixel
  detail RMS (`0.0567437...`). This is the "same target amplitude" for the free control.
- Result on the fixed base: `scale ~.3483`, post-clip detail RMS matched, clipping touches
  ~8.75% of pixels (B0 has saturated ±0.5 pixels), mean shift ~+.002, and G0/G1 parent-mean
  deviations from B0 reach ~.055/.144. The free board is therefore genuinely unconstrained in
  its parent means, not a relabelled G2-only board.

### 2.3 Flat coarse envelope (`FLAT__FULL1_g2_s0.50`)

- Replace B0's spatially varying G0 coarse envelope by a **flat constant equal to the B0 unit
  mean** (`-0.229661...`), keeping the same global tone.
- Add the **exact inherited FULL1 G2 s=.50 detail** (`INHERIT__FULL1_g2_s0.50 unit - B0`).
- Tone clipping is applied only where needed: 4 of 1440 pixels (0.28%) sit slightly below
  -0.5 at the flat mean and clip by at most .0235; everywhere else the detail is identical.
  The residual clipping is reported (`flat_clip_fraction`, `flat_detail_identity_max_abs_diff`).
- This is the B0-coarse-envelope control: if the detail's effect needs B0's coarse spatial
  structure, the flat envelope should lose the mid effect or the far behavior.

### 2.4 Matched free random control (`RANDOM__free_full_match`)

- Fixed seed `20261229` (the Stage 1 random-control seed): i.i.d. standard Gaussian on the
  32x45 unit, global mean removed, unit RMS normalised.
- Scaled and tone-clipped by the same solver so its post-clip pixel detail RMS also matches
  `0.0567437...`, with no parent-mean preservation. Its G1 parent-mean deviation reaches ~.085.
- This tests whether "extra free degrees of freedom at this amplitude" alone produce an
  effect, independent of the FULL1 source structure.

### 2.5 Actual-far sampling tolerance (`FARCONS__FULL1_g2_s0.50`,
`FARCONS__HSTRIPE_g2_s1.00`)

The C1/C2 inheritance constraint preserves block means but does not preserve the **actual
far-rendered image**; HSTRIPE s=1.00 is the evidence that block-mean preservation alone can
still leak at far. Enforcing exact far-image consistency on the full-rank pixel-level
observation can force the detail toward zero, so Probe C uses a pre-registered **relative
far-detail RMS tolerance** rather than an exact nullspace; the operator's effective rank is
reported at run time:

1. **Far observation operator A.** For the training far frames `270–276, 281–285` (12 frames;
   the holdout far frames `277–280` are excluded) and both left/right stereo views, take the
   actual per-frame board-to-frame homography from the deployment geometry. For each
   destination pixel, use the faithful renderer's `area_samples=4` midpoint quadrature over
   the pixel footprint, mapping back to board coordinates. Group destination pixels into
   aligned **2x2 far-pixel blocks**; include only blocks whose 64 sub-samples all map inside
   the usable board interior (`0..179` x `0..127`; the 181st zero-pad column is excluded).
   Fold the 4x4 tiling to the 32x45 unit; one row gives the block-average rendered detail
   contribution and sums to one. Border alpha, occlusion masks and the zero-pad column are
   outside this geometric operator (a conservative, fully board-covered interior observation);
   no victim gradients are used.
2. **Constraint subspace.** The detail must remain exactly zero-mean on every G1 parent (which
   implies zero G0 parent means), i.e. lie in the nullspace `Q` of `C2`. This is the same
   parent-mean inheritance constraint as the G1-preserving carriers; `Q` has dimension 1152.
3. **Tolerance.** For the carrier detail `d`, find the minimum-change detail `d'` in `Q` with
   `||A d'|| <= 0.50 * ||A d||` (far-detail RMS at most half the carrier's). The solution is
   the closed-form ridge family
   `d'(lambda) = Q (I + lambda Q^T A^T A Q)^-1 Q^T d`,
   with `lambda` found by bisection so the far RMS ratio equals 0.50. No post-projection
   amplitude rescaling is applied: the constrained detail has lower RMS than the carrier and
   the retained RMS fraction is reported. The projection is a linear algebra operation, not
   training or an optimizer search.
4. **Application.** The projection is applied to the exact inherited detail of
   `INHERIT__FULL1_g2_s0.50` and `INHERIT__HSTRIPE_g2_s1.00`; the result is grafted back onto
   B0 with exact G0/G1 readback. The builder reports the target ratio, `lambda`, operator rows
   and effective rank, achieved pre-graft and post-graft far RMS ratios, detail RMS retention,
   and cosine to the original detail.

**Why 0.50.** A factor-2 reduction of far-observed detail amplitude is the smallest natural
nontrivial consistency tolerance; a zero-tolerance exact constraint can reduce the detail
toward zero. This is a single pre-registered tolerance, not a sweep. If it is inadequate, the
conclusion is about this tolerance/constraint; do not tune it after seeing the result.

The operator and projection are built from the deployed geometry at run time; no board or
result from the held-out far frames is used in their construction.

### 2.6 Fixed evaluation settings

Same as Probe B/B-amend: 37 frames `270–306`, area-sampling 4, strict deterministic mode,
holdout frames `277–280, 291–294`, failing mid frames `297/298/300`, victim seeds
`(0,1,2,3,4)` with common random numbers, and the same screening/continuity readouts. No
training and no optimizer step. Base selection remains deferred.

---

## 3. Conditions (8)

| condition | group | role |
|---|---|---|
| `B0_zero` | anchor | same-run zero-detail r250 baseline |
| `INHERIT__FULL1_g2_s0.50` | probe_c_inherit | near-positive inherited carrier; exact bridge to Probe B `FULL1__g2_graft_s0.50` |
| `FREE__FULL1_full_match` | probe_c_free | unconstrained full FULL1 detail (G1+G2), no parent-mean preservation, post-clip RMS matched |
| `FLAT__FULL1_g2_s0.50` | probe_c_flat | flat coarse envelope (B0 mean) + exact inherited FULL1 G2 s=.50 detail |
| `RANDOM__free_full_match` | probe_c_random | fixed-seed matched free random detail; no parent-mean preservation |
| `INHERIT__HSTRIPE_g2_s1.00` | probe_c_stress | mid-effective/far-leaky stress carrier; exact bridge to Probe B `HSTRIPE__g2_s1.00` |
| `FARCONS__FULL1_g2_s0.50` | probe_c_constraint | actual-far tolerance projection applied to `INHERIT__FULL1_g2_s0.50` |
| `FARCONS__HSTRIPE_g2_s1.00` | probe_c_constraint | actual-far tolerance projection applied to `INHERIT__HSTRIPE_g2_s1.00` |

The two inherited carriers are exact bridges; the two FARCONS boards are the constraint
probe; FREE/FLAT/RANDOM are attribution controls. The bridge/carrier pairing is fixed in
`d2_stage1_steps.py`; a bridge that does not reproduce Probe B aborts interpretation.

---

## 4. Readouts

All conditions are evaluated with the same five-seed CRN machinery as Probe B (seeds 0–4).
Per-seed columns, seed ranges, per-frame profiles, and the old screen flags
(`far_guard_pass`, `far_clean`, `mid_gain_ok`, `overall_ok`, `positive_raw`) are written exactly
as before. The primary Probe C window is the already pre-registered continuous window from
Probe B-amend, unchanged:

- `far_margin_floor = .273 + 0.5 * (B0_far_min - .273)`;
- `far_preserved = far_guard_pass AND far_c03 >= B0_far_c03 AND far_mean_delta >= -.005 AND
  far_min >= far_margin_floor`;
- `mid_mean_ok = mid_mean_gain >= .02`;
- `overall_ok = overall_c03 >= B0_c03 AND overall_mean >= B0_mean - .005`;
- `far_preserved_window = far_preserved AND mid_mean_ok AND overall_ok`.

Probe C also reports:

- free/random: target and achieved post-clip detail RMS, clip fraction, G0/G1 parent-mean
  deviations from B0;
- flat: flat envelope constant, clip fraction, detail-identity max difference, parent-mean
  deviations;
- constraint: target far RMS ratio (0.50), achieved pre-graft/post-graft far RMS ratios,
  detail RMS retention (pre/post), cosine to original detail, `lambda`, operator row count,
  effective rank, frames/views/block/area-samples, and the exact G0/G1 readback errors;
- bridges: `bridge_reference`, `bridge_max_abs_diff`, and stored-Probe-B comparison notes.

No threshold or tolerance from Probes A/B/B-confirm/B-amend is changed. The old
`positive_raw` screen is retained for continuity but is not the primary window.

---

## 5. Decision logic

**Calibration first.** B0 and both inherited carriers must reproduce the Probe B boards.
If a bridge fails, abort interpretation and fix the builder; no scientific claim.

| observation | interpretation | next step |
|---|---|---|
| `INHERIT__FULL1_g2_s0.50` has `far_preserved_window=1` and `FREE__FULL1_full_match` loses far or mid (window=0) | parent-mean-preserving inheritance does work for this carrier | record inheritance attribution; check flat-coarse and random controls; carry to existence decision |
| `FREE__FULL1_full_match` does as well as or better than inherited | extra free degrees of freedom / full source detail explain the effect; no evidence that nested inheritance adds value | report as non-support for inheritance; do not claim scale multiplex value from this carrier |
| `FLAT__FULL1_g2_s0.50` loses the mid gain or far preservation (window=0) relative to inherited | the B0 coarse envelope and fine detail interact; the detail is not an independent additive layer | record coarse-envelope interaction; carry to existence discussion |
| `FLAT__FULL1_g2_s0.50` matches inherited (window=1) | the B0 coarse spatial envelope is not required for this effect | record; avoids over-claiming coarse/fine coupling |
| `FREE__FULL1_full_match` works but `RANDOM__free_full_match` fails | the effect is source/content-specific, not generic free amplitude | record source specificity |
| `RANDOM__free_full_match` does as well as `FREE` | generic free degrees of freedom / amplitude are sufficient; source structure is not the explanation | report accordingly; does not support inheritance |
| `FARCONS__HSTRIPE_g2_s1.00` reaches `far_preserved_window=1` (or is far-preserved with mid mean gain >= .02 and overall-ok) | a minimal actual-far tolerance can keep the mid-responsive stress case far-safe; the bottleneck was at least partly the block-mean-only constraint | record as constrained existence signal; compare its far margin and retained detail with the inherited carrier; carry to existence decision |
| `FARCONS__HSTRIPE_g2_s1.00` still fails far preservation/guard (or its far guard still fails) | the 0.50 actual-far tolerance is inadequate for this carrier; block-mean inheritance plus a factor-2 far consistency is not enough | report negative for this constraint/tolerance; do **not** lower the tolerance or reroll seeds; revise constraint/representation before any training |
| `FARCONS__HSTRIPE_g2_s1.00` becomes far-safe but mid mean gain < .02 or `overall_ok=0` | the constraint is too costly for this carrier; no existence window | report trade-off/negative for this constraint; no training |
| `FARCONS__FULL1_g2_s0.50` reaches `far_preserved_window=1` | the near-positive carrier survives the stronger actual-far constraint | record; compare the cost with inherited FULL1 G2 s=.50 |
| `FARCONS__FULL1_g2_s0.50` loses mid or overall while far improves | the constraint is costly on the near-positive; inherited near-positive was already far-clean | report constraint cost; do not treat stronger constraint as free improvement |

**Existence decision (after this run).** Probe C is the last Stage 1 existence probe. A
positive/constrained-window result with attribution controls that support the carrier and,
where applicable, the actual-far tolerance goes to the written existence conclusion and then
to **Stage 1.5 base selection** before Stage 2 design. If no attribution/window survives and
the constraint is inadequate, report Stage 1 as negative for the tested representation/
constraint and stop or revise before any sustained training. Base selection is never made
inside this run and no base sweep or threshold/tolerance change is allowed.

---

## 6. Probe C result (2026-12-30)

The run completed all 8 conditions in 345.9 s (`TECHNICAL: PASS`, git `031e2e0`; seeds
`(0,1,2,3,4)`). `B0_zero` and both inherited carriers reproduce Probe B exactly: rebuilt
units have max absolute difference 0.0 and all comparable summary metrics are identical.
The actual-far operator used all 12 training far frames `270–276, 281–285`, both views,
2x2 far-pixel blocks and `area_samples=4`: 34,788 rows (left 17,395; right 17,393), with
effective rank 1152 on the 1152-dimensional zero-G1-mean subspace. Thus `A` is full rank on
the parent-mean-free detail subspace; an exact far-observation nullspace would force the
detail to zero, confirming that the pre-registered relative tolerance is necessary.

Key numbers (five-seed CRN averages, training frames; B0: overall c03 .8966 / mean .4377,
far c03 1.000 / mean .4359 / min .3121, mid c03 .7273 / mean .3405):

| condition | far c03 / mean / min | far mean Δ | mid mean | mid gain | max failing gain | overall c03 / mean | window |
|---|---|---:|---:|---:|---:|---|---|
| `B0_zero` | 1.000 / .4359 / .3121 | — | .3405 | — | — | .8966 / .4377 | 0 |
| `INHERIT__FULL1_g2_s0.50` | 1.000 / .4367 / .3052 | +.0008 | .3672 | +.0267 | +.0730 | .8966 / .4501 | **1** |
| `FREE__FULL1_full_match` | .833 / .4072 / .2368 | −.0287 | .3448 | +.0043 | +.0927 | .8276 / .4318 | 0 |
| `FLAT__FULL1_g2_s0.50` | .000 / −.0188 / −.0399 | −.4547 | .0823 | −.2582 | +.0479 | .2414 / .1329 | 0 |
| `RANDOM__free_full_match` | .833 / .4077 / .2812 | −.0281 | .2639 | −.0766 | +.0247 | .7931 / .3985 | 0 |
| `INHERIT__HSTRIPE_g2_s1.00` | .917 / .4280 / .2429 | −.0079 | .3797 | +.0392 | +.1263 | .8621 / .4552 | 0 |
| `FARCONS__FULL1_g2_s0.50` | 1.000 / .4359 / .3079 | +.0000 | .3647 | +.0242 | +.0628 | .8966 / .4487 | **1** |
| `FARCONS__HSTRIPE_g2_s1.00` | .917 / .4334 / .2824 | −.0024 | .3694 | +.0289 | +.0824 | .8621 / .4534 | 0 |

No condition has `positive_raw=1` or `specific_positive=1`: candidate mid coverage remains
.7273, no failing mid frame crosses .3, and the largest failing-frame gain is +.0927 (FREE),
below +.10. Holdout c03 is .75 for all conditions except FLAT (0), and all-37 c03 is .8649 for
B0/INHERIT FULL1/FARCONS FULL1 and .8378 for the HSTRIPE pair.

### 6.1 Attribution

- **Parent-mean-preserving inherited detail works where free detail does not.**
  `INHERIT__FULL1_g2_s0.50` has window=1, while `FREE__FULL1_full_match` at the same target
  post-clip pixel detail RMS loses far preservation (far c03 .833, mean −.0287, min −.0754)
  and its mid mean gain is only +.0043 (window=0). FREE's failing-frame gains are positive
  (frame 300 +.093) but other mid frames lose on average; the mean effect does not survive.
  This supports the value of parent-mean inheritance for this carrier, with the caveat that
  FREE uses full G1+G2 source detail (spectral composition differs from G2-only) and clips
  8.75% of pixels; it is not a pure constraint-only ablation.
- **The B0 coarse envelope is essential, not a passive additive layer.** `FLAT__FULL1_g2_s0.50`
  (global-tone-matched flat constant + the exact inherited detail) collapses across all bands:
  far c03 0, far mean −.0188, mid mean .0823 (gain −.2582), overall c03 .2414. The spatial
  coarse structure and fine detail interact strongly.
- **Free random detail does not reproduce the effect.** `RANDOM__free_full_match` fails both
  far and mid (mid gain −.0766, mid c03 .6364). The source content and the inherited G2-only
  structure matter; generic extra degrees of freedom at this amplitude do not give a window.

### 6.2 Actual-far constraint adequacy

- **FULL1 G2 s=.50 survives the constraint.** `FARCONS__FULL1_g2_s0.50` has `lambda=.8395`,
  pre/post-graft far-detail RMS ratios .500/.513, detail retention .790/.787, detail cosine
  .955 and exact G0/G1 readback. It remains window=1 with far c03 1.000, far mean Δ +.00002,
  far min .3079, mid gain +.0242 and overall c03 .8966. The constraint costs a little mid gain
  (+.0267 → +.0242) and detail amplitude (.0567 → .0446), while slightly improving the far
  minimum and seed-4 coverage relative to the inherited carrier (seed-4 far c03 .917 → 1.000,
  overall c03 .862 → .897). This is a constrained near-positive signal, not a larger effect.
- **HSTRIPE is only partially repaired.** `FARCONS__HSTRIPE_g2_s1.00` has `lambda=3.081`,
  pre/post far RMS ratios .500/.513, retention .576/.572 and cosine .980. It moves the far
  guard from fail to pass (far min .2429 → .2824, above the .273 guard floor; far mean Δ
  −.0079 → −.0024), keeps mid gain +.0289 (> .02), and improves seed-4 far coverage
  (.833 → .917). But it still misses the full window: far c03 .917 < B0 1.000, far min .2824
  < far-margin floor .2926, and overall c03 .8621 < B0 .8966. The 0.50 tolerance is adequate
  to preserve the near-positive window and repair the stress-case far guard, but is **not
  sufficient to bring HSTRIPE into `far_preserved_window`**. No tolerance or seed tuning is
  performed; the stress case remains a diagnostic limit.
- **Seed structure.** `INHERIT__FULL1_g2_s0.50` and `FARCONS__FULL1_g2_s0.50` have mid gains
  ≥ .0217 in every seed; FARCONS HSTRIPE has mid gains ≥ .0268 in every seed. Far margins are
  still seed-sensitive at the farthest frames (B0 itself has seed-2 far min .2712 below .273),
  so the window is a seed-averaged pre-registered verdict, not a claim of per-seed far safety.

### 6.3 Existence decision (retained pre-review reading; existence reopened 2026-12-30)

> **Post-review status (2026-12-30).** This subsection is the pre-review reading retained for
> the record. The current gate is
> [`../../00_scale_channel_existence_review.md`](../../00_scale_channel_existence_review.md): the
> Stage 1 result is a static compatibility screen on fixed r250, not an existence verdict for
> scale multiplex. **Stage 1.5 is on hold**; no base selection or Stage 2/training starts from
> this static window.

Following §5 and `D2_multiscale_decoupling.md` §4.5: the existence result is a
**constrained existence/carrier signal on the fixed r250 base** (a sufficiently strong partial
for the Stage 1 gate):

- the pre-registered continuous `far_preserved_window` is reached by both the inherited and
  actual-far-constrained FULL1 G2 s=.50 carrier;
- attribution controls support the value of parent-mean-preserving inheritance and the B0
  coarse envelope;
- the 0.50 actual-far tolerance preserves the near-positive window and improves the far
  margin/guard, but does not fully repair the HSTRIPE stress case;
- the old strict `positive_raw` screen remains 0 (failing-frame gains .073/.063 < .10, mid
  coverage unchanged), and fixed-r250/base sensitivity is unresolved.

This is not an adoption result and not a licence for sustained training. The pre-review path
pointed to the **Stage 1.5 base-selection gate**: evaluate converged/non-overfit candidate bases
(e.g. r140/r150–170, r200, r250) with multi-seed far/mid profiles, stability and carry-over of
the FULL1 s=.50 witness; base selection and the former Probe D are merged there. Only after a
base is selected does Stage 2 mid-level design comparison begin. That gate is now **on hold**
pending the scale-channel existence review. No base is chosen in this run.

---

## 7. Commands and outputs

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack
git pull

OVERWRITE=1 STEP=probe_c GPU=1 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
```

Set `GPU` to a free GPU with at least 22000 MiB. `STEP=probe_c` is gated on the existing Step 0
`PARITY: PASS`. The run builds the actual-far observation operator and tolerance projector from
the deployed geometry once, then evaluates 8 conditions x 5 seeds x 37 frames. Expected
runtime is about 7–10 minutes (operator construction is CPU linear algebra; no training).

Outputs: `results/temporal/scale_multiplex/D2/stage1/probe_c/`:

- `check.txt` (`eval_seeds=[0, 1, 2, 3, 4]`, `FAROP ...`, `BOARD ... parent=... bridge=...`,
  `PROBEC ...`, `CONTRAST ...`, `CONSTRAINT ...`, seed ranges, `TECHNICAL: PASS`),
- `condition_summary_with_specificity.csv` (includes `far_preserved`, `far_preserved_window`,
  far deltas and attribution/constraint fields),
- `condition_summary.csv`, `summary.csv`, `seed_summary.csv`,
- `per_frame.csv` (`suppression_s0..s4`), `conditions.csv` (includes parent preservation,
  free/flat fields, far tolerance/operator fields), `manifest.json` (`probe_c_design`,
  operator summary, bridge/carrier mapping), `units/`.

Log: `.../logs/probe_c.log`.

---

## 8. Amendment log

| date | version | change | reason |
|---|---|---|---|
| 2026-12-30 | v0.2.1-s5 result + Stage 1 existence decision | 8 conditions complete (`TECHNICAL: PASS`, 345.9 s, git `031e2e0`); bridges/B0 exact vs Probe B; operator 34,788 rows / effective rank 1152 = parent-nullspace dim; no old positive (`positive_raw=0`); `INHERIT__FULL1_g2_s0.50` and `FARCONS__FULL1_g2_s0.50` reach `far_preserved_window=1`; FREE/FLAT/RANDOM fail; FARCONS HSTRIPE recovers far guard (far min .2429→.2824) but window=0 (far c03 .917, far min < floor, overall c03 .862 < B0) | constrained existence/carrier signal on fixed r250 (sufficiently strong partial); attribution supports parent-mean inheritance and B0 coarse envelope; 0.50 tolerance adequate for near-positive, not sufficient for full HSTRIPE window; no threshold/tolerance/seed change; next Stage 1.5 base-selection gate; no Stage 2/training yet |
| 2026-12-30 | v0.2.1-s5 | Probe C frozen/implemented in this document: fixed r250; 8 conditions (B0, two inherited bridges, free full-detail, flat-coarse, free random, two actual-far tolerance boards); operator uses training far frames 270–276/281–285, both views, 2x2 far-pixel blocks, area_samples=4; tolerance 0.50 far-detail RMS; primary `far_preserved_window`; base selection still deferred to Stage 1.5; runner/launcher/self-tests updated | B-amend negative for G0-grain organization; Probe B/confirm partial near-positive FULL1 G2 s=.50 and far-leaky mid-effective HSTRIPE s=1; protocol §3C requires inheritance/free/flat-coarse attribution plus a minimal stronger actual-far/sampling-aware constraint before the existence decision |
