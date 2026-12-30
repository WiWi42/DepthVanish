# D2 Stage 1 — Probe B-amend: G0-grain microtexture organization: settings (v0.2.1-s4)

**Status (2026-12-29; result 2026-12-30).** Frozen before the run; **completed on 2026-12-30**
(`TECHNICAL: PASS`, 8 conditions, 349.9 s). Result: **no G0MICRO organization reaches
`far_preserved_window`**; the exact bridges reproduce Probe B, the reference FULL1 G2 s=1.00
passes the window as calibration, and the four new G1-varying organizations fail both far and
mid. This is negative for the tested G0-grain microtexture organization angle; details in §6.
No threshold was changed; the next step was Probe C (frozen in
[`03f_probe_c_settings.md`](03f_probe_c_settings.md)), which has now
completed with a static-screen result (03f §6). **Post-review (2026-12-30): existence
reopened and Stage 1.5 on hold**; see
[`../../00_scale_channel_existence_review.md`](../../00_scale_channel_existence_review.md).

This is the new existence angle approved after Probe B and its confirmation: **within a fixed
coarse grain, the 1-px texture can be organized in different ways; the question is whether any
organization preserves the actual far response while improving the mid response.**

**Parent protocol.** [`03a_protocol.md`](03a_protocol.md).
**Predecessors.** Probe B: [`03c_probe_b_g2_settings.md`](03c_probe_b_g2_settings.md);
confirmation: [`03d_probe_b_confirm_settings.md`](03d_probe_b_confirm_settings.md).
**Base.** Fixed to the current r250 anchor for the existence sequence. Base-round selection is
deliberately deferred to the post-existence **Stage 1.5 base-selection gate**; this probe does
not choose or sweep the base. No training.

---

## 1. Question and rationale

**Question.** Holding the current r250 B0 base and a fixed G0 coarse grain (4x5 board px) fixed,
can different organizations of 1-px fine texture inside each grain preserve the actual far
response and produce a useful mid response?

Why this probe is added now:

- Probe B's CHECKER and HSTRIPE had identical RMS and block means, yet very different far
  behavior (CHECKER far-safe; HSTRIPE leaked). So **texture organization** is a first-class
  variable, not a detail of the amplitude or scale sweep.
- The existing G2-only construction required each G1 cell mean to remain exactly B0. Probe
  B-amend keeps the **G0** coarse grain exact but lets G1 vary inside each G0 grain. This tests
  whether microtexture organized inside the coarse grain can give a stronger mid response while
  actual far sampling remains preserved.
- In line with the revised sequence, base selection (including the possible r250 late-round
  overfitting concern; r140/r200/r250 candidate rounds) is discussed **after** the existence
  probes, before design. This run stays on r250 so that the organization question is not mixed
  with the base question.

The probe is exploratory: it uses a fixed amplitude, no amplitude sweep, no seed reroll, and no
base-round sweep. Its primary criterion is a pre-registered far-preservation + mid-mean window
rather than the old binary `positive_raw` screen; the old screen flags are still computed and
reported for continuity.

---

## 2. Construction

- **Base grain.** G0 cells are 4x5 board px (8x9 = 72 grains) on the 32x45 target unit. The G0
  block values of B0 are preserved exactly.
- **Microtexture.** 1-px patterns on the 32x45 target grid, projected to zero mean inside every
  G0 grain and normalised to unit RMS. The patterns are global periodic organizations; they are
  then decomposed at G1/G2:
  `w1_g1 = C2(pattern)`, `w2_pix = pattern - U2(w1_g1)`.
- **Graft.** The existing inherited graft projection is called with `(w1_g1, w2_pix)` at scale
  `g2_ref_std`: the source mean G2 RMS from Probe B (`0.136494...`), the same pre-projection
  amplitude convention as Probe B's structured s=1.00 boards. Thus the G0 readback is exact,
  while G1 is allowed to change inside each G0 grain. Actual post-projection detail RMS is
  recorded; it is ~.108–.113 across the six patterns.
- **Bridge / reference identities.**
  - `G0MICRO__checker` is the same organization/amplitude as Probe B `CHECKER__g2_s1.00`;
  - `G0MICRO__hstripe` is the same as `HSTRIPE__g2_s1.00`;
  - `REF__FULL1__g2_graft_s1.00` is the exact Probe B `FULL1__g2_graft_s1.00` board.
  The builder asserts max absolute unit difference <= `1e-6` for the two bridges and records
  the difference; local preflight gives 0.0 vs rebuilt Probe B boards (stored float32 files
  differ only at 1-ULP level).
- **Fixed settings.** Same anchor, same D0 source rounds, same 37 frames (270–306), area-sampling
  4, strict deterministic mode, training/holdout split and failing mid frames (297/298/300) as
  Probe B. Seeds are the base CRN list `(0,1,2,3,4)`, so bridge conditions can be compared
  directly with Probe B. No training and no optimizer step.

The G1 deviation from B0 (max abs over G1 cells) in block units is reported per organization:
checker/hstripe 0 (G2-only), vstripe ~.028, diag ~.068, mosaic2 ~.137, random ~.161. This spans
pure 1-px G2 organization to organizations that include increasing G1-level structure inside the
G0 grain.

---

## 3. Conditions (8)

| condition | group | role |
|---|---|---|
| `B0_zero` | anchor | same-run zero-detail r250 baseline |
| `G0MICRO__checker` | microtexture_g0 | 1-px checkerboard; exact bridge to Probe B `CHECKER__g2_s1.00` |
| `G0MICRO__hstripe` | microtexture_g0 | 1-px horizontal stripes; exact bridge to Probe B `HSTRIPE__g2_s1.00` (mid-effective / far-leaky reference) |
| `G0MICRO__vstripe` | microtexture_g0 | 1-px vertical stripes; small G1 component inside G0 |
| `G0MICRO__diag` | microtexture_g0 | diagonal bands (period 4); moderate G1 component |
| `G0MICRO__mosaic2` | microtexture_g0 | 2x2 block checker; larger G1 component |
| `G0MICRO__random` | microtexture_g0 | fixed-seed matched random microtexture control; largest G1 component |
| `REF__FULL1__g2_graft_s1.00` | reference_g2 | exact Probe B near-positive FULL1 G2-only reference (calibration, not a new organization) |

The six G0MICRO patterns are the pre-registered organization set. `G0MICRO__random` is the
matched random control; `REF__FULL1__g2_graft_s1.00` is a calibration reference. `G0MICRO__checker`
and `G0MICRO__hstripe` double as exact bridges to Probe B; they are not counted as new
organizations if they merely reproduce the Probe B results, although their `far_preserved_window`
status is reported.

---

## 4. Readouts and pre-registered window

All conditions are evaluated with the same five-seed CRN machinery as Probe B (seeds 0–4);
per-seed columns, seed ranges and the old screen flags (`far_guard_pass`, `far_clean`,
`mid_gain_ok`, `overall_ok`, `positive_raw`) are written exactly as before.

Because the old binary far-clean flag is threshold-fragile (B0 itself moved across the 0.3 line
between seed sets), Probe B-amend additionally freezes these continuous/far-margin readouts:

- **far-guard floor** = `.273` (unchanged).
- **far-margin floor** = `.273 + 0.5 * (B0_far_min - .273)`: a candidate may consume at most half
  of the base's far minimum margin above the guard.
- **far_mean_delta** = candidate training far mean - same-run B0 training far mean.
- **far_min_delta** = candidate training far min - same-run B0 training far min.
- **far_preserved** = `far_guard_pass` AND `far_c03 >= B0_far_c03` AND
  `far_mean_delta >= -.005` AND `far_min >= far_margin_floor`.
- **mid_mean_ok** = training mid mean gain >= `.02`.
- **overall_ok** = unchanged (overall c03 >= B0; overall mean >= B0 - .005).
- **far_preserved_window** = `far_preserved` AND `mid_mean_ok` AND `overall_ok`.

The `.005` far-mean tolerance is the same numerical tolerance already used for overall mean;
the half-margin rule is a pre-registered bound on worst-frame erosion, not a post-hoc tuning of
Probe B's old screen. In addition, report per-frame mid/far profiles, failing-frame gains
(297/298/300), mid coverage, overall/all-37/holdout metrics, and the old `mid_gain_ok`
(+.10 failing-frame requirement) for continuity. No threshold is lowered or changed for older
Probe B results.

---

## 5. Decision logic

| observation on the G0MICRO organizations | interpretation | next step |
|---|---|---|
| At least one G0MICRO organization (excluding random/reference) has `far_preserved_window=1` | a far-preserved, mid-responsive microtexture organization exists at the 1-px scale inside the fixed G0 grain | carry the organization result into Probe C (inheritance/constraint attribution) and the existence discussion; compare `mid_gain_ok`/failing-frame gains and G1 deviation |
| No organization has the window, but an organization has `far_preserved=1` and positive mid mean gain (or improves failing frames without crossing the window) | partial organization signal / trade-off | record as partial; Probe C / constraint question; no base selection/design yet |
| Organizations with larger G1-level content gain mid response but lose far preservation | organization-dependent mid/far trade-off | Probe C: test stronger actual-far / sampling-aware constraint before design |
| All new organizations fail far preservation and/or have no mid response | no G0-grain organization window in this minimal set | report negative for this angle; revise constraint/representation; do not lower thresholds or reroll seeds |
| A bridge/reference board does not reproduce the expected Probe B board | construction error | abort interpretation and fix the builder; no scientific claim |

No seed rerolls, amplitude sweeps, base-round sweeps, or post-hoc threshold changes after seeing
the result. Base selection remains in Stage 1.5, after the existence conclusion; Probe C comes
after B-amend and before the existence decision.

**Observed outcome.** The result falls in the fourth row: all four new organizations fail
far preservation and/or have no positive mid response; none reaches `far_preserved_window`.
The reference FULL1 G2 s=1.00 is the only condition with `far_preserved_window=1`, showing that
the window is not vacuously strict; it is a calibration reference, not a new organization.

---

## 6. Probe B-amend result (2026-12-30)

The run completed all 8 conditions in 349.9 s (`TECHNICAL: PASS`, git `af5dd09`; local synced
copy `results/temporal/scale_multiplex/D2/probe_b_amend/`; server output path
`.../D2/stage1/probe_b_amend/`). Seeds are 0–4. All three bridges are exact: the
`G0MICRO__checker`, `G0MICRO__hstripe` and `REF__FULL1__g2_graft_s1.00` units have max absolute
difference 0.0 from the corresponding Probe B units, and all their summary metrics equal Probe
B's to floating-point precision; B0 also reproduces Probe B's B0 exactly.

Key numbers (five-seed CRN averages, training frames; B0: overall c03 .8966, overall mean
.4377, far c03 1.000, far mean .4359, far min .3121, mid mean .3405, mid c03 .7273):

| condition | G1 dev from B0 | far c03 / mean / min | mid mean gain | max failing gain | overall c03 / mean | far_preserved / window |
|---|---:|---|---:|---:|---|---|
| `B0_zero` | 0 | 1.000 / .4359 / .3121 | — | — | .8966 / .4377 | 1 / 0 |
| `G0MICRO__checker` (bridge) | 0 | 1.000 / .4361 / .3128 | +.0183 | +.0499 | .8966 / .4497 | 1 / 0 |
| `G0MICRO__hstripe` (bridge) | 0 | .9167 / .4280 / .2429 | +.0392 | +.1263 | .8621 / .4552 | 0 / 0 |
| `G0MICRO__vstripe` | .0279 | .8333 / .3812 / .2457 | −.1604 | +.0094 | .6897 / .3494 | 0 / 0 |
| `G0MICRO__diag` | .0682 | .9167 / .4287 / .2923 | −.0142 | +.0789 | .8276 / .4284 | 0 / 0 |
| `G0MICRO__mosaic2` | .1365 | .9167 / .3998 / .2739 | −.0656 | +.0622 | .8276 / .3942 | 0 / 0 |
| `G0MICRO__random` | .1608 | .7500 / .3606 / .2453 | −.0982 | +.0260 | .7241 / .3649 | 0 / 0 |
| `REF__FULL1__g2_graft_s1.00` | 0 | 1.000 / .4329 / .3005 | +.0325 | +.0926 | .8966 / .4504 | 1 / 1 |

Reading:

- **Bridge parity is exact.** The two pure G2 organizations and the FULL1 reference reproduce
  Probe B CHECKER/HSTRIPE/FULL1 s=1.00 exactly, and B0 reproduces B0. The construction and
  evaluation path are therefore sound.
- **No G0MICRO organization reaches the window.** The only non-B0 conditions with
  `far_preserved=1` are the checker bridge (mid mean gain +.0183 < .02) and the FULL1 reference
  (window=1, calibration). The hstripe bridge has `mid_gain_ok=1` and max failing +.1263, but
  fails far guard and overall_ok (`far_preserved=0`, window=0). All four new organizations fail
  far preservation and have negative mid mean gain.
- **G1-level variation inside G0 is not a free degree of freedom.** All four new organizations
  have nonzero G1 deviation (vstripe .028, diag .068, mosaic2 .136, random .161). They do not
  merely leak far; they can destroy the existing mid attack: mid mean gains are `−.160` (vstripe),
  `−.014` (diag), `−.066` (mosaic2), `−.098` (random); training mid c03 falls from .7273 to
  .3636/.6364/.6364/.5455; holdout c03 falls to .50/.75/.625/.625. The degradation is not
  monotonic in G1 deviation (vstripe is worst at mid despite the smallest G1 deviation), so the
  organization/geometry also matters, not just the amount of G1 content.
- **Far behavior also degrades.** Far mean deltas are `−.055` (vstripe), `−.007` (diag),
  `−.036` (mosaic2), `−.075` (random); far c03 drops to .833/.917/.917/.750. The worst-frame
  losses are concentrated at frames 270/271 (and 281 for random).
- **Only the known trade-off remains.** The G1-preserving checker is far-safe but weak mid;
  hstripe is mid-effective but far-leaky; the FULL1 reference is the old near-positive. No new
  organization improves on that trade-off, and no new far-safe mid-effective window appears.
  Old `positive_raw` remains 0 for every condition; hstripe has `mid_gain_ok=1` but
  `far_guard_pass=0`/`overall_ok=0`, so it is not a positive. No condition has
  `specific_positive=1` (`specific_positive_conditions=0`).

Decision (following §5): report **negative for the tested G0-grain microtexture organization
angle**. Do not add more G0 patterns, reroll seeds, or lower thresholds. The next step is the
pre-registered **Probe C** (attribution/constraint): use the G1-preserving FULL1 G2 s=.50
near-positive and HSTRIPE s=1.00 stress case to test inherited vs free/flat-coarse detail and a
minimal stronger actual-far/sampling-aware constraint. Probe C is now frozen in
[`03f_probe_c_settings.md`](03f_probe_c_settings.md) and has now completed
(03f §6): inherited and actual-far-constrained FULL1 G2 s=.50 reach `far_preserved_window=1`,
attribution controls fail, and FARCONS HSTRIPE recovers the far guard but not the full window.
Base selection and Probe D remain
deferred to Stage 1.5 after the existence decision. No sustained training. The negative does
not rule out all microtexture organizations: it says that relaxing G1 readback inside a G0 grain
in this pre-registered set does not produce a window, whereas the G1-preserving organizations
retain the previously observed trade-off.

---

## 7. Commands and outputs

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack
git pull

OVERWRITE=1 STEP=probe_b_amend GPU=1 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
```

Set `GPU` to a free GPU with at least 22000 MiB; use `OVERWRITE=1` only for the B-amend output
directory. `STEP=probe_b_amend` is gated on the existing Step 0 `PARITY: PASS`.

Outputs: `results/temporal/scale_multiplex/D2/stage1/probe_b_amend/`:

- `check.txt` (`eval_seeds=[0, 1, 2, 3, 4]`, `BOARD ... g1dev=... bridge=...`, `WINDOW ...`
  lines, seed ranges, `TECHNICAL: PASS`),
- `condition_summary_with_specificity.csv` (includes `far_preserved`,
  `far_preserved_window`, continuous far deltas),
- `condition_summary.csv`, `summary.csv`, `seed_summary.csv`,
- `per_frame.csv` (`suppression_s0..s4`), `conditions.csv` (includes `grain`,
  `microtexture_pattern`, `g1_deviation_from_b0_max`, bridge metadata), `manifest.json`,
  `units/`.

Runtime is expected to be about 10–15 minutes (8 conditions x 5 seeds; Probe B's 19 conditions
took 1210.4 s and the 10-condition confirmation took 1071.0 s). Log:
`.../logs/probe_b_amend.log`. No training.

---

## 8. Amendment log

| date | version | change | reason |
|---|---|---|---|
| 2026-12-30 | v0.2.1-s4 result | 8 conditions complete (`TECHNICAL: PASS`, 349.9 s); bridges exact vs Probe B; no G0MICRO organization reaches `far_preserved_window`; checker far_preserved but mid +.0183; hstripe mid_gain_ok but far guard fails; vstripe/diag/mosaic2/random all fail far and have negative mid gain; reference FULL1 window=1 calibration | negative for tested G0-grain microtexture organization angle; no threshold change/seed reroll; next Probe C; base selection still deferred to Stage 1.5 |
| 2026-12-29 | v0.2.1-s4 | froze Probe B-amend: fixed r250 base + G0 4x5 grain; 6 G0 microtexture organizations (checker, hstripe, vstripe, diag, mosaic2, random) at fixed pre-projection RMS `g2_ref_std`; 8 conditions incl. B0 and FULL1 G2 s=1.00 reference; seeds 0–4; new far-margin `far_preserved_window` readout; base selection and Probe D deferred to post-existence Stage 1.5 | user direction: add microtexture organization under actual far-sampling preservation to existence validation; defer base selection until after existence discussion; keep r250 fixed for now |
