# D2 Stage 1 — Probe B (G2-only scale probe): settings (v0.2.1-s2)

**Status (2026-12-29).** Frozen before the Probe B run; **completed on 2026-12-29**
(`TECHNICAL: PASS`, 19 conditions, 1210.4 s). No condition met the frozen positive screen
(`positive_raw=0`, `specific_positive=0`). The strongest signal is a **near-positive**
`FULL1` G2-only source graft at s=.50/1.00: far-clean and overall-ok, mid mean gain
+.0267/+.0325 (all five seeds positive), but the failing-frame max gain +.0730/+.0926 is
below the pre-registered +.10 component. FULL1 random controls and HSTRIPE leak far; CHECKER
is far-safe but its mid gain +.0183 is just below .02. See §5.1. Thresholds and screening
definitions are unchanged. The fresh-seed follow-up has also now run and is a reproducible
partial signal; see
[`03d_probe_b_confirm_settings.md`](03d_probe_b_confirm_settings.md) §6.

This is a focused subset of
[`03a_protocol.md`](03a_protocol.md) §3B (scale/visibility scan), motivated
by the Probe A result in [`03b_step0_probe_a_settings.md`](03b_step0_probe_a_settings.md) §3.5. It
tests the **G2-only (1-px) scale**, which was not covered by Probe A: Probe A tested G1-only
and G1+G2, and G1+G2 always included the far-visible G1 component.

**Parent protocol.** [`03a_protocol.md`](03a_protocol.md).
**Execution gate.** Probe B runs after Step 0 has printed `PARITY: PASS` (the launcher enforces
this); Probe A has already run and is negative for the tested graft/random space. No training.

---

## 1. Question and rationale

**Question.** Does a 1-px fine layer exist that is far-safe under the actual far forward and
produces a useful mid response, without relying on G1 (2–3 board px) detail?

Why G2-only is the missing test:

- Probe A's G1-only and G1+G2 grafts leaked far; the G1 component dominates the far visible
  scales. A 2–3 board-px G1 cell is about 0.8–1.9 image px at far (Z/Z_ref ≈ 0.39–0.65 image
  px per board px), while a 1-px G2 pixel is about 0.4–0.65 image px at far and about 0.7–1.2
  at mid. G2 is therefore the scale most likely to be effectively invisible at far while still
  resolvable at mid.
- Pilot r20 (G1) showed that a co-adapted fine detail can be far-safe and mid-effective; but
  it does not tell us whether generic G2 detail has a far-safe window. G2-only is a direct
  scale test that does not depend on optimization or on G1.
- The result is interpreted with the same pre-registered screening and seed-noise treatment
  as Probe A; no new threshold is introduced.

---

## 2. Construction

The target B0 hierarchy is fixed:

- `B0` is the 32×45 D3a r250 anchor, G0 8×9 (4×5 board px) piecewise constant.
- **G2-only** means: no G1 detail is added. The intermediate G1 state is the lift of B0
  (`B1 = U1 B0`), and only a 1-px G2 residual `w2` is added:
  `B2 = U2 B1 + w2`, with exact readback `C2 B2 = B1` and `C1 B1 = B0`.
- Source G2 residual: target decomposition of the horizontally resampled source unit (the
  same 32×36 → 32×45 bridge as Probe A), taking `w2_pix = d − U2 C2 d`. No G1 component is
  carried.
- Random G2 controls: zero-mean-per-G1 random pixel fields with RMS matched to
  `scale × source w2_pix_std`; fixed seed `20261229`; no G1 detail.
- Structured G2 patterns: checkerboard and horizontal stripe, each projected to zero mean per
  G1 cell and normalised to unit RMS before scaling. Their target RMS is
  `scale × mean(EQDP w2_pix_std, FULL1 w2_pix_std)` (the source RMS mean at s=1 is about
  `.1365`; the actual value is computed and recorded at run time).
- Every candidate is projected per G1 parent onto `[-0.5, 0.5]` with exact weighted-mean
  constraint, so values stay in bounds and G0/G1 readback stays exact.

Scales: `s ∈ {0.25, 0.50, 1.00}` (same coarse ladder as Probe A). Actual post-projection
detail std and readback errors are recorded for every condition.

---

## 3. Conditions (19)

| condition label | group | source/pattern | level | scales | notes |
|---|---|---|---|---|---|
| `B0_zero` | anchor | B0 | g0 | 0 | same-run baseline |
| `EQDP__g2_graft_s0.25` | graft_g2 | EQDP | g2 | .25 | B0 + source G2 residual only |
| `EQDP__g2_graft_s0.50` | graft_g2 | EQDP | g2 | .50 | as above |
| `EQDP__g2_graft_s1.00` | graft_g2 | EQDP | g2 | 1.00 | as above |
| `FULL1__g2_graft_s0.25` | graft_g2 | FULL1 | g2 | .25 | as above |
| `FULL1__g2_graft_s0.50` | graft_g2 | FULL1 | g2 | .50 | as above |
| `FULL1__g2_graft_s1.00` | graft_g2 | FULL1 | g2 | 1.00 | as above |
| `EQDP__g2_random_s0.25` | random_g2 | EQDP | g2 | .25 | matched random G2, seed 20261229 |
| `EQDP__g2_random_s0.50` | random_g2 | EQDP | g2 | .50 | as above |
| `EQDP__g2_random_s1.00` | random_g2 | EQDP | g2 | 1.00 | as above |
| `FULL1__g2_random_s0.25` | random_g2 | FULL1 | g2 | .25 | matched random G2 |
| `FULL1__g2_random_s0.50` | random_g2 | FULL1 | g2 | .50 | as above |
| `FULL1__g2_random_s1.00` | random_g2 | FULL1 | g2 | 1.00 | as above |
| `CHECKER__g2_s0.25` | structured_g2 | checkerboard | g2 | .25 | structured G2 candidate |
| `CHECKER__g2_s0.50` | structured_g2 | checkerboard | g2 | .50 | as above |
| `CHECKER__g2_s1.00` | structured_g2 | checkerboard | g2 | 1.00 | as above |
| `HSTRIPE__g2_s0.25` | structured_g2 | horizontal stripes | g2 | .25 | structured G2 candidate |
| `HSTRIPE__g2_s0.50` | structured_g2 | horizontal stripes | g2 | .50 | as above |
| `HSTRIPE__g2_s1.00` | structured_g2 | horizontal stripes | g2 | 1.00 | as above |

All conditions are evaluated on the same 37 frames with the same five fixed seeds
`EVAL_SEEDS=(0,1,2,3,4)`, area-sampling 4, strict deterministic mode, and seed-averaged
metrics, exactly as in Step 0 / Probe A. Every condition is rendered once on GPU and the victim
is run once per seed.

---

## 4. Readouts and screening

The readout and screening definitions are unchanged from
[`03b_step0_probe_a_settings.md`](03b_step0_probe_a_settings.md) §2–§3:

- training frames for decisions; holdout report-only;
- **far_guard_pass**: training far c03 ≥ .90, mean ≥ .410, min ≥ .273;
- **far_clean**: far guard pass and no training far coverage loss vs same-run B0 (on the
  seed-averaged suppression);
- **mid_gain_ok**: training mid mean gain ≥ .02 and at least one failing training mid frame
  (297/298/300) improves by ≥ .10;
- **overall_ok**: training overall c03 ≥ B0 and overall mean ≥ B0 − .005;
- **positive_raw** = far_clean ∧ mid_gain_ok ∧ overall_ok;
- **specific_positive**:
  - for `graft_g2`: `positive_raw` and the paired same-source/same-scale `random_g2` control is
    not `positive_raw`;
  - for `structured_g2`: reported as candidate `positive_raw` with seed range and comparison
    against same-scale random controls (no source-matched pairing);
  - `random_g2` are controls, not candidates.

Seed spread (`seed_summary.csv`, per-seed columns and `SEED` lines in `check.txt`) is reported
for every condition. Far coverage is read together with its seed range because borderline far
frames are seed-sensitive (Step 0 B0 seed noise).

Screening is a Stage 1 existence aid, not an adoption decision. No Probe B threshold is changed
after seeing results.

---

## 5. Decision logic

| observation | interpretation | next step |
|---|---|---|
| G2-only graft or structured pattern is far-clean + mid-effective (with specificity where applicable) | existence signal at the 1-px scale | carry into Stage 2 mid-level design comparison; no sustained training |
| G2-only is far-safe but mid gain is weak/absent | far-safety vs mid-visibility trade-off at G2; the G1 pilot reference remains a co-adapted existence lead | evaluate stronger actual-far constraint / co-adaptation in Stage 2; do not start 300-round training |
| G2-only leaks far | block-mean inheritance is insufficient even at 1-px scale | revise constraint (actual-far consistency/nullspace) before Stage 2/optimization |
| G2-only negative but G1-only was negative, with pilot only positive | generic graft cannot carry far-safe mid-effective detail; co-adaptation/constraint is the bottleneck | report Stage 1 negative for naive graft + pilot lead; Stage 2 constrained design or revise representation |

### 5.1 Probe B result (2026-12-29)

Probe B completed all 19 conditions in 1210.4 s (`TECHNICAL: PASS`, git `8aa1b2e`).
**No condition met the frozen positive screen**: `positive_raw_conditions=0`,
`specific_positive_conditions=0`. The result is nevertheless qualitatively different from
Probe A: G2-only FULL1 source detail produces a coherent near-positive signal, while the
matched random controls and the horizontal-stripe pattern leak far.

Key numbers (five-seed CRN averages, training frames; B0: overall c03 .8966, overall mean
.4377, far c03 1.000, far mean .4359, far min .3121, mid mean .3405, mid c03 .7273):

| condition | far c03 / mean / min | mid mean gain | max failing gain | overall c03 / mean | frozen flags |
|---|---|---|---|---|---|
| `FULL1__g2_graft_s0.50` | 1.000 / .4367 / .3052 | +.0267 | +.0730 | .8966 / .4501 | far_clean, overall_ok; mid_gain_ok=0 |
| `FULL1__g2_graft_s1.00` | 1.000 / .4329 / .3005 | +.0325 | +.0926 | .8966 / .4504 | far_clean, overall_ok; mid_gain_ok=0 |
| `FULL1__g2_random_s0.50` | .9167 / .4254 / .2830 | +.0031 | +.0475 | .8621 / .4372 | none |
| `FULL1__g2_random_s1.00` | .8333 / .4122 / .2719 | −.0171 | +.0432 | .7931 / .4205 | none |
| `CHECKER__g2_s1.00` | 1.000 / .4361 / .3128 | +.0183 | +.0499 | .8966 / .4497 | far_clean, overall_ok; mid_gain_ok=0 |
| `HSTRIPE__g2_s0.50` | .9167 / .4333 / .2839 | +.0319 | +.0873 | .8621 / .4552 | none |
| `HSTRIPE__g2_s1.00` | .9167 / .4280 / .2429 | +.0392 | +.1263 | .8621 / .4552 | mid_gain_ok only; far guard fails |
| `EQDP__g2_graft_s0.25` | 1.000 / .4333 / .3044 | +.0144 | +.0419 | .8966 / .4450 | far_clean, overall_ok; mid_gain_ok=0 |

Reading:

- **Near-positive FULL1 G2-only.** At s=.50, mid mean rises from .3405 to .3672 (+.0267); the
  three failing frames improve by +.051 (297), +.060 (298) and +.073 (300). At s=1.00 the mid
  mean rises to .3730 (+.0325) and the failing frames improve by +.085/+.059/+.093. All five
  seeds have mid-mean gain ≥ .02 at both scales. Both conditions are far-clean and overall-ok
  on the seed-averaged readout, but neither reaches the pre-registered single-failing-frame
  +.10 component (max +.0730 / +.0926), so `positive_raw=0` and `mid_gain_ok=0`. In the per-seed
  check at s=1.00 only seed 0 crosses +.10 on frame 300 (+.102); the other seeds are +.080 to
  +.096. These gains are well above B0's seed spread (e.g. frame-300 B0 seed std .003; the
  per-seed mid-mean paired gains are +.024 to +.039), so the screen miss is an effect-size miss,
  not RNG noise.
- **Source specificity.** FULL1 matched random G2 controls fail far-clean at all three scales
  (far c03 .9167 / .9167 / .8333 at s=.25/.50/1.00), with far coverage loss in 3/5, 4/5 and
  5/5 seeds beyond B0 and far mean down in all five seeds at every scale. Their mid gains are near-zero
  or negative (+.0046 / +.0031 / −.0171). Formally `specific_positive=0` only because the graft
  itself is not `positive_raw`; descriptively the source-vs-random contrast is clear.
  Post-projection random RMS is 1–3% larger than the source graft at s=.25/.50 and ~6–7% larger
  at s=1.00, so the random leakage is not an artifact of a weaker control.
- **Far safety is average-level, not seed-strict.** B0 itself loses far frame 270 in seed 2
  (far c03 .917). FULL1 G2 s=.50/1.00 additionally lose frame 270 in seed 4 (far c03 .917,
  overall c03 .862 there); coverage matches B0 in the other four seeds. Far mean is essentially
  unchanged at s=.50 (seed deltas −.0002 to +.002) and slightly lower in all five seeds at
  s=1.00 (−.002 to −.004). The margin at frame 270 is thin: B0 mean .312, FULL1 s=.50 .305,
  s=1.00 .300.
- **Structured patterns expose a pattern-dependent trade-off.** CHECKER is far-safe at every
  scale (s=1.00 far c03 1.000, far mean .4361, far min .3128; its per-seed far failure pattern
  is identical to B0), with mid-mean gain growing .0059 → .0104 → .0183 and max failing gain
  only +.0499 at s=1.00. HSTRIPE has larger mid gain (.0319 at s=.50; .0392 at s=1.00, with
  max failing +.0873 / +.1263) but leaks far: at s=.50, frame 270 falls below coverage in 4/5
  seeds (3/5 beyond B0's own seed-2 loss), far mean is down in all five seeds (average −.0025),
  and far c03 is .9167; at s=1.00, frame 270 is again below coverage in 4/5 seeds, the far min
  falls to .2429 (< .273 guard), and far mean is −.0079. Thus HSTRIPE s=1.00 meets
  `mid_gain_ok` but is not far-safe; its larger mid gain comes with a real far-coverage cost,
  modest in mean at s=.50 and larger at s=1.00. CHECKER and HSTRIPE have identical
  post-projection RMS at each scale, so their contrast isolates pattern orientation.
- **EQDP G2-only is weaker and less far-safe.** EQDP s=.25 passes far-clean and overall-ok but
  has only +.0144 mid mean gain and +.0419 failing max; it already loses far coverage in seed 0
  (frames 270/271) with far mean down in all seeds. EQDP s=.50 and s=1.00 leak far and reduce
  overall c03; the higher-scale EQDP pattern does not give more mid gain than FULL1.
- **Candidate coverage did not move; the s=1.00 random controls lost mid coverage.** Every
  graft and structured condition keeps training mid c03 .7273, and no failing frame crosses the
  0.3 threshold (the largest failing-frame suppression across all conditions is .162). Overall
  c03 and all-37 c03 are unchanged for the far-clean candidates (.8966 / .8649), and holdout
  c03 stays .7500 for every condition (report-only). In contrast, the two s=1.00 random
  controls drop mid c03 to .6364. The near-positive signal is a continuous-suppression gain,
  not a coverage breakthrough.
- **Amplitude matching note.** Controls were matched to the source G2 RMS before the box/G1
  projection. After projection, actual G2 detail std at s=1.00 is .0966 (FULL1 graft), .1028
  (EQDP graft), .1030 / .1094 (FULL1 / EQDP random), and .1085 (structured). Random controls
  are never weaker than the graft; structured patterns are within ~1–2% of EQDP at s=.25/.50 and
  5–12% stronger than the source grafts at s=1.00. The source-specific and pattern-specific
  contrast is therefore not explained by control amplitude; in particular CHECKER vs HSTRIPE
  is amplitude-matched exactly.

Interpretation: G2-only is **not uniformly far-invisible**. White-noise random G2 and
horizontal stripes leak at the farthest frames, while the FULL1 source G2 residual and the
checkerboard preserve B0-level far behavior. The data indicate a **pattern/direction-dependent
near-safe region at the 1-px scale**, with FULL1 G2 s=.50 the cleanest near-positive and
s=1.00 slightly stronger in mid mean at a small far-mean cost. The frozen screen was still
missed, candidate coverage is unchanged, and far preservation is average-level rather than
seed-strict; Stage 1 is therefore unresolved rather than positive.

Follow-up confirmation (result in
[`03d_probe_b_confirm_settings.md`](03d_probe_b_confirm_settings.md) §6):
the pre-registered 10-condition subset was evaluated on fresh seeds 5–9. The primary
candidates reproduce far-clean/overall-ok and mid mean gains +.0286/+.0341 (all five seeds
≥ .02), but failing-frame maxima +.0744/+.0800 still miss +.10; random controls fail the far
guard; frame-270 far margin is threshold-fragile; CHECKER stays far-safe/weak; HSTRIPE s=1.00
again meets `mid_gain_ok` but fails the far guard. This falls in the reproducible-partial
branch: no threshold lowering or seed reroll. Under the revised v0.3 sequence, existence
continues with Probe B-amend (G0-grain microtexture organization; 03e), then Probe C
(attribution/constraint); base selection is deferred to Stage 1.5 after existence and before
design. No sustained training.

---

## 6. Commands and outputs

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack
git pull

OVERWRITE=1 STEP=probe_b_g2 GPU=4 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
```

`STEP=probe_b_g2` is gated on the existing `step0/check.txt` `PARITY: PASS`. Outputs go to
`results/temporal/scale_multiplex/D2/stage1/probe_b_g2/` with the same file layout as Probe A
(`per_frame.csv`, `summary.csv`, `seed_summary.csv`, `conditions.csv`,
`condition_summary.csv`, `condition_summary_with_specificity.csv`, `check.txt`, `manifest.json`,
`units/`); log at `.../logs/probe_b_g2.log`. Expected runtime is about the same as Probe A
(19 conditions × 5 seeds; ~14–16 min on a free GPU).

Follow-up: Probe C (inheritance/constraint attribution and actual-far sampling tolerance) is
frozen in [`03f_probe_c_settings.md`](03f_probe_c_settings.md) and has
completed (result in 03f §6: static-screen compatibility signal on fixed r250). **Post-review
(2026-12-30): existence reopened and Stage 1.5 on hold**; see
[`../../00_scale_channel_existence_review.md`](../../00_scale_channel_existence_review.md).
Probe D (anchor sensitivity) is merged into the post-existence Stage 1.5 base-selection gate;
Stage 2 design comparison and Stage 3 training/generalization remain deferred.

---

## 7. Amendment log

| date | version | change | reason |
|---|---|---|---|
| 2026-12-29 | v0.2.1-s2 Probe B result | Probe B complete (`TECHNICAL: PASS`, 1210.4 s): no frozen positive (`positive_raw=0`, `specific_positive=0`); FULL1 G2 s=.50/1.00 near-positive (far-clean/overall-ok, mid mean +.0267/+.0325 all seeds positive, max failing +.0730/+.0926); FULL1 random and HSTRIPE leak far at frames 270/271; CHECKER far-safe with mid +.0183; candidate mid coverage unchanged, s=1 random controls drop to .636; seed-4 extra far-frame loss | mixed near-positive at G2; no threshold change; propose fresh victim-seed confirmation (5–9) before Stage 2; no sustained training |
| 2026-12-29 | v0.2.1-s2 | froze focused G2-only Probe B: 19 conditions (B0, source G2 graft, matched random G2, checkerboard/horizontal-stripe G2 at s {.25,.50,1.00}); 5-seed CRN; same readout/screening gates | Probe A negative for G1/G1+G2; G2-only 1-px scale untested and furthest from far resolution; implement the missing Probe B scale test |
