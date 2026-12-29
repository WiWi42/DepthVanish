# D2 Stage 1 — Probe B (G2-only scale probe): settings (v0.2.1-s2)

**Status (2026-12-29).** Frozen before the Probe B run. This is a focused subset of
[`03a_D2_stage1_protocol.md`](03a_D2_stage1_protocol.md) §3B (scale/visibility scan), motivated
by the Probe A result in [`03b_D2_stage1_settings.md`](03b_D2_stage1_settings.md) §3.5. It
tests the **G2-only (1-px) scale**, which was not covered by Probe A: Probe A tested G1-only
and G1+G2, and G1+G2 always included the far-visible G1 component.

**Parent protocol.** [`03a_D2_stage1_protocol.md`](03a_D2_stage1_protocol.md).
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
[`03b_D2_stage1_settings.md`](03b_D2_stage1_settings.md) §2–§3:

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

---

## 6. Commands and outputs

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack
git pull

OVERWRITE=1 STEP=probe_b_g2 GPU=4 bash experiments/probes/scale_multiplex/launch_d2_stage1.sh
```

`STEP=probe_b_g2` is gated on the existing `step0/check.txt` `PARITY: PASS`. Outputs go to
`results/temporal/scale_multiplex/D2/stage1/probe_b_g2/` with the same file layout as Probe A
(`per_frame.csv`, `summary.csv`, `seed_summary.csv`, `conditions.csv`,
`condition_summary.csv`, `condition_summary_with_specificity.csv`, `check.txt`, `manifest.json`,
`units/`); log at `.../logs/probe_b_g2.log`. Expected runtime is about the same as Probe A
(19 conditions × 5 seeds; ~14–16 min on a free GPU).

Deferred: Probe C (inheritance/constraint attribution and stronger actual-far constraint),
Probe D (anchor sensitivity), Stage 2 design comparison, Stage 3 training/generalization.

---

## 7. Amendment log

| date | version | change | reason |
|---|---|---|---|
| 2026-12-29 | v0.2.1-s2 | froze focused G2-only Probe B: 19 conditions (B0, source G2 graft, matched random G2, checkerboard/horizontal-stripe G2 at s {.25,.50,1.00}); 5-seed CRN; same readout/screening gates | Probe A negative for G1/G1+G2; G2-only 1-px scale untested and furthest from far resolution; implement the missing Probe B scale test |
