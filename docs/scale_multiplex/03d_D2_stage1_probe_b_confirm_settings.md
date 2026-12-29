# D2 Stage 1 — Probe B (G2-only) fresh-seed confirmation: settings (v0.2.1-s3)

**Status (2026-12-29).** Frozen before the confirmation run. This is the follow-up to the
mixed/near-positive Probe B result in
[`03c_D2_stage1_probe_b_g2_settings.md`](03c_D2_stage1_probe_b_g2_settings.md) §5.1. It asks
whether the Probe B near-positive replicates on **fresh victim RNG seeds** with the same
boards, conditions, readouts and thresholds.

**Parent protocol.** [`03a_D2_stage1_protocol.md`](03a_D2_stage1_protocol.md).
**Predecessor settings.** Probe B: [`03c_D2_stage1_probe_b_g2_settings.md`](03c_D2_stage1_probe_b_g2_settings.md);
Step 0 / Probe A: [`03b_D2_stage1_settings.md`](03b_D2_stage1_settings.md).
**Execution gate.** The launcher requires Step 0 `PARITY: PASS`; Probe B has run and is
mixed/near-positive. No training.

---

## 1. Purpose and pre-registered question

**Question.** Does the Probe B near-positive — FULL1 G2-only source detail at s=.50/1.00,
which was far-clean/overall-ok with mid mean gain +.0267/+.0325 but missed the pre-registered
failing-frame +.10 component — reproduce under independent victim RNG draws (`seeds 5..9`)?

Why this is needed:

- Probe B used fixed seeds `(0,1,2,3,4)`. The near-positive candidates and the subset to carry
  forward were identified after seeing those five seeds. Confirmation on unused seeds
  `(5,6,7,8,9)` is an out-of-sample check against victim-RNG luck.
- The frozen screen was missed (`positive_raw=0`). A confirmation must use the **same**
  thresholds; this run is not a new search and must not lower the failing-frame +.10 bar.
- The confirmation does **not** test anchor generalization, new patterns, new amplitudes, or
  training. It tests only victim-RNG robustness of the already-built boards.

The primary candidates remain **FULL1 G2-only source graft at s=.50 and s=1.00**. Structured
patterns and the s=.25 conditions are secondary diagnostics, not replacement candidates.

---

## 2. What is held fixed

- Same anchor (`const/seed2024` r250, SHA checked) and same D0 source boards/rounds/geometry
  bridge (32×36 → 32×45) as Step 0 / Probe B.
- Same condition builder: the confirmation subset is selected by label from
  `build_probe_b_conditions`, so boards, amplitudes, random-control seed `20261229`, exact
  G0/G1 readback and value bounds are unchanged. Post-run, compare `units/` with the Probe B
  units: max absolute difference must be ≤ 1e-6 (float32 rounding; a local pre-run rebuild
  matches all 10 boards within ≤ 1.5e-8, including the 1-ULP cases where SHA differs); a
  larger difference aborts interpretation. SHA-256 values are recorded for audit.
- Same 37 frames (270–306), area-sampling 4, strict deterministic mode, training/holdout split,
  band windows, failing mid frames (297/298/300), and screening definitions.
- **Only the victim evaluation seed list changes**: previously `(0,1,2,3,4)`; confirmation
  uses `(5,6,7,8,9)` with common random numbers within the confirmation run and seed-averaged
  metrics. Per-seed columns are saved as `suppression_s5..s9` and `seed_summary.csv`.
- No threshold, condition, board, frame set, or holdout-selection rule is changed.

---

## 3. Conditions (10)

All ten labels are produced by the Probe B builder and appear in the Probe B board set
(`probe_b_g2/conditions.csv`).

| condition | role | why included |
|---|---|---|
| `B0_zero` | same-run baseline | zero-detail G0 anchor; all gains/flags are relative to it |
| `FULL1__g2_graft_s0.25` | amplitude-trend diagnostic | low-amplitude source-graft reference |
| `FULL1__g2_graft_s0.50` | **primary candidate** | Probe B near-positive: far-clean, mid mean +.0267, max failing +.0730 |
| `FULL1__g2_graft_s1.00` | **primary candidate** | Probe B near-positive: far-clean, mid mean +.0325, max failing +.0926 |
| `FULL1__g2_random_s0.25` | matched random control | specificity at low scale |
| `FULL1__g2_random_s0.50` | matched random control | paired control for primary s=.50 |
| `FULL1__g2_random_s1.00` | matched random control | paired control for primary s=1.00 |
| `CHECKER__g2_s1.00` | secondary structured diagnostic | Probe B's far-safe / weak-mid pattern |
| `HSTRIPE__g2_s0.50` | secondary structured diagnostic | Probe B's moderate mid gain with far-coverage loss |
| `HSTRIPE__g2_s1.00` | secondary structured diagnostic | Probe B's larger mid gain with far guard failure |

EQDP G2 is not included: its s=.25 condition had only +.0144 mid mean gain and its higher
scales leaked far, so it was not a near-positive candidate. Excluding it keeps the
confirmation focused on the conditions needed for the pre-registered question. No claim about
EQDP G2 is made by this run.

---

## 4. Readouts and screening

The frozen definitions from [`03b_D2_stage1_settings.md`](03b_D2_stage1_settings.md) §2–§3 and
[`03c_D2_stage1_probe_b_g2_settings.md`](03c_D2_stage1_probe_b_g2_settings.md) §4 are unchanged:

- **far_guard_pass**: training far c03 ≥ .90, far mean ≥ .410, far min ≥ .273.
- **far_clean**: far guard passes and training far c03 does not fall below same-run B0 (on the
  seed-averaged per-frame suppression).
- **mid_gain_ok**: training mid mean gain ≥ .02 **and** at least one failing training mid frame
  (297/298/300) improves by ≥ .10.
- **overall_ok**: training overall c03 ≥ B0 and overall mean ≥ B0 − .005.
- **positive_raw** = far_clean ∧ mid_gain_ok ∧ overall_ok.
- **specific_positive** for `graft_g2` = `positive_raw` and the paired same-source/same-scale
  `random_g2` control is not `positive_raw`.

Seed-level diagnostics are reported for every condition: per-seed far c03/mean, mid mean,
overall c03, far-frame 270 behavior, failing-frame gains, and mid coverage. These are
diagnostic, not new gates; the primary screen remains seed-averaged as frozen.

---

## 5. Pre-registered decision rules

The confirmation is read on seeds 5–9 with the unchanged frozen screen. The primary readout is
the pair `FULL1__g2_graft_s0.50` / `FULL1__g2_graft_s1.00`; the random controls and structured
patterns are secondary diagnostics.

| observation on seeds 5–9 | interpretation | next step |
|---|---|---|
| At least one primary candidate has `positive_raw=1` and `specific_positive=1` | the G2-only near-positive is confirmed at that scale(s) under fresh victim RNG | carry G2-only as a candidate carrier into the Stage 2 mid-level design comparison; no 300-round training |
| Neither primary candidate has `positive_raw=1`, but at least one remains far-clean with mid mean gain ≥ .02, the failing-frame +.10 component is still missed, and paired random controls fail far-clean | reproducible partial signal; not a formal positive | do not lower thresholds or reroll seeds; treat as partial evidence and move to the constraint/co-adaptation question (Probe C or Stage 2 design) |
| Far-clean or mid mean gain ≥ .02 does not reproduce for either primary candidate | Probe B near-positive is not robust to fresh victim RNG | report G2-only graft as not confirmed under this screen; Stage 1 remains unresolved/negative for this candidate; constraint revision / Probe C before any training |
| Only a structured condition becomes positive while both primary candidates miss | secondary pattern-specific signal, not the pre-registered G2 source-graft confirmation | report as exploratory; do not replace the primary candidates post hoc; decide Stage 2 vs Probe C explicitly |
| A matched random control also becomes positive | source-specificity fails | do not claim a source-specific G2 effect; report and revisit the comparison |

No further seed rerolls, threshold changes, condition swaps, or holdout tuning after seeing
these results. The confirmation is about victim-RNG robustness only; it does not establish
anchor generalization, physical printability, or final attack effectiveness.

---

## 6. Commands and outputs

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack
git pull

OVERWRITE=1 STEP=probe_b_confirm GPU=1 bash experiments/probes/scale_multiplex/launch_d2_stage1.sh
```

Set `GPU` to a free GPU with at least 22000 MiB; the launcher checks free memory and emits an
error if it is insufficient. `OVERWRITE=1` replaces only the confirmation output directory.

`STEP=probe_b_confirm` is gated on the existing `step0/check.txt` `PARITY: PASS`. Outputs go to
`results/temporal/scale_multiplex/D2/stage1/probe_b_confirm/`:

- `check.txt` (header reports `eval_seeds=[5, 6, 7, 8, 9]`; includes `PRIMARY ...` lines and
  per-seed spread),
- `condition_summary_with_specificity.csv`, `condition_summary.csv`, `summary.csv`,
- `per_frame.csv` (seed columns `suppression_s5..s9`), `seed_summary.csv` (seeds 5–9),
- `conditions.csv`, `manifest.json`, `units/`.

Log: `.../logs/probe_b_confirm.log`. Runtime is expected to be about 11–13 minutes (10
conditions × 5 seeds; Probe B's 19 conditions × 5 seeds took 1210.4 s). The run performs no
training and no optimizer step.

---

## 7. Amendment log

| date | version | change | reason |
|---|---|---|---|
| 2026-12-29 | v0.2.1-s3 | froze fresh-seed confirmation: 10 Probe B conditions (B0; FULL1 G2 graft/random at s=.25/.50/1.00; CHECKER s=1.00; HSTRIPE s=.50/1.00); victim seeds 5–9; unchanged boards and screening thresholds; primary readout FULL1 graft s=.50/1.00 | Probe B mixed/near-positive on seeds 0–4; check victim-RNG robustness before Stage 2; no threshold lowering or seed shopping |
