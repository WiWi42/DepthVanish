# D2 Stage 1 — settings for the minimal first packet: Step 0 + Probe A (v0.2.1-s1)

**Status (2026-12-29).** Frozen before any Stage 1 run; amended once after the first Step 0
run to align the rendering device with the D2 trainer (§1.2). Probe A's scientific construction,
scales, controls and screening thresholds are unchanged. This table fills the settings that
[`03a_D2_stage1_protocol.md`](03a_D2_stage1_protocol.md) §7 left open for the **minimal first
packet**: Step 0 (reference/parity batch) and Probe A (known-effective detail graft). Probe B
(scale/visibility scan), Probe C (inheritance/constraint attribution) and Probe D (anchor
sensitivity) remain deferred; their settings will be frozen before they run. No probe or
Probe A threshold in this document is changed after seeing results.

**Parent protocol.** [`03a_D2_stage1_protocol.md`](03a_D2_stage1_protocol.md).
**Execution order.** Step 0 must print `PARITY: PASS` before Probe A is launched; the launcher
enforces this gate.

---

## 1. Scope and reference setup

- **Anchor `B0`.** D3a strict `const/seed2024` r250; SHA-256
  `47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2`; 32×45 unit, G0
  (8×9 cells, 4×5 board px) piecewise constant.
- **Same-run baseline.** Every server batch includes `B0_zero` (exact anchor, zero detail) as
  the reference; all gains and screening flags are relative to that batch's `B0_zero`.
- **Frames.** 270–306 (37 frames); far 270–285, mid 286–300, near 301–306. Training = the 29
  non-holdout frames; holdout = 277–280, 291–294 (report-only). Failing training mid frames are
  297, 298, 300; holdout failures 293, 294 are not used for selection.
- **Holdout config form.** As in the D2 trainer, `deploy.holdout_frames` stores two
  `(first, last)` blocks, `(277, 280, 291, 294)`, which the runner expands to the 8 holdout
  frames above; this is a config-format detail, not an extra holdout set.
- **Forward setup.** Same actual D2/Deployment evaluator and area-sampling renderer as the D2
  pilot (`area_samples=4`, strict deterministic, `DPA_STRICT_GRID_SAMPLE_CPU=1`).
- **No training.** Both steps are forward-only; no optimizer, no D2 trainer.

### 1.1 Geometry adaptation (implementation note, recorded before running)

The D0 source boards and the D2 anchor use different tile periods on the same 128×181 patch:

- D0 sources `EQDP r200` and `FULL1 r300`: unit **32×36**, tiled **5×** across the 180-px usable
  board width (`N=5`);
- target `B0` / D2 hierarchy: unit **32×45**, tiled **4×** across (`N=4`).

To graft D0 fine detail onto B0, the source unit is mapped to the target geometry by a
**horizontal bilinear resampling 32×36 → 32×45** (half-pixel-centre convention), then tiled 4×4.
The resampled source is decomposed at the target G0 grid:

```
S45                       target-period source unit (32x45)
E0 = G0 envelope(S45)     target G0 (8x9 cells, 4x5 px) piecewise-constant envelope
d  = S45 - E0             target-grid fine detail (zero mean per G0 cell)
w1 = C2(d)                G1 means of d (16x18), zero mean per G0 parent
w1_pix = U2(w1)           G1 piecewise-constant part (32x45)
w2_pix = d - w1_pix       G2 residual (32x45), zero mean per G1 cell
```

This is a geometry conversion, not optimization or hyperparameter selection. It changes the
horizontal period of the source texture by 1.25×; that is unavoidable when placing a 5-tile
source pattern into the 4-tile B0 hierarchy. Step 0 therefore checks the bridge explicitly:

- the **original** source board and its D0 envelope (leaf 12×13, 32×36, 5-tile geometry) are
  evaluated unchanged as references;
- the **resampled** source full board and its target G0 envelope are also evaluated;
- bridge gate: resampled source full-board mid coverage must remain ≥ .80, and removing fine
  detail (target G0 envelope) must lower mid coverage by ≥ .20. If this fails, the geometry
  bridge is not preserving the known source effect and Probe A is not interpreted until the
  bridge is fixed.
- The D0 envelope reference uses the D0 definition (leaf 12×13); the target graft uses the
  target G0 envelope (`E0`). They are different controls and are labelled separately.

### 1.2 Rendering device alignment (amendment after the first Step 0 run)

The first Step 0 run rendered the board tensor on CPU (as the D0 probe library does), while the
D2 trainer renders its GPU-resident board inside `render_patch_torch` at checkpoint evaluation.
The two agree at the coarse level but differ slightly for fine-detail boards: on the same pilot
unit and identical deployment geometry (`gt_disp` and `u_px` agree to ~4e-4), the CPU-rendered
probe gave pilot r20 training far mean .4552 vs archived .4505 and holdout frame 293 suppression
.2391 vs archived .3063, flipping one holdout coverage frame (.865 vs .892 all-37 c03). D0 source
coverage likewise differed on borderline frames. This was an evaluator-implementation mismatch,
not a board/model difference.

Step 0 and Probe A now move the board to the GPU before `score_board`, matching the D2 trainer's
checkpoint evaluation. Consequences for the parity gate:

- B0/pilot parity and the geometry bridge remain blocking gates, with the same thresholds.
- D0 source **means** remain blocking sanity checks (tolerance .020).
- D0 source **coverage** is report-only: the archived D0 values were produced by the CPU-rendered
  D0 probe, so coverage on borderline frames is not directly comparable across devices. The
  D0 report values are still printed in `check.txt` as `REF` lines.
- The geometry bridge checks are unaffected in definition; they use conditions all evaluated by
  the same GPU-rendered runner.

This amendment only fixes how the same evaluator is executed; it does not change the anchor,
conditions, scales, controls, screening thresholds or decision logic of Probe A.

---

## 2. Step 0 — reference / parity batch (10 conditions)

All conditions are 37-frame forward evaluations. `unit_w_px` is the unit width used for `u_px`.

| condition label | group | source | geometry / unit | unit_w_px | purpose |
|---|---|---|---|---|---|
| `B0_zero` | anchor | B0 | 32×45, 4×4 tiles | 45 | same-run baseline |
| `PILOT__lr0.01_r20` | pilot_reference | D2 lr=0.01 r20 | 32×45, 4×4 tiles | 45 | evaluator parity / known candidate reference; not primary evidence |
| `EQDP__full_d0` | source_reference | EQDP r200 | original 32×36, 5×4 tiles | 36 | reproduce D0 full-res reference |
| `EQDP__env_d0` | source_reference | EQDP r200 | D0 envelope leaf 12×13, 32×36, 5×4 | 36 | reproduce D0 envelope-only reference |
| `EQDP__full_resampled45` | source_reference | EQDP r200 | resampled 32×45, 4×4 tiles | 45 | geometry-bridge full board |
| `EQDP__env_target_g0` | source_reference | EQDP r200 | target G0 envelope of resampled source | 45 | geometry-bridge no-detail control |
| `FULL1__full_d0` | source_reference | FULL1 r300 | original 32×36, 5×4 tiles | 36 | reproduce D0 full-res reference |
| `FULL1__env_d0` | source_reference | FULL1 r300 | D0 envelope leaf 12×13, 32×36, 5×4 | 36 | reproduce D0 envelope-only reference |
| `FULL1__full_resampled45` | source_reference | FULL1 r300 | resampled 32×45, 4×4 tiles | 45 | geometry-bridge full board |
| `FULL1__env_target_g0` | source_reference | FULL1 r300 | target G0 envelope of resampled source | 45 | geometry-bridge no-detail control |

D0 source full/envelope files: EQDP rounds200, FULL1 round300. D0 reference values are from
`results/temporal/scale_frontier/20261211-151846/summary.csv` (area4).

### 2.1 Step 0 parity gate

The runner compares Step 0 to the same-run D2 smoke/pilot baseline and the D0 canonical report.
Representative checks (full list is in `d2_stage1_probe.py::PARITY_CHECKS`):

| condition | split/band | metric | expected | tolerance |
|---|---|---|---:|---:|
| `B0_zero` | train / overall | c03 | .8966 | .010 |
| `B0_zero` | train / overall | mean | .4374 | .005 |
| `B0_zero` | train / far | c03 / mean / min | 1.000 / .4369 / .3014 | .010 / .005 / .010 |
| `B0_zero` | all / overall | c03 / mean | .8649 / .4187 | .010 / .005 |
| `B0_zero` | holdout / overall | c03 | .7500 | .020 |
| `PILOT__lr0.01_r20` | all / overall | c03 / mean | .8920 / .4610 | .010 / .010 |
| `PILOT__lr0.01_r20` | holdout / overall | c03 | .8750 | .020 |
| `PILOT__lr0.01_r20` | train / far | c03 / mean / min | 1.000 / .4510 / .3040 | .010 / .010 / .010 |
| `EQDP__full_d0` | all / far | mean | .2671 | .020 |
| `EQDP__full_d0` | all / mid | mean | .4197 | .020 |
| `EQDP__env_d0` | all / far | mean | .1859 | .020 |
| `EQDP__env_d0` | all / mid | mean | .2319 | .020 |
| `FULL1__full_d0` | all / far | mean | .3163 | .020 |
| `FULL1__full_d0` | all / mid | mean | .4127 | .020 |
| `FULL1__env_d0` | all / far | mean | .2251 | .020 |
| `FULL1__env_d0` | all / mid | mean | .2687 | .020 |

D0 coverage report-only reference values (from the CPU-rendered D0 canonical run): EQDP full
far/mid c03 .5625 / 1.0000; EQDP envelope .3125 / .2667; FULL1 full .6250 / .9333; FULL1
envelope .4375 / .4667. The runner prints actual values and differences as `REF` lines; they do
not gate Probe A.

Bridge gate: `EQDP__full_resampled45` and `FULL1__full_resampled45` all-mid c03 ≥ .80 and
full_resampled45 mid c03 − env_target_g0 mid c03 ≥ .20.

Step 0 status is written to `step0/check.txt`; `PARITY: PASS` is required for Probe A. A parity
failure is a harness/geometry problem to diagnose, not a scientific negative result.

---

## 3. Probe A — known-effective detail graft (19 conditions)

### 3.1 Construction

For each source (`EQDP`, `FULL1`):

1. horizontally resample the 32×36 source unit to 32×45 (`S45`);
2. decompose as in §1.1 into `w1_g1`, `w1_pix`, `w2_pix`;
3. graft at scale `s` onto `B0` (G0 parent values `b0_g0`):
   - **G1-only** (`graft_g1`): candidate `B0 + s·w1_pix`, projected per G0 parent onto
     `[-0.5, 0.5]` with exact G0 weighted mean; readback `C1(B1)=B0`.
   - **G1+G2** (`graft_g1g2`): first the projected G1 state `B1`, then candidate
     `B1 + s·w2_pix`, projected per G1 parent onto `[-0.5, 0.5]` with exact G1 mean; readback
     `C2(B2)=B1`, `C1C2(B2)=B0`.
4. no optimization or training; detail amplitudes are source-derived, not learned.

Scales: `s ∈ {0.25, 0.50, 1.00}`. All scales are applied to both G1 and G2 details of the
source. The three levels bracket a small, medium and full-strength graft; this is a coarse
existence ladder, not a continuous amplitude sweep.

### 3.2 Conditions

| condition label | group | level | scale | notes |
|---|---|---|---:|---|
| `B0_zero` | anchor | g0 | 0 | same-run baseline (always included) |
| `EQDP__graft_g1_s0.25` | graft_g1 | g1 | .25 | G1-only inherited detail; retains only G1 part of source detail |
| `EQDP__graft_g1_s0.50` | graft_g1 | g1 | .50 | as above |
| `EQDP__graft_g1_s1.00` | graft_g1 | g1 | 1.00 | as above |
| `EQDP__graft_g1g2_s0.25` | graft_g1g2 | g1g2 | .25 | nested G1+G2 inherited detail |
| `EQDP__graft_g1g2_s0.50` | graft_g1g2 | g1g2 | .50 | as above |
| `EQDP__graft_g1g2_s1.00` | graft_g1g2 | g1g2 | 1.00 | as above |
| `EQDP__random_g1g2_s0.25` | random_control | g1g2 | .25 | matched-amplitude random G1/G2 control |
| `EQDP__random_g1g2_s0.50` | random_control | g1g2 | .50 | as above |
| `EQDP__random_g1g2_s1.00` | random_control | g1g2 | 1.00 | as above |
| `FULL1__graft_g1_s0.25` | graft_g1 | g1 | .25 | same three levels for FULL1 |
| `FULL1__graft_g1_s0.50` | graft_g1 | g1 | .50 | — |
| `FULL1__graft_g1_s1.00` | graft_g1 | g1 | 1.00 | — |
| `FULL1__graft_g1g2_s0.25` | graft_g1g2 | g1g2 | .25 | — |
| `FULL1__graft_g1g2_s0.50` | graft_g1g2 | g1g2 | .50 | — |
| `FULL1__graft_g1g2_s1.00` | graft_g1g2 | g1g2 | 1.00 | — |
| `FULL1__random_g1g2_s0.25` | random_control | g1g2 | .25 | — |
| `FULL1__random_g1g2_s0.50` | random_control | g1g2 | .50 | — |
| `FULL1__random_g1g2_s1.00` | random_control | g1g2 | 1.00 | — |

Random controls: fixed seed `20261229`; zero-mean Gaussian G1/G2 fields with the same
per-parent constraints as the graft; pixel-space RMS matched to `s × source w1_pix_std` and
`s × source w2_pix_std`; same per-parent box+mean projection and exact readback. They are
**specificity controls**, not a pattern-family sweep. In the first batch they are run for
G1+G2 only; if a G1-only condition meets the positive screen, a matched random G1-only control
at that source × scale is run as a confirmation before a G1-only positive claim.

### 3.3 Screening definitions (pre-registered)

All comparisons are to the same batch's `B0_zero` and use training frames only for screening.

| flag | definition |
|---|---|
| `far_guard_pass` | training far c03 ≥ .90, mean ≥ .410, min ≥ .273 |
| `far_clean` | `far_guard_pass` **and** no training far coverage loss (training far c03 = B0's, i.e. 1.0); guard-pass with a lost far frame is recorded as leakage-risk, not positive |
| `mid_gain_ok` | training mid mean gain ≥ .02 **and** at least one failing training mid frame (297/298/300) improves by ≥ .10 |
| `overall_ok` | training overall c03 ≥ B0 and training overall mean ≥ B0 − .005 |
| `positive_raw` | `far_clean` and `mid_gain_ok` and `overall_ok` |
| `specific_positive` | for G1+G2: `positive_raw` and the paired random control at the same source × scale is not `positive_raw`; for G1-only: pending G1-only random confirmation |

- Crossing 0.3 on a failing mid frame is not required; the failing frames are far below
  threshold, so the continuous suppression gain is the primary signal, with c03 reported.
- `positive_raw` is a **screen helper**, not a Stage 1 conclusion. The protocol's attribution
  logic (A/B/C and controls), per-frame view, holdout-only reporting and the distinction between
  existence and adoption still apply.
- No selection on holdout; no looking at holdout to choose a scale/source after the run.
- Far guard values remain the reference; `far_clean` is intentionally stricter for a Stage 1
  existence claim. Both values are always reported.

### 3.4 Reading a result

- A positive G1+G2 condition with a non-positive matched random control supports existence of a
  far-safe, mid-effective inherited structure at that source/scale.
- G1-only positive with G1+G2 null suggests the 1-px G2 component is not needed or hurts;
  G1-only requires the pending G1 random confirmation.
- Any mid gain accompanied by far coverage loss is a **constraint/leakage** finding, not a
  positive existence result; it leads to a stronger actual-far constraint probe (Probe C /
  follow-up), not to longer training.
- No positive condition after the first packet: do not start sustained training; proceed to
  Probe B (scale/visibility) and/or report negative for the tested design space.

---

## 4. Commands and outputs

Run from the repository root on a free GPU (minimum free memory default 22 GiB):

```bash
# 1) Step 0 reference / parity (required first)
STEP=step0 GPU=0 bash experiments/probes/scale_multiplex/launch_d2_stage1.sh

# 2) Probe A after Step 0 prints PARITY: PASS
STEP=probe_a GPU=0 bash experiments/probes/scale_multiplex/launch_d2_stage1.sh
```

Outputs:

```text
results/temporal/scale_multiplex/D2/stage1/
  step0/
    per_frame.csv, summary.csv, conditions.csv,
    condition_summary.csv, condition_summary_with_specificity.csv,
    check.txt, manifest.json, units/*.npy
  probe_a/
    same file layout
  logs/step0.log, logs/probe_a.log
```

`OVERWRITE=1` replaces an existing step directory. `check.txt` records the parity/bridge lines,
technical readback/bounds lines and per-condition screen lines. `step0/check.txt` must end with
`PARITY: PASS` before Probe A runs.

---

## 5. Deferred settings

- **Probe B**: candidate scale ladder (G1/G2/G0, optional intermediate 3–4 px), pattern family
  and seeds, amplitude steps, frame-distance readout.
- **Probe C**: free/unconstrained detail, flat-coarse envelope control, stronger actual-far
  constraint probe.
- **Probe D**: pre-registered second dev anchor (`const/seed4` r290) trigger and subset.
- **Later Stage 2/3**: arm/objective/coupling choices and stable training/generalization.

These are not part of the Step 0/Probe A run; freeze them before their runs.

---

## 6. Amendment log

| date | version | change | reason |
|---|---|---|---|
| 2026-12-29 | v0.2.1-s1 amendment 1 | align Step 0/A board rendering with the D2 trainer by moving the board to GPU before `score_board`; keep B0/pilot parity and bridge as gates; D0 source means remain sanity checks (tol .020); D0 source coverage becomes report-only | first Step 0 run showed pilot/D0 per-frame differences with identical GT/u_px; traced to CPU vs GPU board rendering, not a board or geometry error |
| 2026-12-29 | v0.2.1-s1 | froze Step 0 + Probe A settings; documented 32×36→32×45 horizontal-resampling geometry bridge and Step 0 parity/bridge gate; fixed scales {.25,.50,1.00}, source conditions, random controls, and screening thresholds | implementation of the approved Stage 1 protocol, before any Stage 1 run |
