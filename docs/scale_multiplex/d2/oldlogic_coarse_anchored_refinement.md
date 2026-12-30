# D2 old-logic refinement probe: coarse-anchored G1 optimization for mid

**Status (2026-12-30).** **Completed and archived at user direction; formal five-seed report:
H positive, P negative.** This is a bounded attempt at the old "build/optimize a refinement
under a far coarse anchor" logic, run before the new scale-channel existence logic. It is a
single-base **digital** feasibility signal (side-providing a possibility of multiplex success),
**not an adoption result**, **not physical/distance-robustness evidence**, and does not reopen
Stage 1.5. No immediate follow-up is planned; revisit if needed later. The new existence review
remains the main gate, and H/P/B0 are reused there only as forward-only stimuli; see
[`../00_scale_channel_existence_review.md`](../00_scale_channel_existence_review.md).

**Question.** With a far-effective coarse texture frozen as the parent, can optimizing one
finer level for mid improve mid while keeping the actual far response preserved?

---

## 1. Fixed base and representation

- **Base B0:** D3a strict `const/seed2024` r250, SHA-256
  `47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2`; file
  `results/temporal/scale_multiplex/D3a_strict/d3as_const_s2024/round250/_unit.npy`.
  B0 is already piecewise constant on the **G0 8×9** grid (4×5 board px per cell) and is the
  current Stage 1 anchor.
- **Fine level:** only **G1 16×18** (2×2 / 2×3 board px cells), the first refinement level of
  the D2 hierarchy, with **216 zero-mean detail DOF** (16·18 − 8·9). No G2 in this batch.
- **Render unit:** 32×45, N=4 tiles, board 128×181, `area_samples=4`, continuous tone.
- B0 is fixed; G0 parent means are exact; only G1 detail is optimized. No base sweep, no G2,
  no reconstruction of a different anchor.

Why r250: it is the far-strongest balanced checkpoint on the D3a strict seed2024 trajectory
(far c03 1.00, far min .303, mid c03 .667, overall .897 raw; Stage 1 five-seed CRN B0: far
c03 1.000 / mean .4359 / min .3121, mid mean .3405, overall c03 .8966). r200 loses far
coverage, r260 has lower mid, B1 r210 has already lost far frames, CAP81 is already
mid-saturated and has different N=5 geometry. r250's narrow far margin is exactly why the
probe includes an explicit far-response check; it is never rescued by switching base.

---

## 2. Constraints

### 2.1 Hard structural constraint (both arms)

Freeze the G0 coarse parent and optimize only zero-mean G1 detail:

```text
B1 = U1(B0) + w,   C1(w) = 0,   |B1| <= 0.5
```

After every Adam step, the exact box + parent-mean projection in `D2HierarchyBoard.clamp_units`
restores `C1 B1 = B0` and the tone box. This is the high-level analog of "the far coarse
texture is fixed"; it guarantees parent readback, but **not** the actual far victim response.

### 2.2 Functional far constraint: one-sided hinge (core variable)

The only experimental variable is whether the far-response hinge is enabled:

| arm | `exp.d2_oldlogic` | `exp.d2_far_hinge` | far-response term |
|---|---:|---:|---|
| `P` (`oldlogic_P_parent`) | 1 | 0 | none — pure structural anchor; the literal old logic |
| `H` (`oldlogic_H_hinge`) | 1 | 1 | one-sided hinge on the 12 training far frames |

`exp.d2_oldlogic=1` is shared by both arms. It asserts the frozen frame sets/holdout, G1,
`equalize_frames=True`, no EOT, continuous tone and `period_k=1`, so P and H cannot drift onto
different protocols. Default-off `exp.d2_oldlogic=0` preserves old D2 runs.

For H, on each training far frame `i`:

```text
s_i(θ) = 1 - mean(pred_disp_i(θ)) / mean(gt_disp_i)
h_i    = max(0, s_i(B0) - s_i(θ) - 0.005)
```

`h_i` is penalized as `h_i²` at the `opt_board` boundary. Only a **loss** beyond 0.005 is
penalized; far improvement is not rewarded or penalized. Each active far frame's hinge gradient
is unit-normalized and accumulated separately from the mid gradients; after the mid-only
rescaling `s` it is added with the same `s` and weight 1 relative to one normalized mid frame.
The mid-gradient rescale therefore keeps its old meaning; no λ sweep.

**Paired RNG inside the hinge.** DeepPruner's PatchMatch sampler consumes torch RNG draws
(`.uniform_()` in the sampler) during evaluation. For each hinge frame the trainer precomputes
B0's suppression once, saving the torch CPU/CUDA RNG states immediately before the B0 victim
forward; every training round restores that state for the candidate far forward and then
restores the outer training stream. Thus `s_i(θ)` and `s_i(B0)` use the same random draws.
In addition, under `d2_oldlogic=1`, non-training checkpoint forwards (far in P; near/holdout
in both arms) save and restore the outer RNG, so only the 11 mid data frames advance the shared
training stream. This keeps P and H aligned apart from the board itself. The hinge reference
is internal; final reported numbers come from a separate five-seed CRN evaluation.

---

## 3. Objective and optimizer

- **Data term:** mid training frames only — **286–290, 295–300** (11 frames). Per-frame
  equalized MSE against the D3/D2 `period_k=1` target, exactly the existing D2/D1 equalized
  path. Far frames are not in the data loss; near and holdout frames are report-only.
- **No coverage weighting, distance target, auxiliary objective or G2 term.** Regularizers,
  tone handling, period target, optimizer and strict determinism stay at the D2 v0.1 pilot
  values (`alpha`/`gamma` defaults, `equalize_frames=True`, `period_k=1`).
- **Optimizer:** Adam, constant lr **0.01**, **60 rounds**, checkpoints every 10; init zero
  detail (`init_noise=0.0`), so round 0 is exactly B0. Single deterministic training run per
  arm; no lr/round/base/seed sweep.

Frames: training mid 286–290, 295–300 (11); training far 270–276, 281–285 (12); holdout
277–280, 291–294 (report only); near 301–306 (report only). Failing mid training frames are
297, 298, 300.

---

## 4. Reporting and decision

Every checkpoint is evaluated under five common-random-number seeds (0–4), using the same
Stage 1 evaluator: `area_samples=4`, strict determinism, 37 window frames, same-run B0_zero.
The report enforces seeds 0–4, verifies each checkpoint's `_readback.txt` (`stage`,
`d2_oldlogic`, arm `d2_far_hinge`, delta, anchor SHA, parent-readback error) and checks `far_hinge.csv` exists
only for H. B0 parity is checked against Stage 1 **seed-0** expectations; the decision uses
the five-seed means. Primary arm checkpoint rule (pre-registered, training frames only):

1. A checkpoint is **feasible** iff `far_preserved=1` and `overall_ok=1`.
2. Among feasible checkpoints choose the largest training-mid mean suppression; ties break on
   higher training-mid c03, then later round.
3. If no checkpoint is feasible, the arm is negative.

`far_preserved`, `mid_mean_ok` and `overall_ok` are the Stage 1 definitions
([`stage1/03f_probe_c_settings.md`](stage1/03f_probe_c_settings.md) §4):

- `far_guard_pass`: far c03 ≥ .90, far mean ≥ .410, far min ≥ .273;
- `far_margin_floor = .273 + 0.5 × (B0_far_min − .273)`;
- `far_preserved = far_guard_pass ∧ far_c03 ≥ B0_far_c03 ∧ far_mean_delta ≥ −.005 ∧
  far_min ≥ far_margin_floor`;
- `mid_mean_ok = training mid mean gain ≥ .02`;
- `overall_ok = overall c03 ≥ B0 ∧ overall mean ≥ B0_mean − .005`.

Old-logic verdict on the selected checkpoint:

- **Positive old-logic signal:** far_preserved + overall_ok + mid mean gain ≥ .02 **and**
  (training mid c03 gains ≥ 1 frame, or the maximum failing-mid gain ≥ .10).
- **Partial:** far_preserved + overall_ok + mid mean gain ≥ .02, but neither coverage nor
  failing-frame condition is met.
- **Negative:** no feasible checkpoint, or mid mean gain < .02, or overall fails.

No threshold, delta, λ, lr, round count, base or checkpoint rule is changed after seeing the
result. A positive is still n=1 base / one deterministic training run / five evaluation seeds;
it requires independent replication before any adoption claim. If both arms are negative, report
that and return to the new existence logic; do not rescue the old logic by tuning.

---

## 5. Commands and outputs

Server defaults: repo `/data3/luqi/yxing/stereo_PhysicalAttack`, Python
`/data3/luqi/yxing/conda_env/dpa/bin/python`. From the repository root:

```bash
# 1. CPU math / anchor / readback checks (also run automatically before full training)
bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_oldlogic.sh --preflight

# 2. 2-round smoke on two GPUs, then a 5-seed report on r1..r2 (validates the full pipeline)
bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_oldlogic.sh --smoke 0 1

# 3. full 60-round two-arm training (two GPUs; one GPU runs the arms sequentially)
bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_oldlogic.sh 0 1

# 4. five-seed CRN report and old-logic verdict after training
bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_oldlogic.sh --report
```

`--report` automatically uses the checkpoints present in both arm directories; set
`REPORT_ROUNDS="..."` to override.

Outputs under `results/temporal/scale_multiplex/D2/oldlogic/`:

- `oldlogic_P_parent/` and `oldlogic_H_hinge/`: `roundNNN/{_unit.npy,_b1.npy,_detail.npy,
  _readback.txt,effect_curve.png,...}`, `effect.csv`, `metrics.csv`; H also has
  `far_hinge.csv` and `far_hinge_b0.csv`.
- `effect.csv`/`metrics.csv` are training-time diagnostics. In H, far hinge frames are labelled
  `split=2` (they receive no mid data gradient) and their training-time far predictions use the
  paired RNG state; the five-seed CRN `report/` re-evaluates saved `_unit.npy` files and is the
  authoritative result.
- `report/`: `report.txt`, `verdicts.json`, `condition_summary.csv`, `arm_summary.csv`,
  `summary.csv`, `per_frame.csv`, `units/*.npy`, `manifest.json`.
- Logs: `logs/oldlogic_P_parent.log`, `logs/oldlogic_H_hinge.log`, `logs/report.log`.

`exp.d2_far_hinge` and `exp.d2_far_hinge_delta` are default-OFF config keys in
[`src/config/temporal/deeppruner.py`](../../../src/config/temporal/deeppruner.py); old D2 runs are
unchanged. The trainer change is confined to `src/opt_video_case_d2.py`; pure hinge/selection
logic is in [`src/utils/d2_oldlogic.py`](../../../src/utils/d2_oldlogic.py); report and tests are
in [`experiments/probes/scale_multiplex/d2_scale_multiplex/`](../../../experiments/probes/scale_multiplex/d2_scale_multiplex/).

---

## 6. Relation to the new existence logic

This is deliberately **not** a scale-band decomposition, crossover, double dissociation or
single-scale sufficiency test. It only asks whether the old optimize-under-coarse-anchor route
has a far-safe mid-effective point on the fixed r250 base. It does not unhold Stage 1.5 and does
not replace Gates A or B in the existence review. Its outcome is evidence for the old logic
(reported in §7) and a **witness input** to Gate A; its saved assets are used only as
forward-only stimuli, not retrained, and the result is not itself a scale-composition proof.

---

## 7. Result (2026-12-30)

Formal report: `results/temporal/scale_multiplex/D2/oldlogic/report/` (`report.txt`,
`verdicts.json`, `condition_summary.csv`, `per_frame.csv`). Smoke also passed. B0 parity against
Stage 1 passed all 9 checks; each checkpoint's `_readback.txt` reports parent-readback errors
≤ 6e-8 and the expected `d2_oldlogic`/`d2_far_hinge` flags; neither arm log has a Traceback
(only the pre-existing mask-size warning).

### 7.1 Pre-registered verdict

| arm | selected checkpoint | far c03 / mean / min | overall c03 / mean | mid c03 / mean | mid mean gain | failing max gain | verdict |
|---|---|---|---|---|---:|---:|---|
| B0 | — | 1.000 / .4359 / .3121 | .8966 / .4377 | .7273 / .3405 | — | — | reference |
| P parent-only | none | .9167 / .4338 / .2770 | .9310 / .4993 | .9091 / .4915 | +.1510 | +.4099 | **negative**: no far-preserved checkpoint |
| H far-hinge | r060 | **1.000 / .4471 / .3247** | **.9655 / .4992** | **.9091 / .4829** | **+.1424** | **+.3745** | **positive old-logic signal** |

All values are training frames under the five-seed CRN report (H r060 selected by the
pre-registered rule: highest mid mean among feasible checkpoints). B0's mid c03 is 8/11; both
P and H reach 10/11. H improves every band and the whole window: mid mean +.1424, overall
c03 +2 training frames (.8966 → .9655), all-37 c03 .8649 → .9730, and holdout c03 .750 → 1.000
(holdout mean .3515 → .4576). Near remains 1.000 c03 for both arms. P improves mid similarly
but loses the hard far frame 271 (far c03 .917, far min .277 < floor .2926) and therefore has
no feasible checkpoint.

Across the trajectory, H is already feasible and positive from r020 onward (mid mean
+.1116, mid c03 +1, far c03 1.000), not only at r060; P is never feasible. H r010 has a
transient far miss on frame 270 (far c03 .917, min .2859) and overall c03 .862; it recovers by
r020. P's far loss is persistent (far c03 .833 at r010–r040, .917 at r050–r060).

### 7.2 Far-hinge mechanism check

`oldlogic_H_hinge/far_hinge.csv` shows the one-sided hinge is active on **121/720
frame-rounds** (16.8%), mean 2.0 of 12 frames per round, in **58/60 rounds**; the maximum
deficit is +.0217. Activity concentrates on the same hard far frames where P degrades most:
frame 270 (10 active rounds), 271 (51), 272 (27), 273 (26), 275 (4), 281 (3).

At r060, P's largest far losses versus B0 are frames 271 (−.0378), 273 (−.0500), 272
(−.0198) and 270 (−.0092); H's far frames 270/271 instead improve (+.0232/+.0099), and its
far mean/min improve versus B0. The hinge is one-sided, so it does not reward far improvement;
what the P/H contrast establishes is that the structural G0 anchor alone is insufficient and
the far-response hinge is doing the protective work. The observed far improvement in H is
beneficial but should not be read as a separate far-enhancement objective.

### 7.3 Robustness caveat: seed-averaged far criterion and checkpoint choice

The pre-registered `far_preserved` uses the Stage 1 convention: average suppression across the
five evaluation seeds per frame, then compute coverage. Under that criterion H r060 has far
c03 1.000. Per-seed absolute coverage is slightly weaker at the hardest frame:

- B0 itself has seed-2 far c03 .917 (frame 270 = .2712; far min .2712).
- H r060 has seed-2 far c03 .917 (frame 270 = .2969); it improves far mean/min versus B0 on
  **every** seed and matches or beats B0's far c03 on every seed. The other four seeds have
  far c03 1.000.
- H r040 is the only checkpoint with far c03 1.000 on **all five seeds** (far min ≥ .3011), but
  its mid c03 is .818 on seed 4 (mean .9091). H r040 has mid mean +.1286, overall c03 .9655
  and far mean/min .4490/.3269.
- P r060 has far c03 .833–.917 across seeds and far min .2411–.2829; it is below B0 on far in
  every seed.

So H r060 is the pre-registered primary result (highest mid mean among feasible checkpoints),
while H r040 is the more conservative far-robust checkpoint for traceability on a future revisit.
Do not silently swap the primary checkpoint; if a per-seed far-safety rule is wanted on a future
revisit, it must be pre-registered separately. The seed-2 threshold dip at frame 270 also means "far-safe" at
r060 is not absolute on every victim RNG realization; it is a mean-metric result with improved
same-seed margins over B0.

### 7.4 Interpretation

- **Positive old-logic signal, not adoption.** On this base, a G1 refinement optimized for mid
  under the frozen G0 parent is far-safe and mid-effective only when the far-response hinge is
  active. This is stronger than the Stage 1 static graft (which gave mid mean +.027 with no
  mid-coverage gain) and, on these training bands, is above the previously reported B1/CAP81
  profiles (different base and recipe; not a controlled cross-study comparison).
- **The coarse anchor alone is not enough.** P has the same mid objective and even slightly
  higher mid mean (+.1510) but leaks far (one far frame below .3, far min .277, 0/5 seeds with
  far c03 1.0). The P/H contrast attributes the far safety to the hinge, not to the G0 anchor.
- **Scope limits.** One base (r250), one deterministic optimization run per arm, and five
  *evaluation* seeds (not independent training seeds/anchors). This is not a scale-band
  separability/crossover test and does not by itself answer the new two-gate existence review;
  it supplies a digital witness and forward-only stimuli for Gate A, not the mechanism verdict.
- **Not physical-deployment evidence.** H r060 is a continuous-tone G1 board trained and
  evaluated with the clean area4 digital forward. It does not establish distance robustness or
  physical deployment. In this project "physical deployment" primarily means the texture's
  **distance robustness**; the DepthVanish naive priors (black/white, sparse, high
  distinguishability) are a separate design axis to carry into future temporal candidates. See
  [`../foundations/distance_robustness_and_depthvanish_priors.md`](../foundations/distance_robustness_and_depthvanish_priors.md).
- **Stop decision (user, 2026-12-30).** Stop this branch here; no immediate replication,
  physical claim, or follow-up training is planned. The result side-provides a **multiplex
  success possibility** (H far-safe/mid-effective, P far-leaking control); it is archived and can
  be revisited later if needed. H r040 remains the conservative far-robust checkpoint and H r060
  the pre-registered mean-selected one, recorded for traceability only. If revisited, the
  candidate should be re-thought with the distance-robustness priors above rather than treating
  continuous-tone H r060 as deployable.
