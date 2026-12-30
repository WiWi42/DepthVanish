# D2 old-logic refinement probe: coarse-anchored G1 optimization for mid

**Status (2026-12-30).** **Implemented; server run pending.** This is a bounded attempt at the
old "build/optimize a refinement under a far coarse anchor" logic, to be run **before** the new
scale-channel existence logic. It is not a result and does not reopen Stage 1.5. The new
existence review remains the main gate; see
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
not replace Tier 0–4 in the existence review. Its outcome is evidence for the old logic; either
way, the next main-line step remains freezing and running the Tier 1–3 core protocol.
