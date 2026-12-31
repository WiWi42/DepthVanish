# Route 1b high-legibility packet and naive scan — exact settings

> **ARCHIVED / SUPERSEDED (2026-12-31).** The default Route 1b packet completed **negative**
> for high legibility; the scan was aborted/incomplete (S2 teardown exit 134 triggered fail-fast
> cleanup). This document is kept as the historical record of that line. It is **not** the
> redesign. See [legibility_route1b_result.md](legibility_route1b_result.md) and the
> observation-consistency redesign draft
> [`../redesign/observation_consistency_design.md`](../redesign/observation_consistency_design.md).

**Status (2026-12-31, archived).** This document was the exact settings record for the Route 1b
packet and scan before they ran. The default packet has since completed and is archived; the scan
was aborted. This document is kept as the historical settings record for every experiment and the
implementation map. Frozen protocol: [`legibility_stage0_route1_protocol.md`](legibility_stage0_route1_protocol.md);
Stage 0 result (S6 skipped): [`legibility_stage0_result.md`](legibility_stage0_result.md).

All arms stay on the current line: **unit 32×45, N=4 (4×4) tiles, board 128×181 (181st column zero
pad), faithful `area4`, base B0 r250, G0 8×9, G1 16×18, no G2, DeepPruner, 37-frame window
270–306, `period_k=1`**. H/P/B0 are controls only; the archived old-logic branch is not reopened.

---

## 1. Shared boundary, data and optimizer

| item | fixed value for every Route 1b arm |
|---|---|
| base / anchor | B0 = D3a strict const/seed2024 r250 `_unit.npy`, SHA-256 `47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2` |
| geometry | unit 32×45; 4×4 tiles; board 128×181; G0 8×9 (4×5 board-px cells); G1 16×18 (2×2/2×3 board-px cells); **no G2** |
| initialization | G0 = B0; G1 = zero detail; round 0 is exactly B0 (verified ≤1e-5 in preflight/trainer) |
| trainable | R1b/C0/scan: G0 8×9 + zero-mean-per-G0 G1 detail (216 DOF); R1a: G1 detail only, G0 frozen at B0 |
| data gradient frames | mid only: 286–290, 295–300 (11 frames) |
| far hinge frames | 270–276, 281–285 (12 frames), hinge-only, no far data loss |
| near (report only) | 301–306 (6 frames), no gradient |
| holdout (report only) | 277–280, 291–294 (8 frames), never gradient and never used for selection |
| training overall | 29 frames = 12 far + 11 mid + 6 near |
| data loss | equalized MSE on 11 mid frames against the `period_k=1` target; per-frame unit-direction equalization (`equalize_frames=true`), same as H/P |
| far protection | one-sided hinge vs paired B0 reference on 12 far frames: `deficit = s_B0 − s_cand − 0.005`; active when positive; squared penalty; weight 1.0; active frames contribute a unit-norm gradient direction added after the mid rescale, same as H |
| near / far data / G2 | none; far frames are hinge-only; no near stage; no G2 |
| forward | clean `area4` (`deploy.area_samples=4`), continuous tone (`binarize_ste=false`), no EOT/PSF/quantization (`eot_psf_range=(0,0)`, `eot_shift_px=0`), grayscale (`patch.colored=false`) |
| determinism | `exp.deterministic=true`, `exp.strict_deterministic=true`, fixed torch/numpy/cv2 seeds, CUBLAS workspace config, single-threaded BLAS |
| optimizer | Adam, constant learning rate (arm-specific below), 60 rounds (S7: 120), checkpoint every 10 |
| eval | same Stage 1/old-logic evaluator: area4, five victim RNG seeds 0–4 with common random numbers; 37 frames; training-frame selection; holdout report-only |
| raw old regularizers | **off**: `model.loss.alpha=0`, `model.loss.gamma=0`; only the calibrated cell-level clarity loss below is used |

`G1 zero-mean per G0` is an exact algebraic projection: `B1 = U1(G0) + w1` with
`C1(B1) = G0`, where `w1 = project_w1(raw) = raw − U1(C1 raw)`; the full unit is
`U2(B1)`. For trainable G0+G1, clamping first clamps G0 to [−0.5, 0.5], then projects each
parent's four G1 children onto the tone box with weighted mean equal to that G0, preserving exact
`C1(B1) = G0`. Every checkpoint saves `_unit.npy`, `_g0.npy`, `_b1.npy`, `_detail.npy` and
`_readback.txt`.

---

## 2. Cell-level clarity loss (frozen default)

```text
L_clarity = λ_TV0 · TV(G0) + λ_ent0 · H0(G0) + λ_TV1 · TV(B1) + λ_E1 · E1(w1)
```

| term | exact definition | grid | default state |
|---|---|---|---|
| `TV0` | `mean(|dx|) + mean(|dy|)` over adjacent cells (finite differences; horizontal and vertical means summed) | G0 8×9 | on (R1b share 60%) |
| `H0` | mean binary entropy of tone `p = clip(G0 + 0.5, 1e-6, 1−1e-6)`: `−p log p − (1−p) log(1−p)` | G0 8×9 | on (R1b share 5%) |
| `TV1` | same `TV` form on `B1 = U1(G0) + w1` | B1 16×18 | on (R1b share 35%) |
| `E1` | `mean(w1²)`, where `w1 = B1 − U1(G0)` is the projected G1 detail | G1 16×18 | **off** by default; S10 only (15%) |

G1 entropy is **off** for every arm in v1. TV is cell-level, not the raw full-board old `gamma`
regularizer; entropy is applied to the tone-normalized G0 cells, not to the old full-board
`alpha` form.

### 2.1 Gradient-share calibration (round 0 / B0)

The budget is calibrated **once at round 1**, whose board state is exactly B0:

1. The 11 mid frames are forwarded and their equalized mid-data gradient is mapped to the arm's
   trainable-parameter space. Its norm is the reference `||g_mid||` (the effective equalized
   mid-data gradient after the same `s` rescale used by H/P).
2. Each active clarity term receives target gradient norm
   `target_i = clarity_total × share_i × ||g_mid||`.
3. `λ_i = target_i / ||g_term_i(B0)||` where the gradient is taken in the same trainable-parameter
   space. For the G0-clarity terms of R1b/scan this is `[G0, raw]`; for R1a it is `[raw]` only.
4. If an active **G1 term** has zero gradient at exact zero detail (`E1` always; `TV1` in the
   unlikely event its boundary contributions cancel), it is measured at a deterministic projected
   G0-zero-mean Gaussian G1 probe with RMS **0.01**, seed **0**, then the G1 state is reset to
   zero exactly. Probe identity/std/seed and all raw gradients are recorded in
   `clarity_calibration.json`, the checkpoint readback, and the run log.
5. λ is fixed for the whole run; there is no mid-run weight adjustment. Every round logs
   `mid`, `TV0`, `ent0`, `TV1` (and `E1` when present) raw gradient norms, scaled norms,
   term values, combined clarity norm, component sum, target budget and G0/G1 energy in
   `clarity.csv`.

The **component sum** of scaled term norms equals `clarity_total × active_share × ||g_mid||` at
B0. The norm of the **combined** clarity gradient is also logged; by the triangle inequality it is
≤ the component sum (it is not forced to equal the budget). `clarity.csv` records both.

The `||g_mid||` reference is a parameter-space effective gradient, not the raw full-board norm.
That is the correct denominator for the optimizer-space share. The combined clarity gradient is
added to the data+hinge parameter gradient before a single Adam step.

### 2.2 Effective clarity budgets by arm

`clarity_total` is the nominal budget; `active_share` is the sum of the shares of the terms that
actually exist for that arm. `effective = clarity_total × active_share`.

- **R1b / S1 / S2 / S3 / S4 / S7 / S8 / S9:** all three G0/B1 terms active; effective = nominal
  (4%, 2%, 8%, 4%, 4%, 4%, 4%, 4% respectively).
- **R1a:** G0 is frozen, so only the default B1-TV component exists. Its share is 35% of the 4%
  budget → **effective 1.4%** of the mid-data gradient at B0. This is the literal G1-only subset
  of the default clarity loss; it is **not** renormalized to 4%. S5 is the complementary G0-only
  arm (2.6%).
- **S5:** G1 TV off; G0 TV 60% + G0 entropy 5% → **effective 2.6%**.
- **C0:** clarity off; active terms none; **effective 0%**. Raw term norms are still logged for
  diagnosis, but all λ are zero and no clarity gradient is applied.
- **S10:** all four terms active; effective 4%. `E1` has zero gradient at exact zero detail, so
  its λ is probe-calibrated and **its round-1 active contribution is zero**; the combined/component
  clarity gradient at round 1 is therefore below 4% until G1 detail emerges. This is expected and
  is visible in `clarity.csv`; the fixed λ is used from round 1 onward.

---

## 3. Default Route 1b packet

One deterministic training run per arm; five evaluation seeds 0–4.

| arm | purpose | G0 | G1 | clarity total | shares TV0 / H0 / TV1 / E1 | active terms | effective clarity | rounds | lr |
|---|---|---|---|---|---:|---|---:|---:|---:|
| **R1b** (main) | trainable G0+G1, reconstruct clear coarse + interior, mid objective + far hinge | trainable from B0 | trainable zero-mean | 4% | 0.60 / 0.05 / 0.35 / 0 | TV0+H0+TV1 | **4.0%** | 60 | 0.01 |
| **R1a** (control) | isolate G1 clarity; G0 stays B0's grey layout | **frozen B0** | trainable zero-mean | 4% | 0.00 / 0.00 / 0.35 / 0 | TV1 only | **1.4%** | 60 | 0.01 |
| **C0** (control) | same G0+G1 capacity as R1b without clarity; isolates the attack cost | trainable from B0 | trainable zero-mean | 0% | 0 / 0 / 0 / 0 | none | **0%** | 60 | 0.01 |

All three use the shared boundary above, far hinge on (delta .005, weight 1.0), mid-only data,
checkpoint every 10 (r010–r060), and the same five-seed CRN report.

Existing controls (not retrained): **B0 r250**, **H r040**, **H r060**, **P r060**; see §5.

---

## 4. Naive sensitivity scan (exploratory, after the default report)

All scan arms use the same B0, frames, far hinge, optimizer (unless the scanned factor is lr/rounds),
data loss, evaluation and selection rules. The scan is exploratory: every arm is reported; a scan
winner does not replace the default primary without a separately pre-registered confirmation.

| arm | factor changed | stage | G0 | clarity total | shares TV0 / H0 / TV1 / E1 | active terms | effective clarity | rounds | lr | note |
|---|---|---|---|---:|---|---:|---:|---:|---:|---|
| **S1** | lower clarity strength | g0g1 | trainable | 2% | 0.60 / 0.05 / 0.35 / 0 | TV0+H0+TV1 | 2.0% | 60 | 0.01 | same 60/5/35 split |
| **S2** | higher clarity strength | g0g1 | trainable | 8% | 0.60 / 0.05 / 0.35 / 0 | TV0+H0+TV1 | 8.0% | 60 | 0.01 | same split |
| **S3** | entropy off | g0g1 | trainable | 4% | 0.65 / 0.00 / 0.35 / 0 | TV0+TV1 | 4.0% | 60 | 0.01 | G0 TV rebalanced to 65% |
| **S4** | more entropy | g0g1 | trainable | 4% | 0.50 / 0.15 / 0.35 / 0 | TV0+H0+TV1 | 4.0% | 60 | 0.01 | G0 TV 50%, H0 15% |
| **S5** | G1 clarity off | g0g1 | trainable | 4% | 0.60 / 0.05 / 0.00 / 0 | TV0+H0 | **2.6%** | 60 | 0.01 | G0-only clarity |
| **S6** | clear G0 init | — | — | — | — | — | — | — | — | **SKIPPED** (Stage 0: no visually clear + far-safe `B0-G0-K*`; see Stage 0 result) |
| **S7** | longer training | g0g1 | trainable | 4% | 0.60 / 0.05 / 0.35 / 0 | TV0+H0+TV1 | 4.0% | **120** | 0.01 | checkpoints r010–r120 |
| **S8** | lower lr | g0g1 | trainable | 4% | 0.60 / 0.05 / 0.35 / 0 | TV0+H0+TV1 | 4.0% | 60 | **0.005** | default loss |
| **S9** | higher lr | g0g1 | trainable | 4% | 0.60 / 0.05 / 0.35 / 0 | TV0+H0+TV1 | 4.0% | 60 | **0.02** | default loss |
| **S10** | G1 energy on | g0g1 | trainable | 4% | 0.55 / 0.05 / 0.25 / 0.15 | TV0+H0+TV1+E1 | 4.0% | 60 | 0.01 | E1 calibrated at G1 probe (RMS .01, seed 0); round-1 E1 contribution 0 |

S6 is recorded as skipped in `settings.csv`, the scan report and the launcher; it is not executed.
The scan report includes controls + R1b (default primary reference) + S1–S5, S7–S10 = 70
conditions. The default report includes controls + R1b/R1a/C0 = 22 conditions.

---

## 5. Controls (existing archived assets, not retrained)

| control | source | role | reference (five-seed CRN, training frames) |
|---|---|---|---|
| **B0_zero** | D3a strict const/seed2024 r250 anchor | same-run baseline / far upper anchor | far c03 1.000 / mean .436 / min .312; mid c03 .727 / mean .341; overall c03 .897 / mean .438; holdout c03 .750 |
| **H_r040** | old-logic H far-hinge r040 | conservative far-safe far-hinge control | far c03 1.000 / mean .449 / min .327; mid c03 .909 / mean .469; overall c03 .966 / mean .493; holdout 1.000 |
| **H_r060** | old-logic H far-hinge r060 | attack upper bound / far-hinge reference; not a clarity witness | far c03 1.000 / mean .447 / min .325; mid c03 .909 / mean .483; overall c03 .966 / mean .499; holdout 1.000 |
| **P_r060** | old-logic P parent-only r060 | far-leak control (no hinge) | far c03 .917 / mean .434 / min .277; mid c03 .909 / mean .492; overall c03 .931; holdout 1.000; far-safe 0 |

Controls are evaluated in every report and are not subject to the visual clarity gate. Their
contact sheets are included for reference. Old-logic H/P assets are read as-is; the archived
training branch is not restarted.

---

## 6. Evaluation, visual gate and selection

### 6.1 Attack metrics and feasibility

Same as H/P and Stage 0:

- `suppression s_i = 1 − mean(pred_disp_i)/mean(gt_disp_i)` in the patch; per-band far/mid/near
  c03 (coverage@0.30), mean, min; training overall and holdout.
- **far safety / `far_preserved`**:
  `far_guard` (far c03 ≥ .90, far mean ≥ .410, far min ≥ .273) **and**
  `far c03 ≥ B0 far c03` **and** `far mean ≥ B0 far mean − .005` **and**
  `far min ≥ far_margin_floor`, where `far_margin_floor = .273 + 0.5·(B0_far_min − .273)`.
- **overall_ok**: training overall c03 ≥ B0 overall c03 and overall mean ≥ B0 overall mean − .005.
- **feasible** = `far_preserved ∧ overall_ok`.
- Mid mean gain = candidate training-mid mean − B0 training-mid mean. Mid-positive condition
  = mid mean gain ≥ .02 **and** (mid c03 gain ≥ 1 training frame **or** max failing-mid frame gain
  ≥ .10; failing training mid frames are 297, 298, 300). Same as H/P.

### 6.2 Clarity panel

Compute at G0 8×9, B1 16×18 and full 32×45: Otsu same-cluster adjacency, midtone fraction
(`|u|<.15`), tone share (`|u|>.25`), std, edge density, high-frequency share, bright/dark
connected-component counts/largest fraction, and G0/G1 energy share. The report writes
`clarity_audit.csv`, per-condition contact sheets (`contact_sheets/<condition>.png`) and per-arm
overview sheets (`contact_sheets/arms/<arm>.png`), plus full boards (`boards/`).

**User visual review is the primary clarity gate.** No numeric clarity threshold is frozen; the
panel is a monitor and a way to detect regressions. Proxy metrics are reported but do not
auto-accept a board.

### 6.3 Selection and verdicts

- **Attack-primary** (reported regardless of visual review): feasible checkpoint with the highest
  training-mid mean; ties on mid c03, then later round. This is an attack-only diagnostic, **not**
  a legibility selection.
- **Visual clarity gate**: review the contact sheets, copy
  `<report>/visual_review_template.json` to `<report>/visual_review.json`, set each arm checkpoint
  to `true` (accepted), `false` (rejected), or leave `null`/absent (pending). Then run the CPU-only
  reclassification (`--reclassify-default` / `--reclassify-scan` or `--mode report`). Controls are
  excluded from the visual gate.
- **Legibility selection**: among feasible **and visually accepted** checkpoints, choose the
  highest training-mid mean; ties break on the later round. Holdout never participates.
- **Positive legibility result**: feasible + visually accepted + mid mean gain ≥ .02 and (mid c03
  gain ≥ 1 frame or max failing-mid gain ≥ .10).
- **Partial**: feasible + visually accepted + mid mean gain ≥ .02, but neither coverage nor
  failing-frame condition.
- **Negative for legibility**: no feasible visually accepted checkpoint, feasible but mid mean gain
  < .02, or all feasible checkpoints visually rejected. If visual review is pending, the report
  declares neither positive nor negative; it lists the feasible pending checkpoints and the
  attack-primary reference.
- A clarity-pass checkpoint that is not attack-feasible, or an attack-feasible checkpoint that is
  not visually accepted, cannot be selected.

The report writes `arm_summary.csv`, `condition_summary.csv`, `controls_summary.csv`,
`verdicts.json` and `report.txt` with these rules. `visual_review_status.json` and
`visual_review_template.json` make the gate state explicit.

---

## 7. Implementation map

### 7.1 Code

| file | role |
|---|---|
| [`src/utils/d2_legibility.py`](../../../src/utils/d2_legibility.py) | torch-free frozen arm profiles, effective clarity budgets, settings validation, S6 skip, selection/verdict rules |
| [`src/utils/d2_clarity.py`](../../../src/utils/d2_clarity.py) | differentiable cell-level TV0/H0/TV1/E1, gradient-share calibration, deterministic G1 probe, per-round clarity gradient application |
| [`src/utils/d2_hierarchy.py`](../../../src/utils/d2_hierarchy.py) | new `stage='g0g1'` trainable-G0+G1 board; exact G0/G1 readback, joint clamp, `_g0.npy` state |
| [`src/opt_video_case_d2.py`](../../../src/opt_video_case_d2.py) | new `exp.d2_legibility=1` branch: protocol guards, clarity calibration/logging, parameter-space gradient assembly, `_g0.npy`/readback artifacts; old-logic path remains default-off and intact |
| [`experiments/probes/scale_multiplex/d2_scale_multiplex/d2_legibility_report.py`](../../../experiments/probes/scale_multiplex/d2_scale_multiplex/d2_legibility_report.py) | prepare (validation, clarity panel, contact sheets) / sharded GPU eval / CPU report + visual review reclassification |
| [`.../d2_legibility_selftest.py`](../../../experiments/probes/scale_multiplex/d2_scale_multiplex/d2_legibility_selftest.py) | pure-Python profile/selection tests plus optional Torch board/clamp/calibration/gradient tests |
| [`.../launch_d2_legibility.sh`](../../../experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh) | smoke / default / scan / report / reclassify orchestration |
| [`.../d2_preflight.py`](../../../experiments/probes/scale_multiplex/d2_scale_multiplex/d2_preflight.py) | extended `--stage g0g1` preflight (G0+G1 readback, joint clamp, G0/G1 gradients); g1/g2 unchanged |

### 7.2 Config keys (all default off / inert unless `exp.d2_legibility=1`)

`exp.d2_legibility=1`, `exp.d2_arm=<arm>`, `exp.d2_stage=g0g1|g1`, `exp.d2_legibility_smoke=0|1`,
`exp.d2_clarity_total`, `exp.d2_clarity_share_tv0`, `exp.d2_clarity_share_ent0`,
`exp.d2_clarity_share_tv1`, `exp.d2_clarity_share_energy1`, `exp.d2_clarity_probe_std=0.01`,
`exp.d2_clarity_probe_seed=0`, plus the shared `d2_anchor`, `d2_anchor_sha256`, `d2_far_hinge=1`,
`d2_far_hinge_delta=0.005`. The trainer validates every arm's stage/rounds/lr/checkpoint/clarity
shares/hinge against the frozen profile and refuses mislabeled settings.

`exp.d2_legibility_smoke=1` is an explicit **2-round / checkpoint-1 plumbing test for R1b only**;
it keeps R1b stage/clarity/hinge settings, logs/records `smoke=1`, and is rejected by the report.
It is not a scientific result.

### 7.3 Artifacts

Per run (default root `results/temporal/scale_multiplex/D2/legibility_route1b/runs/`):
`<arm>/log.log`, `legibility_protocol.json`, `clarity_calibration.json`, `clarity.csv` (per-round
gradient norms, term values, G0/G1 energy), `far_hinge.csv`, `far_hinge_b0.csv`, `metrics.csv`,
`effect.csv`, `proxies.csv`, `roundNNN/_{unit,g0,b1,detail}.npy`, `_readback.txt`, and standard
render images. Report outputs go to `<root>/report_default/` and `<root>/report_scan/`.

`_readback.txt` records stage, arm, anchor SHA, clarity settings and calibrated λ, determinism
flags, hinge delta, and exact G0/G1/unit readback errors. The report re-validates every artifact
algebraically (`C1 B1 = G0`, `C2 B2 = B1`, `U2 B1 = unit`, `detail = w1`, tone box, calibration
targets); a stale or mixed folder is rejected rather than silently reported.

---

## 8. Server usage

Defaults on the server: repo `/data3/luqi/yxing/stereo_PhysicalAttack`, Python
`/data3/luqi/yxing/conda_env/dpa/bin/python`, dataset `/data3/luqi/yxing/dataset/Virtual_KITTI2`,
checkpoint `src/model/_checkpoints/DeepPruner-best-kitti.tar`, mask
`assets/masks/scene18_frame296_som_id5_mask.jpg.png`, B0 path/SHA as in §1.

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack
git pull
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
```

Replace `0 1 2 3 4 5` below with the actual six idle, distinct GPU IDs shown by `nvidia-smi`.
One or two GPUs are also supported (lower `REPORT_SHARDS` if fewer than six are available).

With six GPUs:

- **default packet:** there are only three arms (R1b/R1a/C0), so default training runs all
  three concurrently on three GPUs; the 22-condition default report evaluates in six shards;
- **scan:** the nine arms are scheduled by a dynamic queue over all six GPUs: S7 (120 rounds)
  starts first with S1–S5, and S8–S10 start as soon as any 60-round arm frees a GPU, so six
  GPUs stay busy; the 70-condition scan report evaluates in six shards;
- the queue is portable Bash (done-marker polling; `POLL_SECONDS` default 3), and a queued arm
  starts as soon as a GPU is released. Training a single arm is not data-parallel, so the
  three-arm default stage cannot use more than three GPUs for training.

```bash
# 0) CPU preflight (no GPU): grid, old-logic, legibility self-tests, g0g1+g1 preflight
bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --preflight

# 1) 2-round R1b plumbing smoke (NOT reportable; optional but recommended before the full run)
GPUS="0 1 2 3 4 5" bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --smoke

# 2) default packet: R1b + R1a + C0 training, then 22-condition report (controls + 18 ckpts)
GPUS="0 1 2 3 4 5" bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --default

# 3) visual review is the primary clarity gate: inspect contact sheets, fill visual_review.json
#    (copy visual_review_template.json; true=accepted, false=rejected, null=pending), then:
bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --reclassify-default

# 4) scan after the default report: S1-S5 + S7-S10 (S6 skipped), 70-condition report
GPUS="0 1 2 3 4 5" bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --scan

# 5) apply scan visual review without GPU re-evaluation
bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --reclassify-scan
```

Or run the whole sequence (`preflight -> default -> report_default -> scan -> report_scan`) in one
command with `--all`. Other modes: `--train-default`, `--train-scan`, `--report-default`,
`--report-scan`. `FORCE=1` reruns training and is destructive to that run dir; `KEEP_SHARDS=1`
keeps existing report shards. `VISUAL_REVIEW=/path/file.json`, `VISUAL_PASS=cond1,cond2` and
`VISUAL_REJECT=cond` can be supplied to report/reclassify modes.

**Visual review workflow.** The first report run writes `contact_sheets/`, `contact_sheets/arms/`,
`boards/`, `clarity_audit.csv`, `visual_review_template.json` and
`visual_review_status.json`. Copy the template to `visual_review.json`, mark accepted/rejected
(leave `null` for pending), and run the CPU-only `--reclassify-*` mode. No GPU evaluation is
repeated; `report.txt`, `arm_summary.csv`, `condition_summary.csv`, `verdicts.json` and
`visual_review_status.json` are refreshed. Until a feasible checkpoint is marked accepted, the
report declares no legibility selection and no positive result.

**Report sharding/resume.** `--report-default` and `--report-scan` run prepare (CPU), then one
GPU eval shard per GPU (six with six GPUs), then CPU classification. If a shard fails, fix the cause and
rerun with `KEEP_SHARDS=1` to reuse completed shard CSVs (or rerun without it to evaluate all
conditions from scratch). `REPORT_SHARDS` may be lowered; it must not exceed the number of GPUs.

---

## 9. Exclusions and stop rules

- No geometry/N/base/G2 changes; no switch to 32×36/N=5; no `bandwidth` anchors.
- No old-logic retraining or reopening H/P tuning; H/P/B0 are controls only.
- No physical PSF/print/capture or cross-model evaluation yet; clean area4 first.
- No base/lr/round/weight sweep beyond S1–S10; no full factorial grid; no separate near stage; no
  full joint far+mid constraint before Route 2a far stage.
- **S6 is skipped** because Stage 0 found no visually clear and far-safe `B0-G0-K*` anchor.
- Do not judge clarity by `hf_share`/TV/one scalar alone; use G0/G1/full visual review + panel.
- Route 2a (far-only G0 then freeze-G0 mid) is implemented/frozen only if triggered after the
  default packet and naive scan; it is not part of this implementation.

---

## 10. Related documents

- Protocol v1: [`legibility_stage0_route1_protocol.md`](legibility_stage0_route1_protocol.md)
- Stage 0 result (K-tone fail, S6 skipped): [`legibility_stage0_result.md`](legibility_stage0_result.md)
- Route analysis: [`../foundations/legibility_and_route_analysis.md`](../foundations/legibility_and_route_analysis.md)
- Old-logic H/P controls: [`oldlogic_coarse_anchored_refinement.md`](oldlogic_coarse_anchored_refinement.md)
- Decision log: [`../decisions/P2_decision_tree.md`](../decisions/P2_decision_tree.md)
