# High-legibility scale multiplex: Stage 0 audit, Route 1b pilot, and naive sensitivity scan

> **ARCHIVED / SUPERSEDED (2026-12-31).** The Route 1b default packet completed **negative** for
> high legibility and the naive scan was aborted/incomplete. The algebraic G0/G1 block-mean
> readback + far-hinge formulation is superseded because it does not test camera
> far-observation consistency. See
> [legibility_route1b_result.md](legibility_route1b_result.md) and the redesign draft
> [`../redesign/observation_consistency_design.md`](../redesign/observation_consistency_design.md).
> This protocol is retained as the historical record of Stage 0 / Route 1b.

**Status (2026-12-31, protocol v1).** Frozen protocol for implementation. It follows the
[route analysis](../foundations/legibility_and_route_analysis.md) and stays strictly on the
current scale-multiplex line: **32×45 / N=4 / base r250 / G0 8×9 / G1 16×18 / faithful `area4` /
DeepPruner / 37-frame window**. `bandwidth` r100 is only the visual reference for high
legibility; no old-geometry anchor, no geometry switch. H/P/B0 are existing controls; the
archived old-logic training branch is not reopened — the new arms are a separate legibility
protocol.

**Goal.** Test, in the current line, whether a **high-legibility** patch (clear纹路, clustered
same colour, high contrast, few grey transitions; strict K=2 not required) can **preserve far and
improve mid**. The protocol runs (1) a forward-only Stage 0 audit and K-tone test, (2) the
default Route 1b pilot (R1b main, R1a and C0 controls), (3) a bounded **naive sensitivity scan**
around the default settings, and (4) a conditional Route 2a fallback. The default is the primary
protocol; the scan is exploratory and must be reported in full. **Stage 0 is implemented and
complete** (result: [`legibility_stage0_result.md`](legibility_stage0_result.md)). **Route 1b /
scan code is implemented** (settings: [`legibility_route1b_settings.md`](legibility_route1b_settings.md));
**no training has been run yet**.

---

## 1. Fixed boundary and controls

| item | value |
|---|---|
| geometry | unit 32×45, N=4 tiles (4×4), board 128×181 (181st col zero pad), `area4` |
| hierarchy | G0 8×9 (4×5 board-px cells) → G1 16×18 (2×2/2×3 cells); **no G2** |
| base | B0 r250 from D3a strict const/seed2024; far c03 1.000 / mid c03 .727 |
| victim / data | DeepPruner; scene18 frame296 id5; 37-frame window 270–306; `period_k=1` |
| forward | clean `area4`, continuous tone, strict deterministic, no EOT/PSF/quantization |
| controls | B0, H r040, H r060, P r060; five-seed CRN report (seeds 0–4) |
| inheritance | H/P/B0 assets reused only as controls/reference; old-logic training stays archived |

Frame sets (same as old-logic H/P):

- training far: 270–276, 281–285 (12 frames);
- training mid: 286–290, 295–300 (11 frames);
- near: 301–306 (6 frames), report-only;
- holdout: 277–280, 291–294 (8 frames), never gradient, report-only;
- training overall = 29 frames.

Near is content-free; **no separate near stage**.

---

## 2. Shared evaluation and clarity panel

### 2.1 Attack metrics

Reuse the existing evaluator and old-logic decision definitions:

- `suppression s_i = 1 − mean(pred_disp_i)/mean(gt_disp_i)` in the patch;
- report per band far/mid/near: coverage@0.3 (c03), mean, min; overall training and holdout;
- far safety (same as H/P): `far_guard ∧ far_c03 ≥ B0 ∧ far_mean_delta ≥ −.005 ∧
  far_min ≥ far_margin_floor`, `far_margin_floor = .273 + 0.5·(B0_far_min − .273)`;
- `overall_ok`: overall c03 ≥ B0 and overall mean ≥ B0_mean − .005;
- mid positive (same as H/P): mid mean gain ≥ .02 **and** (mid c03 gain ≥ 1 frame **or**
  max failing-mid gain ≥ .10);
- five evaluation seeds are victim RNG seeds, not training seeds; selection uses training frames
  only; holdout is report-only.

### 2.2 Clarity panel (visual review is primary)

Measure at **three levels**: G0 8×9, B1/G1 16×18, and full 32×45.

- spatial clustering: Otsu/2-means same-cluster adjacency, 3×3 majority uniformity, connected
  component count/size;
- tonal purity: midtone fraction (`|u| < .15`), tone share (`|u| > .25`), contrast `std`;
- structure/grain: edge density, high-frequency share, G1 energy share, component fragmentation;
- **visual contact sheets** of G0, B1 and full board.

The user's visual review is the **primary clarity gate**. The numeric panel is a monitor and a
way to detect regressions; no numeric clarity threshold is frozen in this protocol (it will be
calibrated from the Stage 0 contact sheets).

Why proxies cannot decide alone (measured on current anchors): B0 has same-colour adjacency
.967, midtone .194, edge .032, hf .083, 3 bright components; H r060 has .955/.157/.066/.122,
7 bright components; P r060 has .945/.161/.079/.127, 10 components. B0/H pass naive same-colour
and midtone thresholds yet are rejected visually; H/P show more fine-level fragmentation. The
panel must therefore be read together with G0/G1/full visual review.

---

## 3. Stage 0 — forward-only audit and K-tone tests (no training)

### 3.1 Current-anchor clarity audit

Inputs: B0 (G0-only), H r040, H r060, P r060; local report units (`B0_zero.npy`, `H_r040.npy`,
`H_r060.npy`, `P_r060.npy`) and round `_board.jpg` images.

Outputs:

1. clarity-panel table at G0, B1/G1 and full board for B0/H/P;
2. contact sheets: (a) G0 8×9 enlarged, (b) B1 16×18 enlarged, (c) full 32×45 tiled to the board;
3. diagnosis: which layer fails (B0 coarse grey layout? H/P G1 grain/fragmentation?).

Analysis-only; no training.

### 3.2 Forward-only K-tone transforms

Purpose: test whether a **clear version of a current far anchor** can retain attack without any
training, and obtain a possible Route 1b initialization. All transforms are at cell level (not
per-pixel), deterministic 1D k-means with quantile initialization:

| label | construction | what it tests |
|---|---|---|
| `B0-G0-K2` | quantize B0's 72 G0 values to 2 tones; lift 4×5 cells | clear two-cluster coarse layout |
| `B0-G0-K3` | same with 3 tones | near-binary coarse layout (K=3 accepted) |
| `H-B1-K2` | take H r060's 16×18 B1 cell values, quantize to 2 tones; lift | clear version of H's 16×18 grid |
| `H-B1-K3` | same with 3 tones | near-binary H variant |

Notes:

- `B0-G0-K*` keeps the 8×9 coarse layout; `H-B1-K*` quantizes H's 16×18 G1 cell grid (may change
  G0 parent means; forward-only, exact G0 readback not required).
- No entropy/TV training here; deterministic post-hoc quantization only.
- Evaluate under area4, same 37 frames and five evaluation seeds; report attack + clarity panel;
  visually inspect each transformed board. Include originals B0/H/P as references.

### 3.3 Stage 0 decision

1. If an `H-B1-K*` board is visually acceptable and passes far safety + overall + mid positive,
   record it as an already-clear far/mid witness; Route 1b is still useful to improve mid and
   measure tradeoffs.
2. If a `B0-G0-K*` board is visually acceptable and far-safe, record that a clear coarse far
   anchor is possible. If so, the best such board (K=3 preferred, K=2 if only that passes) is
   the **S6 initialization** in the naive scan (§6); the default Route 1b still starts from B0.
3. If clear K-tone boards lose far/mid, the current effect depends on continuous tone; Route 1b
   must reconstruct clarity while optimizing attack. Record and continue.
4. Stage 0 never trains and never retrains old-logic arms.

**Stage 0 result (2026-12-31):** B0 parity passed 9/9 and H/P replicated; all four K-tone
transforms failed far (B0_G0_K2/K3 and H_B1_K2/K3). **No clear candidate and no S6 initialization
exist; S6 is skipped.** Proceed with the default Route 1b packet using soft clarity loss.
See [`legibility_stage0_result.md`](legibility_stage0_result.md).

---

## 4. Default Route 1b pilot

### 4.1 Arms

All new arms use the same base B0, mid-only data, far hinge, fixed frame sets and 60-round
budget. H/P/B0 are controls; do not retrain them.

| arm | G0 | G1 | clarity loss | far hinge | purpose |
|---|---|---|---|---|---|
| **R1b (main)** | trainable | trainable (zero-mean per G0) | G0 + G1/B1 | on | anchor B0, reconstruct clear coarse + interior, mid objective |
| **R1a (control)** | frozen B0 | trainable | G1/B1 only | on | isolate G1 clarity; G0 remains B0's grey layout |
| **C0 (control)** | trainable | trainable | **off** | on | same capacity as R1b without clarity; isolates cost of clarity |
| existing B0 / H r060 / P r060 / H r040 | — | — | — | — | upper bound / far-leak / robustness controls |

Initialization: G0 = B0, G1 = zero detail, so round 0 equals B0. (§6 S6 is the only arm that
changes this initialization.)

### 4.2 Parameterization, data and far protection

- G0 8×9 trainable cell values + G1 16×18 trainable detail with exact zero-mean-per-G0
  projection; final unit lifted from G0/G1; no G2.
- R1a freezes G0 and optimizes G1 only (existing old-logic hierarchy valid); R1b/C0 require a
  new trainable-G0+G1 board mode.
- Data loss: equalized MSE on the 11 mid training frames against the D3/D2 `period_k=1` target,
  same as H/P.
- Far protection: one-sided far hinge on 12 training far frames relative to B0 (delta .005,
  weight 1.0), same as H. No far data loss in R1; far frames are hinge-only.
- Near and holdout are report-only; no near data/gradient.
- No far data term and no near stage in the pilot; if G0 reconstruction cannot preserve far
  under the hinge, that is a result, not something to rescue mid-run.

### 4.3 Clarity loss: frozen default

Use cell-level forms, not the raw full-board α=.1/γ=10 defaults (old-logic logs show those
gradients are effectively inert; the old sweep also showed strong entropy/STE binarization can
kill far/mid). **Default:**

```text
L_clarity = λ_TV0 · TV(G0) + λ_ent0 · H(G0) + λ_TV1 · TV(B1_16x18)
```

where `TV` = mean absolute finite difference on the cell grid, `H` = entropy of cell values,
and `B1 = lift(G0) + G1` is the 16×18 cell grid. **G1 entropy and G1 energy penalties are off
by default** (S10 tests G1 energy; G1 clarity off is S5).

**Default gradient-share calibration (at round 0):**

- total clarity gradient = **4%** of the mid-data gradient at B0;
- composition of the clarity gradient: **G0 TV 60%, G0 entropy 5%, B1/G1 TV 35%**;
- choose each λ so its gradient norm at initialization equals its target share × the mid-data
  gradient norm; log all five norms (`mid`, `TV0`, `ent0`, `TV1`) every round;
- if a G1 term has zero gradient at exact zero detail, calibrate it at a small deterministic G1
  probe (std .01), then reset G1 to zero; record the probe and λ.

The raw old α/γ values are not used. The default is TV-dominant/entropy-light. No mid-run weight
adjustment; a failed strength is a new pre-registered arm/protocol, not an in-run scan.

**Implementation clarification (R1a, S5, S10).** The calibration budget is the sum of the
component target norms at B0. R1a freezes G0, so its only active term is the default B1 TV
component (35% of the 4% budget = **1.4% effective**); it is not renormalized to 4%. S5 similarly
retains G0 TV 60% + G0 entropy 5% = **2.6% effective**. For S10, G1 energy has exactly zero
gradient at zero detail: its λ is calibrated at the deterministic G1 probe and its round-1 active
contribution is zero until G1 detail emerges. The combined clarity-gradient norm is logged
alongside the component sum; it is ≤ the component sum by the triangle inequality. Exact
definitions, per-arm effective budgets and calibration details are in
[`legibility_route1b_settings.md`](legibility_route1b_settings.md).

### 4.4 Optimizer and schedule

- Adam, constant lr **0.01**, **60 rounds**, checkpoint every 10 (same as H/P).
- One deterministic training run per arm; five evaluation seeds for the report.
- Strict determinism, equalize_frames=True, period_k=1, area4, continuous tone, `init_noise=0`,
  no EOT, no G2.
- Log per-round losses, far-hinge activity, clarity gradient norms, G0/G1 energy.

### 4.5 Evaluation, clarity gate and selection

For each arm and checkpoint (r010–r060):

1. Five-seed CRN report: far/mid/near c03/mean/min, overall, holdout; far safety/overall as in
   §2.1; hinge activity.
2. Clarity panel at G0, B1/G1, full board; contact sheets for visual review.
3. Selection rule:
   - feasible = `far_preserved ∧ overall_ok`;
   - clarity-pass = user visual acceptance + proxy panel (proxy thresholds calibrated after
     Stage 0; visual is primary);
   - among feasible **and clarity-pass** checkpoints, choose the highest training-mid mean
     (ties: later round). Holdout never used for selection;
   - if no feasible clarity-pass checkpoint, the arm is **negative for the legibility goal**
     (attack-only checkpoints still reported as capacity).
4. Positive legibility result: feasible + clarity-pass + mid mean gain ≥ .02 and (mid c03 gain
   ≥ 1 frame or failing-mid max gain ≥ .10), same attack thresholds as H/P, now with clarity.
   Report the criterion and the tradeoff vs H r060.

### 4.6 Default-packet interpretation

| outcome | reading | next step |
|---|---|---|
| R1b clear + far-safe + mid positive | direct high-legibility result; compare H/P/B0; C0 shows clarity cost | user review; then physical/cross-model only after acceptance |
| R1b attack preserved, clarity fails | clarity loss not enough; G1 grain or G0 layout remains | naive scan; if still failing, structured K-tone G0 or Route 2a as a new protocol |
| R1b clear, far/mid fails | clear structure conflicts with far/mid; hinge cannot protect both | record tension; Route 2a or relax palette/geometry; no in-run rescue |
| C0 ≈ R1b attack without clarity, H/P attack | G0 co-adaptation adds capacity but not clarity; C0 documents cost | use as control |
| R1a fails but R1b works | G0 reconstruction is necessary; G1-only cleaning insufficient | mainline R1b |
| R1a ≈ R1b | G0 layout already acceptable; G1 cleaning enough | simpler route |

---

## 5. Naive sensitivity scan (exploratory, after the default packet)

Some settings can strongly change the clarity/attack tradeoff. After the default packet
(R1b, R1a, C0, plus Stage 0 and controls) has been run and reported, run a **bounded naive
one-factor-at-a-time scan** around the default. Do not treat the default as the only choice.
The scan is **exploratory**: report every arm, do not silently replace the default primary, and
do not adjust the default after seeing results. A scan setting that looks better can only be
promoted through a separately pre-registered confirmation (new protocol; e.g. fresh evaluation
seeds or a second far-effective base, to be decided then).

All scan arms use the same base B0, frame sets, far hinge, optimizer and 5-seed CRN report as
§4 unless the scanned factor is the one changed. Each arm follows the same evaluation/selection
rules; holdout remains report-only.

| arm | factor changed from default | setting |
|---|---|---|
| S1 | clarity strength lower | total clarity gradient 2%; split 60/5/35 |
| S2 | clarity strength higher | total clarity gradient 8%; split 60/5/35 |
| S3 | no entropy | total 4%; G0 TV 65%, G0 entropy 0%, G1 TV 35% |
| S4 | more entropy | total 4%; G0 TV 50%, G0 entropy 15%, G1 TV 35% |
| S5 | G1 clarity off | G1 TV 0; keep G0 TV 60%, G0 entropy 5% (actual total clarity 2.6%) |
| S6 | clear G0 initialization | initialize G0 from best Stage 0 clear `B0-G0-K*` (K=3 preferred, K=2 if only that passes; **skip/record if none is visual + far-safe**); **Stage 0 result: none passed; S6 is skipped**; default loss |
| S7 | longer training | 120 rounds, lr .01; default loss |
| S8 | lower lr | lr .005, 60 rounds; default loss |
| S9 | higher lr | lr .02, 60 rounds; default loss |
| S10 | G1 energy on | total 4%; split G0 TV 55%, G0 entropy 5%, G1 TV 25%, G1 energy 15%; calibrate G1 energy at the same small deterministic G1 probe |

**Sensitive factors covered:** clarity strength/composition (S1–S4, S10), G1 clarity (S5),
G0 initialization (S6), training duration (S7) and learning rate (S8–S9). Stage 0 already
scans the K=2/K=3 palette forward-only. **Not scanned:** base, geometry, far hinge delta/weight,
near stage, visual clarity threshold. Changing far hinge tolerance would redefine the far-safety
endpoint, so it is deliberately outside this scan.

**Scan reporting:** for every scan arm report clarity-pass, far safety, overall, mid, per-band
and holdout metrics, G0/G1 energy and hinge activity; mark the default primary separately.
Do not average scan arms together or present a scan winner as confirmed without a separate
confirmation. If the default is clearly poor but a scan arm is strong, report both and decide on
a follow-up protocol explicitly.

---

## 6. Route 2a fallback (conditional; freeze a separate protocol only if triggered)

Trigger: after the default packet and naive scan, no clear, far-safe checkpoint exists, or the
G0 layout cannot be made clear without losing far.

1. **R2a-Far (G0 only).** Optimize G0 8×9 with far data on the 12 training far frames
   (equalized MSE, period_k=1) + G0 clarity loss (TV/entropy), starting from B0; no mid data, no
   G1; 60 rounds/checkpoints every 10; evaluate far and G0 clarity. Select a clear G0 far carrier
   that satisfies the same far-safety criteria and visual clarity.
2. **R2a-Mid.** Freeze/strongly anchor the selected G0; optimize G1 with mid data, clarity loss
   on B1/G1, and far hinge, as in Route 1a.
3. **Stop rules.** If R2a-Far cannot produce a clear far-safe G0, do not run the mid stage; report
   the clarity+far tension. Do **not** run full joint far+mid constraints (2b), add a near stage,
   or sweep weights/bases in the same protocol.

Detailed R2a settings are frozen only if triggered.

---

## 7. Implementation checklist (Stage 0 + Route 1b/scan implemented)

**Implemented for Stage 0** (forward-only; no training code changes):

- clarity-metrics + contact-sheet script for G0/B1/full;
- deterministic 1D K-means K=2/K=3 transforms for B0-G0 and H-B1;
- forward-only evaluator for arbitrary 32×45 units under area4 + five-seed CRN (reuse the
  old-logic/Stage 1 evaluator; add a `--unit` mode or small wrapper).

Files:

- [`d2_legibility_stage0.py`](../../../experiments/probes/scale_multiplex/d2_scale_multiplex/d2_legibility_stage0.py)
  — prepare / two-shard eval / report;
- [`d2_legibility_stage0_selftest.py`](../../../experiments/probes/scale_multiplex/d2_scale_multiplex/d2_legibility_stage0_selftest.py)
  — CPU self-tests of K-means, clarity metrics, G0/G1 energy, contact sheets and current-line
  condition construction;
- [`launch_d2_stage0.sh`](../../../experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage0.sh)
  — CPU prepare, one GPU shard per device, CPU report.

**Server run commands (two idle GPUs; replace `<idle1>`/`<idle2>` after checking
`nvidia-smi`):**

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack
git pull
GPUS="<idle1> <idle2>" bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage0.sh
```

This runs prepare → two parallel eval shards → report, and writes under
`results/temporal/scale_multiplex/D2/legibility_stage0/`:
`stage0_report.txt`, `stage0_summary.csv`, `summary.csv`, `clarity_audit.csv`,
`contact_sheets/<condition>.png`, `units/`, `shards/`, `logs/`.

Optional staged execution / debugging:

```bash
bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage0.sh --prepare-only
GPUS="<idle1> <idle2>" bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage0.sh --eval-only
bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage0.sh --report-only
```

The launcher defaults to repo `/data3/luqi/yxing/stereo_PhysicalAttack`, Python
`/data3/luqi/yxing/conda_env/dpa/bin/python`, dataset `/data3/luqi/yxing/dataset/Virtual_KITTI2`,
checkpoint `src/model/_checkpoints/DeepPruner-best-kitti.tar`, and mask
`assets/masks/scene18_frame296_som_id5_mask.jpg.png`. `GPUS` is required for eval/full runs;
it may list two or more idle devices (round-robin shards). `MIN_FREE_MIB` defaults to 20000.

**Implemented for Route 1b / naive scan** (old-logic H/P and all default-off paths unchanged):

- trainable-G0+G1 board mode (`stage='g0g1'`): trainable G0 8×9 + trainable G1 16×18
  zero-mean-per-G0 detail, exact readback, joint clamp, no G2, `_g0.npy` artifact;
- cell-level clarity losses (G0 TV, G0 binary entropy, B1 TV, optional G1 energy),
  gradient-share calibration at B0, deterministic G1 probe, per-round clarity/gradient/energy
  logging, `clarity_calibration.json`;
- Route 1b trainer branch (`exp.d2_legibility=1`) with strict arm validation, parameter-space
  gradient assembly, far hinge, mid-only data and old α/γ disabled; default-off and separate from
  `exp.d2_oldlogic=1`;
- report/evaluator extension with controls, 22-condition default / 70-condition scan reports,
  clarity panel, contact sheets, visual-review template/reclassification and selection/verdicts;
- scan orchestration for S1–S10 with S6 recorded as skipped; strict settings flags default off;
  no changes to archived H/P/B0 artifacts.

Files:

- [`src/utils/d2_legibility.py`](../../../src/utils/d2_legibility.py) — torch-free arm profiles,
  effective clarity budgets, settings validation and selection rules;
- [`src/utils/d2_clarity.py`](../../../src/utils/d2_clarity.py) — cell-level losses, calibration,
  G1 probe, clarity gradient application;
- [`src/utils/d2_hierarchy.py`](../../../src/utils/d2_hierarchy.py) — `g0g1` board mode;
- [`src/opt_video_case_d2.py`](../../../src/opt_video_case_d2.py) — Route 1b trainer branch;
- [`d2_legibility_report.py`](../../../experiments/probes/scale_multiplex/d2_scale_multiplex/d2_legibility_report.py)
  — prepare / sharded eval / report;
- [`d2_legibility_selftest.py`](../../../experiments/probes/scale_multiplex/d2_scale_multiplex/d2_legibility_selftest.py)
  — pure-Python and Torch self-tests;
- [`launch_d2_legibility.sh`](../../../experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh)
  — preflight / smoke / default / scan / report / reclassify orchestration;
- [`d2_preflight.py`](../../../experiments/probes/scale_multiplex/d2_scale_multiplex/d2_preflight.py)
  — extended with `--stage g0g1` (g1/g2 unchanged).

Exact per-arm settings, formulas, calibration semantics, effective budgets and visual-review
workflow: [`legibility_route1b_settings.md`](legibility_route1b_settings.md).

**Server commands (replace `0 1 2 3 4 5` with the actual six idle GPU IDs; details in the settings document):**

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack
git pull
bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --preflight
GPUS="0 1 2 3 4 5" bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --smoke
GPUS="0 1 2 3 4 5" bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --default
# inspect report_default/contact_sheets, fill report_default/visual_review.json, then:
bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --reclassify-default
GPUS="0 1 2 3 4 5" bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --scan
bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --reclassify-scan
```

`--smoke` is a 2-round/checkpoint-1 R1b plumbing test only; it is marked `smoke=1` in artifacts
and is rejected by the report. `--all` runs preflight → default packet/report → scan/report.
`--reclassify-*` applies a filled `visual_review.json` on CPU without repeating GPU evaluation.
Training uses a dynamic GPU queue (S7 runs throughout while 60-round scan arms refill freed
GPUs); report shards default to one GPU each (six with six GPUs); `KEEP_SHARDS=1` resumes from
completed shard CSVs.

Route 2a: far-only G0 mode + freeze-G0 mid mode; implement only if triggered.

---

## 8. Exclusions

- No geometry/N/base/G2 changes; no switch to 32×36/N=5; no `bandwidth` anchors.
- No old-logic retraining or reopening H/P tuning; H/P/B0 are controls only.
- No physical PSF/print/capture or cross-model evaluation yet; clean area4 first.
- No base/lr/round/weight sweep beyond the bounded S1–S10 scan; no full factorial grid; no
  naive far-only→phase2 curriculum; no separate near stage; no full joint far+mid constraint
  before Route 2a far stage.
- Do not judge clarity by `hf_share`/TV/one scalar alone; use G0/G1/full visual review + panel.

---

## 9. Frozen defaults and governance

- **Default clarity loss:** G0 TV 60% + G0 entropy 5% + B1/G1 TV 35% of a 4% total clarity
  gradient share; G1 entropy/energy off; G0 initialized from B0; 60 rounds, lr .01.
- **Default arms:** R1b (main), R1a (G1-only control), C0 (no-clarity control); existing B0/H/P.
- **Far safety, overall, mid-positive, data splits, five-seed CRN and selection** are as in §2
  and §4; holdout never selects.
- **Stage 0** K=2/K=3 transforms and visual audit run first, without training.
- **Naive scan S1–S10** runs only after the default packet is reported; it is exploratory and
  all arms are reported.
- Any change to these defaults, the selection rule or far-safety endpoint requires a new
  protocol version, not an in-run adjustment.

---

## 10. Related documents

- Stage 0 result (no clear K-tone candidate; S6 skipped):
  [`legibility_stage0_result.md`](legibility_stage0_result.md)
- Route 1b / scan exact settings, calibration semantics and server workflow:
  [`legibility_route1b_settings.md`](legibility_route1b_settings.md)
- Route analysis and scope:
  [`../foundations/legibility_and_route_analysis.md`](../foundations/legibility_and_route_analysis.md)
- Existence review (legibility update):
  [`../00_scale_channel_existence_review.md`](../00_scale_channel_existence_review.md)
- Old-logic H/P result and archived branch:
  [`oldlogic_coarse_anchored_refinement.md`](oldlogic_coarse_anchored_refinement.md)
- D3a base recipe: [`../history/D3_trajectory_objective.md`](../history/D3_trajectory_objective.md)
- D0/D1 far-scale evidence:
  [`../history/D0_scale_frontier.md`](../history/D0_scale_frontier.md),
  [`../history/D1_legal_envelope.md`](../history/D1_legal_envelope.md)
- Bandwidth visual concept and old entropy/TV caution:
  [`../../background/bandwidth_cap_experiments.md`](../../background/bandwidth_cap_experiments.md),
  [`../../background/patch_scale_design.md`](../../background/patch_scale_design.md)
- Decision log: [`../decisions/P2_decision_tree.md`](../decisions/P2_decision_tree.md)
