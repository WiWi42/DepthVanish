# D2 — Scale-multiplexed refinement: three-stage mid-level plan (v0.3)

> **Update 2026-12-30 — existence reopened; Stage 1.5 on hold.** The Stage 1 static-screen
> result recorded below is historical evidence, not a settled existence verdict. The earlier
> pre-review decision ("constrained existence/carrier signal ... next Stage 1.5") is reopened
> by [`../00_scale_channel_existence_review.md`](../00_scale_channel_existence_review.md):
> fixed-r250 static G2 compatibility does not test the core scale-channel structure. No base
> selection, Stage 2 design or training should start until that review's two gates (A mechanism,
> B distance-robust realization) are settled and interpreted.

**Status (2026-12-29).** **v0.3 framework (revised v0.2 sequence); the previous v0.1
single-implementation training plan is superseded.** The big question of D2 is whether **scale multiplex** — a single static patch
whose far-effective coarse pattern is refined by nested, inherited finer structures that
reconstruct back to the coarse parent — is a reasonable and effective way to improve the whole
trajectory. v0.1 committed too early to one concrete instance and one training recipe, and its
LR/smoke investigation drifted into low-level optimization settings. The user asked for a
mid-level reorganization into three stages; this document records that structure. **The Stage 1
design was approved on 2026-12-29 and is recorded in the dedicated protocol
[`03a_protocol.md`](stage1/03a_protocol.md). The Step 0 + Probe A minimal-first-packet
settings are frozen in [`03b_step0_probe_a_settings.md`](stage1/03b_step0_probe_a_settings.md), and the
forward-only runner/launcher are implemented. The first Step 0 server run completed (10 boards)
and parity failed on fine-detail archived comparisons. A second run gave identical results and
traced the real cause to DeepPruner's stochastic PatchMatch sampler in eval mode; Stage 1 now
evaluates every condition under fixed seeds `(0,1,2,3,4)` with common random numbers and
seed-averaged metrics. **The five-seed Step 0 rerun passed all gates on 2026-12-29. Probe A
then ran and was negative for all tested graft/random conditions (§4); the G2-only (1-px) scale
was not tested. A focused G2-only Probe B has now run and is mixed/near-positive (§4): no
frozen positive, but FULL1 G2-only s=.50/1.00 is far-clean with mid mean +.0267/+.0325 and
misses only the failing-frame +.10 component; random G2 and HSTRIPE leak far, and CHECKER is
far-safe but weaker mid. Stage 1 was unresolved at that point; a fresh-victim-seed confirmation (seeds 5–9) is
now complete and is a reproducible partial signal: FULL1 G2 s=.50/1.00 reproduce far-clean/
overall-ok and mid mean +.0286/+.0341, but failing-frame max +.0744/+.0800 remains below +.10;
the frame-270 far margin is threshold-fragile, random controls fail the far guard, CHECKER is
far-safe/weak, and HSTRIPE s=1.00 meets mid_gain_ok but fails far guard. See
[`03d_probe_b_confirm_settings.md`](stage1/03d_probe_b_confirm_settings.md) §6.
The pre-registered partial branch applies: no threshold lowering or seed reroll. **Probe
B-amend** (G0-grain microtexture organization under actual far preservation) has now run and
is **negative for the tested G0-grain organization set**: no G0MICRO organization reaches
`far_preserved_window`; the bridges reproduce Probe B exactly; the FULL1 reference is the only
window=1 calibration; vstripe/diag/mosaic2/random fail both far and mid (mid mean
−.160/−.014/−.066/−.098). **Probe C** (inheritance/constraint attribution plus a minimal
actual-far sampling tolerance) is recorded in
[`03f_probe_c_settings.md`](stage1/03f_probe_c_settings.md) and has now run
(`TECHNICAL: PASS`, 345.9 s): **no old positive (`positive_raw=0`), but the inherited and
actual-far-constrained FULL1 G2 s=.50 carriers reach `far_preserved_window=1`; FREE/FLAT/RANDOM
controls fail; FARCONS HSTRIPE recovers the far guard but misses the full window.** **Stage 1
static-screen result (2026-12-30; pre-review): constrained compatibility signal on the fixed
r250 base (sufficiently strong partial); existence reopened and Stage 1.5 on hold per the
2026-12-30 review.** Base-round selection
(including the r140/r200/r250 late-round overfitting concern) and the former Probe D are
deferred to a **Stage 1.5 base-selection gate** after the existence decision and before
Stage 2 design. Current existence results remain conditional on the fixed r250 base. Stage
2/3 settings remain to be discussed and frozen.**

---

## 1. The big question and four levels

**Big question.** Is scale multiplex effective for this project?

To answer it without confusing a local implementation issue with the scientific question, split
the problem into four levels:

| level | question | current status / role |
|---|---|---|
| **1. Existence** | Is there any fine structure that is effectively invisible at far under the actual forward/victim, yet produces a useful mid effect? | not yet established; first priority |
| **2. Mechanism** | Does nested inheritance/reverse reconstruction carry such a structure better than independent fine layers or weighted superposition? | next after existence signal |
| **3. Optimization** | Can a training procedure find and retain such a structure? | lr, trust region, projection, checkpoints belong here |
| **4. Generalization** | Does it hold across anchors, seeds, holdout frames, and eventually print/capture? | after a method works on the primary anchor |

The earlier v0.1 draft mostly tested level 3 on one instance. **Hyperparameters such as learning
rate, trust-region details, checkpoint spacing and projection iteration are low-level engineering
choices; they should not become the content of D2.**

---

## 2. What the LR pilot already tells us

After the 2-round smoke at lr=0.1 showed one-step far collapse, a 20-round LR stability pilot was
run from the same anchor (`D2/pilot/lr{0.01,0.02,0.05}_g1`). Summary at round 20 (training frames
used for far guard; all-37/holdout shown for context; zero-detail reference from the pilot
baseline):

| run | train c03 | train mean | train far c03/mean/min | mid c03 (all) | all-37 c03 / mean | holdout c03 | far guard at r20 |
|---|---:|---:|---|---:|---|---:|---|
| zero-detail anchor ref | .8966 | .4374 | 1.000/.437/.301 | .667 | .865 / .419 | .750 | - |
| `lr=0.01` r20 | .8966 | **.469** | **1.000/.451/.304** | **.733** | **.892 / .461** | **.875** | PASS |
| `lr=0.02` r20 | .8621 | .456 | .917/.454/.294 | .667 | .838 / .439 | .750 | PASS |
| `lr=0.05` r20 | .8621 | .441 | .917/.451/.296 | .667 | .838 / .433 | .750 | PASS |

Readback errors across all pilot checkpoints are ≤ 9e-8; all three runs completed cleanly. For
`lr=0.01` at r20:

- all-37 coverage rises .865 → .892 (one additional frame, holdout frame 293 fixed from .036 to
  .306), with no coverage loss; mean .419 → .461; holdout c03 .750 → .875;
- train far guard passes at r20, and training overall coverage is unchanged while mean/worst
  improve (a partial-positive signal under the old overall-first rule);
- however, **far guard was not monotonic**: it failed at r2/r4 (train far c03 .833) and
  r10/r12 (.917/.833), and passed from r14 onward; detail amplitude at r20 reached about ±.19;
- this is one 20-round run on one anchor and one seed; it is **not** a D2 result or a recipe.

Interpretation: the pilot gives an encouraging existence/effectiveness signal worth a proper
mid-level investigation, while also showing that far preservation is not automatically guaranteed
through the training trajectory. The right response is not to keep tuning lr; it is to first test
whether far-safe, mid-effective structure exists and which mid-level representation/constraint
choices matter.

**Step 0 CRN re-evaluation note (2026-12-29).** The archived pilot numbers above are single
victim RNG realizations: DeepPruner's PatchMatch sampler uses `torch.rand`/`.uniform_` in eval.
Re-evaluating the saved `lr=0.01` r20 unit under fixed seeds 0–4 gives: train overall c03
`.8966`, train mean `.468`, train far c03/mean/min `1.000/.452/.311`, all-37 c03/mean
`.865/.459`, holdout c03 `.750`; mid training mean `.400` vs B0 `.341` (gain +.059), best failing
frame gain +.131. Thus the **mean / mid / failing-frame gains replicate**, but the archived
coverage/holdout gain (`.892` / `.875`, including frame 293) does **not** replicate under these
seeds — it was a favorable victim RNG realization. Stage 1 therefore uses common random numbers
and five fixed seeds; all thresholds and the existence question are unchanged, but single-run
coverage flips of this kind must not be read as a board effect.

---

## 3. Relation to the v0.1 draft

**Retained as useful implementation/notation context:**

- coarse anchor `B0` = D3a strict `const/seed2024` r250 (SHA-256
  `47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2`);
- nested levels `G0 8×9` (4×5 board px) → `G1 16×18` (2×2 / 2×3 px cells) → `G2 32×45` (1×1 px);
- deterministic coarse-graining/lifting `C_s`, `U_s`, detail space `W_s = ker C_s`;
- overall-first evaluation and far protection; level-wise rollback (`B2 → B1 → B0`);
- working code/assets: `src/utils/d2_grid.py`, `src/utils/d2_hierarchy.py`,
  `src/opt_video_case_d2.py`, D2 preflight and LR pilot launchers; pilot results.

**Superseded as the active experiment plan:**

- the v0.1 `D2-A` (G1 300-round Adam training at one lr, checkpoint selection) and `D2-B`
  conditional protocol; those names are no longer the stage structure;
- the assumption that one fixed representation instance (one anchor, one G1 grid, block-mean
  constraints, D3a all-frame objective, one optimizer recipe) is “the” test of scale multiplex;
- using lr/trust-region/clamp tuning as the main D2 activity.

Old v0.1 details remain in git history and in
[`D2_design_brief_20261228.md`](D2_design_brief_20261228.md); the code remains available
for reuse in Stage 1/2 probes.

---

## 4. Stage 1 — Existence and mechanism feasibility probes

**Status.** The Stage 1 design was approved by the user on 2026-12-29 and is recorded in the
dedicated protocol [`03a_protocol.md`](stage1/03a_protocol.md). The Step 0
(reference/parity) + Probe A (known-effective graft) settings are frozen in
[`03b_step0_probe_a_settings.md`](stage1/03b_step0_probe_a_settings.md), including the D0 32×36 → target 32×45
geometry bridge. The forward-only runner and launcher are implemented; no Stage 1 server run
had completed before the first Step 0 run. The first two Step 0 runs evaluated all 10 reference
boards and produced identical results; GT/`u_px`/geometry matched the archives, while
fine-detail predictions differed because the victim's PatchMatch sampler is stochastic even in
eval. The runner now uses fixed-seed common random numbers over `(0,1,2,3,4)` and seed-averaged
metrics; B0 seed-0 parity, D0 mean sanity and the geometry bridge are gates, pilot/D0 coverage
are report-only. Probe B (G2-only) ran and is mixed/near-positive; its settings and result are
recorded in [`03c_probe_b_g2_settings.md`](stage1/03c_probe_b_g2_settings.md);
the fresh-seed confirmation is recorded in
[`03d_probe_b_confirm_settings.md`](stage1/03d_probe_b_confirm_settings.md);
Probe B-amend is frozen in
[`03e_probe_b_amend_settings.md`](stage1/03e_probe_b_amend_settings.md) and
implemented; Probe C is frozen in
[`03f_probe_c_settings.md`](stage1/03f_probe_c_settings.md) and implemented.
Base selection and Probe D are deferred to the post-existence Stage 1.5 gate.
**The five-seed Step 0 rerun passed all gates on 2026-12-29**
(B0 seed-0 exact, D0 means within .005, bridge EQDP .867/.133 and FULL1 1.000/.533); seed noise
and threshold checks are recorded in [`03b_step0_probe_a_settings.md`](stage1/03b_step0_probe_a_settings.md)
§2.2. **Probe A then completed and was negative for the tested graft/random conditions**;
**Probe B (G2-only) then completed and is mixed/near-positive**. Both results are recorded below.

**Implementation (2026-12-29).** New forward-only code:
`src/utils/d2_stage1_boards.py` (resampling, target G0/G1/G2 decomposition, exact inherited
graft), `src/utils/d2_stage1_analysis.py` (summary/screen rules),
`src/utils/d2_stage1_steps.py` (per-step seeds/conditions), and
`experiments/probes/scale_multiplex/d2_scale_multiplex/d2_stage1_probe.py` + `launch_d2_stage1.sh` (Step 0,
Probe A, Probe B and the Probe B confirmation, with a Step 0 `PARITY: PASS` gate before any
probe). Local pure-NumPy self-tests pass. The server sequence is `STEP=step0`, then
`STEP=probe_a` / `STEP=probe_b_g2` / `STEP=probe_b_confirm` only after parity PASS.

**First two Step 0 runs (2026-12-29).** All 10 reference conditions ran (~106 s). B0 matched the
D2 baseline closely; the geometry bridge passed for both sources (EQDP: resampled mid c03 1.000,
target-G0 envelope .200; FULL1: .933 vs .467). Parity failed on the pilot reference and some D0
coverage values: GT/`u_px`, patch corners and visible range matched the archives, but
fine-detail victim predictions differed (e.g. pilot holdout frame 293 suppression .239 vs
archived .306). A second run with GPU board rendering gave identical results, disproving the
CPU/GPU hypothesis. Root cause: DeepPruner's PatchMatch `DisparityInitialization` and
`RandomSampler` draw `torch.rand`/`.uniform_` in eval; archived D2/D0 values are single RNG
realizations. Stage 1 now uses common random numbers over five fixed seeds and seed-averaged
metrics, with per-seed columns and `seed_summary.csv`; B0 seed-0 parity, D0 mean sanity and the
bridge are gates, while pilot/D0 coverage are report-only. The five-seed Step 0 rerun then
passed; Probe A then ran and was negative for the tested graft/random conditions (see below).

**Probe A result (2026-12-29).** All 19 conditions completed in 817 s with `TECHNICAL: PASS`.
No condition met the positive screen (`positive_raw=0`, `specific_positive=0`). Only B0 was
far-clean and overall-ok; no graft/random condition met the mid-gain criteria. Far guard passed
only for FULL1 s=.25 G1/G1+G2 and s=.25 random controls, but all lost a far frame (farthest frame
270; EQDP s=.25 lost 270/271). Best graft mid-mean gains were tiny (+.009 FULL1 G1+G2 s=.25,
 +.006 FULL1 G1 s=.25); other graft mid-mean gains were negative. Best failing-frame gains were
+.100/+.103 (frame 300) but several other mid frames degraded and overall train c03 fell .034
(FULL1) / .069 (EQDP) at s=.25. G1+G2 showed no consistent benefit over G1; random controls were
worse on mid mean. Seed-paired deltas show far mean fell in every seed for all graft conditions.
Interpretation: naive D0-detail graft under block-mean inheritance is negative in the tested
design space; block-mean preservation alone is not sufficient for actual far safety. Existence
is not yet closed: (i) the Step 0 pilot r20 G1 reference still meets the far-clean/mid-effective
screen, and (ii) a G2-only (1-px) layer was never tested — G1+G2 always included G1, and G1
cells are ~0.8–1.9 image px at far, whereas G2 pixels are ~0.4–0.65 at far and ~0.7–1.2 at mid.
A focused G2-only Probe B scale test was then proposed, implemented and settings-frozen in
[`03c_probe_b_g2_settings.md`](stage1/03c_probe_b_g2_settings.md): 19 conditions
(B0, EQDP/FULL1 G2-only graft, matched random G2 controls, checkerboard and horizontal-stripe
G2 patterns at scales {.25,.50,1.00}), 5-seed CRN, same screening gates. Its result follows.

**Probe B result (2026-12-29).** Probe B completed all 19 conditions (`TECHNICAL: PASS`,
1210.4 s) with **no frozen positive** (`positive_raw=0`, `specific_positive=0`). It is
mixed/near-positive rather than simply negative: `FULL1__g2_graft_s0.50` and `_s1.00` are
far-clean and overall-ok, with mid mean gains +.0267/+.0325 (all five seeds ≥ .02) and
failing-frame gains +.051/+.060/+.073 and +.085/+.059/+.093. The failing-frame maximum
(+.0730/+.0926) still misses the pre-registered +.10 component, so `mid_gain_ok=0` and
`positive_raw=0`; the FULL1 candidates keep training mid c03 .727 and no failing frame crosses
.3. Matched random G2 controls give near-zero or negative mid mean and leak far at frames
270/271; HSTRIPE has larger mid gains but also leaks far (far min .2429 at s=1.00); CHECKER is
far-safe at every scale but its mid gain at s=1.00 is only +.0183. Far preservation is
average-level: B0 itself loses far frame 270 in seed 2, and FULL1 s=.50/1.00 additionally
lose it in seed 4 (far c03 .917, overall .862 there); at s=1.00 far mean is slightly lower in
every seed. G2-only is therefore pattern/direction-dependent, not uniformly far-invisible.
Because the frozen screen was missed and candidate coverage did not move, Stage 1 remains
unresolved. A small pre-registered fresh-victim-seed confirmation (seeds 5–9) of the
near-positive conditions and controls was frozen in
[`03d_probe_b_confirm_settings.md`](stage1/03d_probe_b_confirm_settings.md) and
has now run, with thresholds unchanged; full table, control amplitude note and reading of
Probe B are in
[`03c_probe_b_g2_settings.md`](stage1/03c_probe_b_g2_settings.md) §5.1.

**Probe B confirmation result (2026-12-29).** The follow-up is a pre-registered 10-condition
subset of Probe B — B0; FULL1 G2 graft and matched random at s=.25/.50/1.00; CHECKER s=1.00;
HSTRIPE s=.50/1.00 — on fresh victim seeds 5–9 with identical boards and unchanged thresholds.
The primary readout is FULL1 G2 s=.50/1.00; EQDP G2 s=.25 is excluded. Confirmation requires
`positive_raw=1` and `specific_positive=1` on at least one primary candidate; a reproducible
far-clean + mid-mean ≥ .02 partial signal without the failing-frame +.10 component leads to
the constraint/co-adaptation question (Probe C or Stage 2), with no threshold lowering or
seed rerolls. The run completed all 10 conditions (`TECHNICAL: PASS`, 1071.0 s) with boards
identical to Probe B (max absolute difference 0.0) and **no frozen positive**:
`positive_raw_conditions=0`, `specific_positive_conditions=0`. On seeds 5–9, FULL1 G2
s=.50/1.00 are far-clean and overall-ok with mid mean gains +.0286/+.0341 (all five seeds
≥ .02), but failing-frame maxima +.0744/+.0800 still miss +.10. All FULL1 random controls fail
the far guard; CHECKER remains far-safe (far c03 1.000) but mid +.0180; HSTRIPE s=1.00 meets
`mid_gain_ok` (+.0415, max failing +.1214) but fails the far guard (far min .2298). B0 itself
lost frame 270 on this seed set (far c03 .9167 vs 1.000 in Probe B); primary far coverage is
equal to or better than same-seed B0, but far mean is only neutral at s=.50 and slightly lower
at s=1.00, and pooled over ten seeds frame 270 sits on the .3 threshold (.3035 B0 vs
.2994/.2904 candidates). Mid coverage is unchanged (.7273, no failing frame crosses .3).
This is the **reproducible-partial branch**; no threshold lowering or seed reroll, and the
next existence step is **Probe B-amend** (microtexture organization), then **Probe C**
(attribution/constraint); base selection is deferred to Stage 1.5. Full result:
[`03d_probe_b_confirm_settings.md`](stage1/03d_probe_b_confirm_settings.md) §6.

**Probe B-amend (frozen/implemented 2026-12-29).** The new existence angle asks whether, inside
a fixed G0 coarse grain (4x5 board px), different organizations of 1-px microtexture preserve
actual far response while improving mid response. The current r250 base is held fixed; base
selection is explicitly deferred. Six organizations are pre-registered — checker, hstripe,
vstripe, diag, mosaic2 and a matched random control — at one fixed pre-projection RMS
(`g2_ref_std` from Probe B); checker/hstripe are exact bridges to Probe B CHECKER/HSTRIPE
s=1.00, and FULL1 G2 s=1.00 is carried as the near-positive reference (8 conditions total).
G0 readback is exact while G1 is allowed to vary inside the grain; `far_preserved` /
`far_preserved_window` add a pre-registered continuous far-margin criterion. No amplitude or
base sweep. Settings:
[`03e_probe_b_amend_settings.md`](stage1/03e_probe_b_amend_settings.md);
runner/launcher and local tests are implemented.

**Probe B-amend result (2026-12-30).** The run completed all 8 conditions (`TECHNICAL: PASS`,
349.9 s). B0 and the checker/hstripe/FULL1 bridges reproduce Probe B exactly (unit max diff
0.0; all summary metrics equal). **No G0MICRO organization reaches `far_preserved_window`**:
checker is far-preserved but mid mean +.0183; hstripe has `mid_gain_ok` (+.0392, max failing
+.1263) but fails far guard/overall; vstripe/diag/mosaic2/random fail far preservation and have
negative mid mean gains (−.160/−.014/−.066/−.098), with mid c03 dropping to
.364/.636/.636/.545 and holdout c03 to .50/.75/.625/.625. The FULL1 reference is the only
window=1 condition (calibration, not a new organization). This is the all-fail/negative row of
03e §5: no new G0-grain organization window; do not add G0 patterns or reroll seeds; next is
Probe C (frozen in 03f; run complete; result below); base selection remains deferred to Stage
1.5. Full result:
[`03e_probe_b_amend_settings.md`](stage1/03e_probe_b_amend_settings.md) §6.

**Probe C (frozen/implemented 2026-12-30).** On the same fixed r250 base, Probe C compares
the near-positive FULL1 G2 s=.50 carrier with three attribution controls and a minimal
stronger actual-far constraint, plus the HSTRIPE s=1.00 stress case. Eight conditions:
`B0_zero`; exact Probe B bridges `INHERIT__FULL1_g2_s0.50` and
`INHERIT__HSTRIPE_g2_s1.00`; `FREE__FULL1_full_match` (full source detail G1+G2, no parent-mean
preservation, scaled/tone-clipped to the inherited board's post-clip pixel detail RMS);
`FLAT__FULL1_g2_s0.50` (constant B0-mean envelope + exact inherited detail);
`RANDOM__free_full_match` (fixed-seed free random detail at the same amplitude); and
`FARCONS__FULL1_g2_s0.50` / `FARCONS__HSTRIPE_g2_s1.00` (actual-far tolerance projection).
The FARCONS operator is built from the actual deployment homographies on the 12 training far
frames (270–276, 281–285), both stereo views, `area_samples=4` footprints and aligned 2x2
far-pixel blocks; the pre-registered constraint is far-detail RMS <= 0.50 of the carrier inside
the exact zero-G1/G0-mean subspace, applied by closed-form ridge projection with no amplitude
rescale. The primary readout remains `far_preserved_window`; seeds 0–4; no tolerance or base
sweep. Settings and decision logic:
[`03f_probe_c_settings.md`](stage1/03f_probe_c_settings.md). Runner/launcher and
local tests were implemented; the run is complete (result below).

**Probe C result and Stage 1 static-screen result (2026-12-30; pre-review).** The run completed all 8
conditions in 345.9 s (`TECHNICAL: PASS`, git `031e2e0`; seeds 0–4); B0 and both inherited
bridges reproduce Probe B exactly (unit max diff 0.0; all comparable metrics equal). The
actual-far operator used all 12 training far frames, both views, `area_samples=4` and 2x2
far-pixel blocks: 34,788 rows, effective rank 1152 equal to the parent-nullspace dimension, so
exact far consistency would force zero detail. Key results (B0: far 1.000/.4359/.3121, mid mean
.3405, overall .8966/.4377):

- `INHERIT__FULL1_g2_s0.50`: far 1.000/.4367/.3052, mid mean +.0267, overall .8966/.4501,
  **window=1**.
- `FARCONS__FULL1_g2_s0.50`: far 1.000/.4359/.3079, mid mean +.0242, overall .8966/.4487,
  **window=1**; far RMS ratio .500→.513, detail retention .787, exact G0/G1 readback.
- `FREE__FULL1_full_match`: far .833/.4072/.2368, mid gain +.0043, overall .8276/.4318,
  window=0. `FLAT__FULL1_g2_s0.50`: far c03 0, far mean −.0188, mid gain −.2582, overall
  .2414; coarse-envelope collapse. `RANDOM__free_full_match`: mid gain −.0766, window=0.
- `INHERIT__HSTRIPE_g2_s1.00`: far .917/.4280/.2429, mid gain +.0392, window=0 (far guard fail).
  `FARCONS__HSTRIPE_g2_s1.00`: far guard recovered (far .917/.4334/.2824, far mean Δ −.0024,
  far min .2429→.2824), mid gain +.0289, but far c03 .917 < B0 1.000, far min < floor .2926,
  overall c03 .862 < B0 .897 → window=0.
- No `positive_raw=1`; mid coverage remains .7273, failing-frame max +.093 < .10. Holdout c03
  .75 except FLAT; all-37 c03 .8649 for B0/FULL1 pair, .8378 for HSTRIPE pair.

**Stage 1 static-screen decision (pre-review; existence reopened 2026-12-30).** Probe C yields
a **constrained static compatibility/carrier signal** on fixed r250: the continuous
pre-registered window is reached by inherited and actual-far-constrained FULL1 G2 s=.50;
attribution supports parent-mean inheritance and the B0 coarse envelope; 0.50 tolerance
preserves the near-positive but is not sufficient for a full HSTRIPE window. This is neither an
adoption result nor old strict `positive_raw`, and far margins remain seed-sensitive. The
pre-review decision pointed to the **Stage 1.5 base-selection gate**; that gate is now **on
hold** because the static screen does not test the core scale-channel structure. No base is
chosen here and no Stage 2 design/training starts until the existence review is resolved. Full
result:
[`03f_probe_c_settings.md`](stage1/03f_probe_c_settings.md) §6.

**Goal.** Establish whether a fine structure exists that is far-safe under the actual
renderer/victim and produces a useful mid attack gain; and whether nested inheritance can carry
it. The stage uses forward-only probes, no sustained training, and no optimizer search.

**Approved probe suite (summary; details, readouts and controls in the protocol):**

- **A. Known-effective detail graft** — transfer the fine component of D0 full-resolution
  `EQDP/FULL1` boards onto `B0` under exact inheritance (G1-only and G1+G2), with same-run B0,
  source and random-detail controls. This is the primary existence witness.
- **B. Scale/visibility scan** — deterministic zero-mean patterns across candidate scales (G1
  2–3 board px, G2 1 px, G0 4–5 px control; insert an intermediate 3–4 px scale only if needed)
  and a small amplitude ladder. Map actual far leakage against mid response and test whether
  block-mean preservation is sufficient for actual far safety.
- **B-amend. G0-grain microtexture organization** — hold the G0 coarse grain and its value
  fixed; organize the 1-px detail inside the grain in different pre-registered ways (checker,
  hstripe, vstripe, diag, mosaic2, random) and check whether actual far response stays
  preserved while mid response changes. This adds texture organization under actual
  far-sampling preservation to the existence question; no amplitude/base sweep.
- **C. Inheritance/constraint attribution** — inherited versus free/unconstrained detail,
  B0+detail versus flat-coarse+detail, organization attribution, and a minimal stronger
  actual-far/sampling-aware constraint probe if leakage dominates. This separates
  nested-inheritance value from merely adding degrees of freedom.
- **D. Base/anchor selection** — moved out of the fixed-base existence sequence to a
  post-existence, pre-design **Stage 1.5 gate** (see below): base-round selection, the
  overfitting/stability check, and second dev anchor (`const/seed4` r290) if needed.

**Decision principle.** A positive Stage 1 signal requires far-safe, mid-effective inherited
detail with attribution controls; after the existence decision it proceeds to Stage 1.5 base
selection and then Stage 2, not straight to 300-round training. A negative result is reported
and D2 stops or revises the representation. The protocol records the readout definitions,
attribution logic, non-goals and settings-to-freeze list.

---

## 4.5 Stage 1.5 — Base selection gate (after existence, before design)

**Why it is here.** The existence probes A/B/B-confirm/B-amend/C run on the fixed current r250
base. That base is a late D3a checkpoint and may sit near a narrow far optimum; the earlier
question of a converged-but-not-overfit base (for example r140/r150–170, r200, r250) is
deferred until existence has been discussed, and must be resolved before entering design.
Keeping the base fixed now prevents base choice from rescuing or confounding the existence
question.

**Entry condition.** Existence must yield a positive or sufficiently strong partial signal;
otherwise report/revise the representation and do not enter base selection or design.
**Entry status (2026-12-30; updated):** **on hold.** Stage 1 produced a constrained static
compatibility signal on r250, but the existence gate has been reopened: the static screen does
not establish the core scale-channel structure. See
[`../00_scale_channel_existence_review.md`](../00_scale_channel_existence_review.md). Stage 1.5
resumes only after the renewed existence gate is settled.

**What it does.**

- Pre-register candidate base rounds (and anchors if needed); compare them with multi-seed
  far/mid/overall profiles, continuous far margins, cross-seed stability and structural/visual
  checks. Do not choose a base solely from the highest training-set far coverage.
- Verify the minimal existence witness on the selected base (carry-over check): the race is
  not to find a base on which only one old number looks good.
- Fold the former Probe D anchor sensitivity here (including `const/seed4` r290 if a positive
  or fragile signal requires it).

**Exit gate.** A chosen base (and anchor decision) on which the minimal existence witness
remains valid. Only then does Stage 2 compare designs; Stage 3 owns stable training and
generalization.

---

## 5. Stage 2 — Mid-level design comparison

**Goal.** Once existence is plausible and the Stage 1.5 base has been selected, compare a small
number of hypothesis-driven design choices — not a hyperparameter sweep. Engineering knobs
shared by all variants (lr, trust region, checkpoint schedule, projection implementation) are
implementation details, not scientific arms.

**Mid-level dimensions to compare (subset to be chosen next):**

- **Hierarchy/scale structure:** one fine level vs two nested levels; which scale serves the mid
  band; whether G2 is needed at all given near already passes.
- **Inheritance/coupling and far protection:** exact coarse readback vs stronger far-null/far-
  consistency constraints; fixed coarse parent vs limited adaptation; how much actual far
  freedom is allowed.
- **Microtexture organization:** whether the B-amend organizations that preserve far response
  survive as design arms, and how organization interacts with inheritance/constraint.
- **Attack objective/allocation:** all-frame equalized objective vs far-protected/mid-focused
  objectives; how fine detail is driven toward the failing mid frames without losing far.
- **Controls:** anchor-only; single-scale fine/unconstrained; historical weighted multiscale as a
  known negative reference; controls should distinguish the nested-inheritance mechanism from
  merely adding parameters or a different optimization path.

**Decision principle:** if no mid-level variant shows meaningful far-safe overall/mid gain, that
is a negative answer for scale multiplex in the tested design space; if one does, carry it into
Stage 3.

**Open for next discussion:** the exact arm set, control set, objectives, constraints, and
metrics/gates for comparing them.

---

## 6. Stage 3 — Stable training, rollback, and generalization

**Goal.** Turn a promising mid-level configuration into a stable, auditable candidate.

- Longer/stable training with progressive accepted states or blocks; a rejected change must roll
  back to the previous accepted state rather than being hidden inside a final checkpoint.
- Retain overall-first evaluation and far protection; report far/mid/near profiles and per-level
  contributions.
- Replicate on the pre-registered second anchor (`const/seed4` r290) and validation seeds 9–12
  before any graded/adopted claim; D4 owns the final freeze.
- State the physical/legality assumptions for P0; do not tune the digital design to a still-
  uncalibrated `r_min`.

**Open for next discussion:** training horizon, block/acceptance structure, exact gates, seed
and validation plan.

---

## 7. Evaluation principles (not final stage gates)

- **Overall-first:** whole-window coverage@0.3 primary, with mean/worst/coverage@0.5 companions;
  far/mid/near and per-distance profiles are reported, not used as an old mid-first gate.
- **Far protection:** far must remain effective; evaluate on training frames for selection and
  report holdout/all-37. The earlier training-far guard values (c03 ≥ .90, min ≥ .273,
  mean ≥ .410) remain a reference; exact per-stage gates are to be frozen after discussion.
- **Same-run baseline:** evaluate the zero-detail anchor with the same evaluator/run when comparing
  conditions; do not mix archived all-37 numbers with new training-only numbers.
- **Single-anchor mechanism vs graded claim:** Stage 1/2 results on the primary anchor are
  mechanism evidence; adoption needs Stage 3 replication and D4.
- Do not reword gates after seeing results; any setting change is recorded in the amendment log
  and decision log.

---

## 8. Non-goals and pitfalls to avoid

- Repeating the historical independent multiscale unit mixture / learned per-pixel weights.
- Turning D2 into a learning-rate, trust-region, or checkpoint sweep.
- Treating one lucky checkpoint or one seed as proof of scale multiplex.
- Expecting scale multiplex to raise the far ceiling; far capability is not created by adding fine
  detail.
- Launching a long training run before existence/mechanism probes give a far-safe mid signal.

---

## 9. Existing assets relevant to the new stages

- Background and prior failures: [`D2_design_brief_20261228.md`](D2_design_brief_20261228.md).
- Approved Stage 1 protocol: [`03a_protocol.md`](stage1/03a_protocol.md).
- Frozen Step 0 + Probe A settings: [`03b_step0_probe_a_settings.md`](stage1/03b_step0_probe_a_settings.md).
- Stage 1 forward-only implementation: `src/utils/d2_stage1_boards.py`,
  `src/utils/d2_stage1_analysis.py`,
  `experiments/probes/scale_multiplex/d2_scale_multiplex/d2_stage1_probe.py`,
  `experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh`,
  `d2_stage1_selftest.py`, `d2_stage1_analysis_selftest.py`.
- D2 hierarchy/board/preflight/pilot code and scripts in `src/utils/d2_grid.py`,
  `src/utils/d2_hierarchy.py`, `src/opt_video_case_d2.py`,
  `experiments/probes/scale_multiplex/d2_scale_multiplex/d2_preflight.py`,
  `launch_d2_preflight.sh`, `launch_d2_lr_pilot.sh`.
- LR pilot outputs: `results/temporal/scale_multiplex/D2/pilot/`; preflight/smoke:
  `results/temporal/scale_multiplex/D2/_preflight/` and `D2/preflight/`.
- Old D2 A/B/C plan: archived in git history and summarised in the background brief.
- Legacy v0.1 protocol details: `git show a82a30a:docs/scale_multiplex/03_D2_multiscale_decoupling.md`.

---

## 10. Next discussion agenda

1. **Stage 1:** protocol approved and recorded in
   [`03a_protocol.md`](stage1/03a_protocol.md); Step 0 + Probe A settings frozen in
   [`03b_step0_probe_a_settings.md`](stage1/03b_step0_probe_a_settings.md), focused G2-only Probe B in
   [`03c_probe_b_g2_settings.md`](stage1/03c_probe_b_g2_settings.md), and the
   fresh-seed confirmation in
   [`03d_probe_b_confirm_settings.md`](stage1/03d_probe_b_confirm_settings.md),
   Probe B-amend in
   [`03e_probe_b_amend_settings.md`](stage1/03e_probe_b_amend_settings.md), and
   Probe C in
   [`03f_probe_c_settings.md`](stage1/03f_probe_c_settings.md);
   Step 0 passed, Probe A is negative, Probe B is mixed/near-positive, and the seeds 5–9
   confirmation is a reproducible partial signal with no frozen positive. Probe B-amend is
   done and negative for the tested G0-grain organization set (no `far_preserved_window`; see
   03e §6). Probe C (inherited/free/flat-coarse attribution plus the minimal actual-far
   sampling tolerance) is done: FULL1 s=.50 inherited/constrained window=1, attribution
   controls fail, FARCONS HSTRIPE recovers far guard but not full window; old positive_raw=0.
   Stage 1 static-screen result (2026-12-30; pre-review): constrained compatibility signal on
   fixed r250. **Existence reopened 2026-12-30; Stage 1.5 on hold** pending
   `00_scale_channel_existence_review.md`; no base selection/training yet.
2. **Stage 1.5:** base selection gate (candidate rounds e.g. r140/r150–170, r200, r250;
   overfitting/stability check; carry-over verification; former Probe D merged here).
3. **Stage 2:** choose the mid-level design dimensions, arm/control set, objective/coupling
   variants, and comparison protocol.
4. **Stage 3:** choose stable training/rollback protocol, seeds, validation and final gates.

No D2-A/B training is launched until the Stage 1–3 settings are discussed and recorded.

---

## 11. Amendment log

| date | version | change | reason |
|---|---|---|---|
| 2026-12-30 | existence review | Stage 1 static-screen result retained; existence decision reopened and **Stage 1.5 placed on hold**; new core logic in [`../00_scale_channel_existence_review.md`](../00_scale_channel_existence_review.md) (scale-band selectivity, crossover/double dissociation, reconstruction, single-scale sufficiency) | user review: current Stage 1 tests static compatibility on fixed r250, not the core scale-multiplex structure; base/constraint/source/optimizer work must not precede the core test |
| 2026-12-30 | v0.2.1-s5 Probe C result + Stage 1 existence decision | 8 conditions complete (`TECHNICAL: PASS`, 345.9 s); bridges/B0 exact; operator 34,788 rows / effective rank 1152 = parent-nullspace dim; no old positive (`positive_raw=0`); inherited and FARCONS FULL1 G2 s=.50 both `far_preserved_window=1`; FREE/FLAT/RANDOM fail (FLAT collapses all bands); FARCONS HSTRIPE recovers far guard (far min .2429→.2824) but window=0 (far c03 .917, far min < floor .2926, overall c03 .862 < B0 .897) | constrained existence/carrier signal on fixed r250 (sufficiently strong partial); attribution supports parent-mean inheritance and B0 coarse envelope; 0.50 tolerance adequate for near-positive, not full HSTRIPE window; no threshold/tolerance/seed/base change; proceed to Stage 1.5 base-selection gate, not Stage 2/training |
| 2026-12-30 | v0.2.1-s5 Probe C frozen/implemented | Probe C frozen in [`03f_probe_c_settings.md`](stage1/03f_probe_c_settings.md): fixed r250; 8 conditions (B0, FULL1 s=.50 and HSTRIPE s=1 bridges, free full-detail, flat-coarse, free random, two FARCONS boards); actual-far operator on training far frames 270–276/281–285, both views, 2x2 far-pixel blocks, area4; far-detail RMS tolerance 0.50; `far_preserved_window` primary; runner/launcher support `probe_c`; local tests pass, run pending | B-amend negative for G0-grain organization; protocol §3C requires inheritance/free/flat-coarse attribution and a minimal stronger actual-far constraint before the existence decision; base selection still deferred to Stage 1.5 |
| 2026-12-30 | v0.2.1-s4 B-amend result | 8 conditions complete (`TECHNICAL: PASS`, 349.9 s); bridges/B0 reproduce Probe B exactly; no G0MICRO organization reaches `far_preserved_window`; checker far-preserved but mid +.0183; hstripe mid_gain_ok but far fails; vstripe/diag/mosaic2/random fail far and have negative mid mean; FULL1 reference window=1 calibration | negative for tested G0-grain microtexture organization angle; no threshold change/seed reroll; next Probe C; base selection still deferred to Stage 1.5 |
| 2026-12-29 | v0.3 sequence + v0.2.1-s4 B-amend | Revised D2 sequence: add **Probe B-amend** (G0-grain microtexture organization under actual far preservation) inside fixed-base Stage 1; keep Probe C after it; move base-round selection and former Probe D to a post-existence **Stage 1.5 base-selection gate** before design. B-amend settings frozen in [`03e_probe_b_amend_settings.md`](stage1/03e_probe_b_amend_settings.md) and implemented; current existence results remain conditional on r250 | user direction: add texture-organization angle to existence validation; defer base selection until after existence discussion, before design; keep r250 fixed for now |
| 2026-12-29 | v0.2.1-s3 confirmation result | 10 conditions complete (`TECHNICAL: PASS`, 1071.0 s); boards identical to Probe B; no frozen positive (`positive_raw=0`, `specific_positive=0`); FULL1 G2 s=.50/1.00 reproduce far-clean/overall-ok and mid mean +.0286/+.0341 (all seeds ≥ .02) but failing max +.0744/+.0800 < .10; random controls fail far guard; CHECKER far-safe/weak; HSTRIPE s=1.00 mid_gain_ok but far guard fail; frame-270 margin threshold-fragile; candidate mid coverage unchanged, s=1 random controls drop to .636 | reproducible partial signal, not confirmed positive; no threshold change/seed reroll; move to Probe C constraint/co-adaptation or Stage 2 design; no training |
| 2026-12-29 | v0.2.1-s3 | Probe B fresh-seed confirmation frozen/implemented in [`03d_probe_b_confirm_settings.md`](stage1/03d_probe_b_confirm_settings.md): 10 Probe B conditions, victim seeds 5–9, same boards/thresholds, primary FULL1 G2 s=.50/1.00; runner/launcher support `probe_b_confirm`; run pending | Probe B near-positive on seeds 0–4; check victim-RNG robustness before Stage 2; no threshold change or seed shopping |
| 2026-12-29 | v0.2.1-s2 Probe B result | Probe B complete (`TECHNICAL: PASS`, 19 conditions, 1210.4 s): no frozen positive (`positive_raw=0`, `specific_positive=0`); FULL1 G2-only s=.50/1.00 near-positive (far-clean/overall-ok, mid mean +.0267/+.0325 all seeds ≥ .02, failing max +.0730/+.0926 below .10); FULL1 random and HSTRIPE leak far at frames 270/271; CHECKER far-safe, mid +.0183; EQDP G2 weaker, leaks above s=.25; candidate mid coverage unchanged, s=1 random controls drop to .636; seed-4 extra far-frame loss | mixed near-positive at 1-px scale; Stage 1 unresolved; propose fresh victim-seed confirmation (5–9) before Stage 2; no threshold change, no sustained training |
| 2026-12-29 | v0.2.1-s2 | focused G2-only Probe B implemented and settings frozen in [`03c_probe_b_g2_settings.md`](stage1/03c_probe_b_g2_settings.md): 19 conditions, 5-seed CRN, same screening; runner/launcher support `probe_b_g2`; run pending | Probe A negative for G1/G1+G2; G2-only 1-px is the untested scale window |
| 2026-12-29 | v0.2.1-s1 Probe A result | 19 conditions complete; no positive screen (`positive_raw=0`, `specific_positive=0`); far leakage in all graft conditions, far frames 270/271 lost, best graft mid-mean gain +.009, best failing-frame gain +.10/.13 with overall coverage loss; G1+G2 no gain over G1; random controls worse mid; pilot r20 reference remains far-clean/mid-effective; G2-only untested | naive D0-detail graft under block-mean inheritance is negative in tested space; block-mean constraint insufficient for generic detail; propose focused G2-only Probe B, settings to freeze; no sustained training |
| 2026-12-29 | v0.2.1-s1 Step 0 PASS | five-seed Step 0 passed B0 seed-0 parity, D0 mean sanity and bridge gates; seed noise quantified; Probe A thresholds unchanged; Probe A next | Step 0 validation complete |
| 2026-12-29 | v0.2.1-s1 amendment 2 | victim stochasticity identified (DeepPruner PatchMatch torch.rand/uniform_ in eval); Stage 1 evaluates with fixed EVAL_SEEDS=(0,1,2,3,4), common random numbers, seed-averaged metrics + per-seed columns/seed_summary; B0 seed-0 parity, D0 mean sanity and geometry bridge are gates; pilot/D0 coverage report-only; rerun pending | second Step 0 run gave identical results; CPU/GPU hypothesis disproven, fine-detail archives are single RNG realizations |
| 2026-12-29 | v0.2.1-s1 amendment 1 | (superseded diagnosis) first Step 0 run: B0 parity and geometry bridge passed, pilot/D0 coverage mismatched; initially attributed to CPU vs GPU board rendering and moved runner to GPU | Step 0 evaluator/geometry validation; disproved by the second run — see amendment 2 |
| 2026-12-29 | v0.2.1-s1 | froze Step 0 + Probe A settings in [`03b_step0_probe_a_settings.md`](stage1/03b_step0_probe_a_settings.md); implemented forward-only boards/analysis/runner/launcher and local self-tests; recorded D0 32×36→target 32×45 geometry bridge and Step 0 parity/bridge gate; no server Stage 1 run yet | implement approved Stage 1 protocol stepwise, starting with the minimal first packet |
| 2026-12-29 | v0.2.1 | approved Stage 1 protocol recorded in [`03a_protocol.md`](stage1/03a_protocol.md): probes A–D, readout definitions, attribution logic, decision table, settings-to-freeze list; no experiment run | user approved the Stage 1 design before implementation |
| 2026-12-29 | v0.2 | reorganized D2 into three mid-level stages (existence → design comparison → stable training/generalization); recorded LR pilot results; superseded v0.1 D2-A/B training protocol; specific stage settings left open | user direction: focus on whether scale multiplex is reasonable/effective, not low-level hyperparameter tuning |
| 2026-12-28 | v0.1 implementation 0c | Step 0 preflight PASS; 2-round strict smoke mechanically PASS; smoke at lr=0.1 showed one-step far collapse; added LR stability pilot; ran 20-round pilot at {0.01,0.02,0.05} | optimization-stability finding; pilot results summarized in v0.2 §2 |
| 2026-12-28 | v0.1 implementation 0b | first server preflight clamp-bound failure; replaced with exact per-parent box+mean projection; added anchor bounds checks | preflight debugging |
| 2026-12-28 | v0.1 | initial draft: anchored G0/G1/G2 hierarchy, D2-A/D2-B staged training protocol | user-approved starting point; now superseded as active training plan |
