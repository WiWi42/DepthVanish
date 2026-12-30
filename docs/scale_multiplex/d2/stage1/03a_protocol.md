# D2 Stage 1 — Existence and mechanism feasibility probes: protocol (v0.2.1)

> **Update 2026-12-30 — existence reopened; Stage 1.5 on hold.** The completed Stage 1 probes
> are retained as a static compatibility screen on fixed r250. Their pre-review
> "constrained existence/carrier signal" is reopened by
> [`../../00_scale_channel_existence_review.md`](../../00_scale_channel_existence_review.md):
> the static screen does not test the core scale-channel structure. No base selection or
> Stage 2/training starts until the renewed existence gate is settled.

**Status (2026-12-29).** Approved Stage 1 protocol; Step 0 + Probe A are implemented and
settings-frozen; **Step 0 passed its parity/seed-noise gates on 2026-12-29; Probe A then ran and
was negative for the tested graft/random conditions. A focused G2-only Probe B has now run and
is mixed/near-positive**: no frozen positive (`positive_raw=0`), but FULL1 G2-only s=.50/1.00 is
far-clean with mid mean gain +.0267/+.0325 and misses only the failing-frame +.10 component;
see [`03c_probe_b_g2_settings.md`](03c_probe_b_g2_settings.md) §5.1. A
fresh-victim-seed confirmation (seeds 5–9) has now run and is a **reproducible partial
signal**: FULL1 G2 s=.50/1.00 reproduce far-clean/overall-ok and mid mean +.0286/+.0341, but
failing-frame max +.0744/+.0800 remains below +.10; random controls fail the far guard; the
frame-270 far margin is threshold-fragile. See
[`03d_probe_b_confirm_settings.md`](03d_probe_b_confirm_settings.md) §6. No
frozen positive. Under the revised D2 v0.3 sequence, existence continues with **Probe B-amend**
(G0-grain microtexture organization under actual far preservation), then **Probe C**
(inheritance/constraint attribution). Base selection and the former Probe D are deferred to a
post-existence **Stage 1.5 base-selection gate**, before Stage 2 design. Probe B-amend is now
frozen in
[`03e_probe_b_amend_settings.md`](03e_probe_b_amend_settings.md) and
has now run: **no new G0MICRO organization reaches `far_preserved_window`**; the bridges
reproduce Probe B exactly, the reference FULL1 G2 s=1.00 passes the window as calibration, and
the new G1-varying organizations fail both far and mid. This is negative for the tested
G0-grain organization angle. **Probe C** (inheritance/constraint attribution plus a minimal
actual-far sampling tolerance) is recorded in
[`03f_probe_c_settings.md`](03f_probe_c_settings.md) and has now run
(`TECHNICAL: PASS`, 345.9 s): the inherited and actual-far-constrained FULL1 G2 s=.50 carriers
reach `far_preserved_window=1`; FREE/FLAT/RANDOM controls fail; FARCONS HSTRIPE recovers the
far guard but misses the full window; old `positive_raw` remains 0. **Stage 1 existence
static-screen result (2026-12-30; pre-review): constrained compatibility/carrier signal on
fixed r250; existence was reopened and Stage 1.5 put on hold on 2026-12-30 per
[`../../00_scale_channel_existence_review.md`](../../00_scale_channel_existence_review.md).**
The user approved this Stage 1 design
on 2026-12-29 under the D2 three-stage framework (v0.2 at approval; sequence revised to v0.3).
It records the
questions, probes, controls, readouts and decision logic before any Stage 1 result exists. The
exact implementation settings (scale ladder, pattern family, amplitude steps, graft settings,
minimum effect sizes, second-anchor trigger) are listed in §7 and must be frozen in a Stage 1
settings table before probing. No probe, gate or interpretation rule is changed after seeing
results.

**Minimal first packet settings (2026-12-29).** Step 0 (reference/parity) and Probe A
(known-effective detail graft) settings are frozen in
[`03b_step0_probe_a_settings.md`](03b_step0_probe_a_settings.md); the focused G2-only Probe B run is
recorded in [`03c_probe_b_g2_settings.md`](03c_probe_b_g2_settings.md);
the fresh-seed confirmation is frozen in
[`03d_probe_b_confirm_settings.md`](03d_probe_b_confirm_settings.md).
Probe B-amend (microtexture organization) is frozen in
[`03e_probe_b_amend_settings.md`](03e_probe_b_amend_settings.md); Probe C
is frozen in [`03f_probe_c_settings.md`](03f_probe_c_settings.md).
Base selection / Probe D are deferred to Stage 1.5.

**Parent plan.** [`D2_multiscale_decoupling.md`](../D2_multiscale_decoupling.md) (v0.3).
**Scope.** Stage 1 only; Stage 2 (mid-level design comparison) and Stage 3 (stable
training/rollback/generalization) remain open.

---

## 1. Purpose and questions

**Big question.** Is scale multiplex — a single static patch whose far-effective coarse pattern
is refined by nested, inherited finer structures that reconstruct back to the coarse parent — a
reasonable and effective way to improve the whole trajectory?

Stage 1 answers whether the proposed mechanism is feasible before committing to an optimizer or
a sustained training recipe. It separates four questions:

| ID | question | role |
|---|---|---|
| **Q1 Existence** | Under the actual renderer/evaluator, is there a fine structure that is safe at far and produces a real attack gain at mid? | primary |
| **Q2 Carrier** | Can nested inheritance (G0 → G1 → G2 with exact coarse readback) carry such a structure, rather than merely adding extra degrees of freedom? | primary |
| **Q3 Constraint adequacy** | Is block-mean-preserving detail (C1/C2 readback) sufficient to keep actual far frames safe, or does actual far observation require a stronger constraint? | diagnostic |
| **Q4 Anchor sensitivity** | Is an observed far-safe window, or its absence, specific to the selected anchor? | diagnostic/control |

**Representational view.** The hierarchy gives detail freedoms `W1 = ker C1` at G1 and `W2`
at G2 (relative to G1). Stage 1 asks whether this subspace contains directions that are both
actually far-safe and effective at mid. Algebraic readback (`C1B1 = B0`, etc.) is necessary for
inheritance but is not evidence of actual far invariance.

**What counts as evidence.** A Stage 1 positive signal requires both (a) a real far-safe /
mid-effective condition under the actual forward, and (b) carrier attribution through the
inheritance controls, with no material whole-window loss. A local mechanism result on the
primary anchor is not a graded or adopted claim; adoption and generalization belong to Stage 3
and D4.

**What Stage 1 is not.** It is not a 300-round training run, an optimizer/lr/trust-region search,
or a final adoption gate. It uses only forward evaluation on fixed patterns and grafted
structures so that "does such a structure exist?" is not confounded with "can the optimizer
find it?".

---

## 2. Reference setup and readout definitions

### 2.1 Fixed reference setup

- **Primary anchor `B0`.** D3a strict `const/seed2024` r250, SHA-256
  `47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2`. Zero-detail B0 is the
  far-effective parent texture.
- **Nested levels.** G0 `8×9` cells (4×5 board px; B0's parent grid) → G1 `16×18` cells
  (2×2 / 2×3 board px; 216 detail DOF) → G2 `32×45` pixels (1×1 board px; 1152 further DOF).
  `C1`, `C2` are the exact coarsening operators and `U1`, `U2` the lifts; detail lies in the
  corresponding kernels.
- **Frames and split.** Deployment frames 270–306; far 270–285, mid 286–300, near 301–306.
  Selection/decision uses the 29 training frames only; holdout frames 277–280, 291–294 are
  report-only. Current failing mid training frames are 297, 298, 300; holdout failures 293,
  294 are not used for selection.
- **Evaluator.** The same actual D2/Deployment evaluator and area-sampling setup as the D2
  pilot (`area_samples=4`, strict deterministic). Every probe batch includes its own same-run
  zero-detail B0 reference; archived numbers are not substituted for a same-run baseline.
- **Existing zero-detail reference.** The D2 smoke/preflight run measured training overall
  c03 `.8966` / mean `.4374`, training far c03 `1.000` / mean `.4369` / min `.3014`, training
  mid c03 `.7273`, all-37 c03 `.8649` / mean `.4187`, holdout c03 `.750`. These are orientation
  values only; every Stage 1 batch must carry its own same-run B0 row.
- **Reference boards.** D0 full-resolution `EQDP r200` and `FULL1 r300` are the known
  mid-effective fine-detail sources for the graft probe. D0 reports envelope-only mid coverage
  `.27` / `.47` versus full-resolution `1.00` / `.93` respectively, i.e. mid effectiveness in
  these boards depends on the fine component. Source full-resolution and envelope-only
  conditions are rerun under the same evaluator in Stage 1.

### 2.2 Readout definitions

- **Far-safe is measured on actual far evaluation, not inferred from C1.** Report training-far
  c03, mean, min, worst frame, and the number of far frames below 0.3; report holdout
  separately. The earlier training-far guard (`c03 ≥ .90`, `mean ≥ .410`, `min ≥ .273`) is the
  reference. Also report the stricter "no far coverage loss" view (no far frame below 0.3,
  i.e. far c03 = 1.000 relative to B0). Far guard tolerance versus zero-loss is fixed in the
  Stage 1 settings table; both views are always shown. A guard pass with a lost far frame is
  labelled as leakage risk, not as "far unchanged".
- **Mid-effective means attack-direction improvement on training mid frames**, especially the
  current failure segment (297/298/300). Report continuous suppression changes and c03; report
  per-frame and per-distance profiles, not only band averages. Merely changing victim output is
  "mid-responsive", not "mid-effective". Crossing 0.3 is not required for a Stage 1 existence
  signal — these frames are far below threshold — but the minimum effect size must be frozen
  before running.
- **Overall-first remains the eventual selection principle.** Whole-window overall coverage@0.3
  (with mean/worst companions) is the primary context readout; far/mid/near are profiles. A
  Stage 1 positive signal should not come at the cost of a material whole-window coverage loss.
  Stage 1 does not change the overall-first adoption rule.
- **Carrier readback.** Report exact `C1B1 − B0`, `C2B2 − B1`, `C1C2B2 − B0` errors for every
  inherited condition, plus actual far/mid outcomes. Exact readback is necessary, not
  sufficient.
- **Pattern provenance.** The pattern family and seeds are pre-registered; report the full
  distribution (e.g. median and range across fixed seeds/patterns), not only the best-looking
  seed. A single best case is not an existence proof.
- **Reporting split.** Decisions use training frames; holdout rows and all-37 summaries are
  displayed for context only.

---

## 3. Probe suite

Four probes address the four questions while sharing the same reference setup:

| probe | primary question | main output |
|---|---|---|
| **A. Known-effective detail graft** | Q1 existence + Q2 carrier | far/mid change of B0 with inherited known-effective fine detail versus B0, source and controls |
| **B. Scale/visibility scan** | Q1 scale window + Q3 constraint adequacy | far-leakage versus mid-response map across candidate scales and amplitudes |
| **C. Inheritance/constraint attribution** | Q2 carrier + Q3 constraint adequacy | inherited versus free/flat-coarse controls; attribution of any gain or leak |
| **D. Anchor sensitivity** | Q4 anchor specificity | minimal-perturbation behaviour of the primary anchor; optional pre-registered second anchor |

### A. Known-effective detail graft (primary existence witness)

- **Sources.** D0 full-resolution `EQDP r200` and `FULL1 r300`, two independent known
  mid-effective boards. Use both; do not rely on one source.
- **Construction.** Decompose each source into its D0 envelope and fine detail, then graft the
  fine component onto `B0` under exact inheritance. Test first G1-only (2–3 board px; source
  detail pooled to G1) and then the full two-level G1+G2 construction (preserving 1-px source
  detail). Each parent's weighted mean is preserved exactly; all board values remain within
  `[-0.5, 0.5]`. No optimization or training is applied.
- **Geometry adaptation (implementation note).** The D0 source units are 32×36 with 5 tiles
  across the 180-px usable board width (N=5), whereas `B0` is a 32×45 unit with 4 tiles across
  (N=4). The source unit is mapped to the target period by a horizontal bilinear resampling
  32×36 → 32×45, then decomposed at the target G0 grid (4×5 board px) into G1 and G2 detail.
  Step 0 evaluates the original source board, the D0 envelope (leaf 12×13), the resampled
  source and its target G0 envelope, and gates on the resampled source retaining its mid
  effect. See [`03b_step0_probe_a_settings.md`](03b_step0_probe_a_settings.md) §1.1.
- **Amplitude ladder.** Scale the grafted detail by a small pre-registered factor ladder and
  report actual detail amplitude. If a source detail is too strong for far, a smaller factor is
  a legitimate existence test; a single unscaled graft that fails far is not a verdict.
- **Retention check.** Report how much of the source detail was actually carried by the discrete
  hierarchy (e.g. preserved detail amplitude/variance at G1 and G2). This prevents "the detail
  was not transferred" from being misread as "fine structure is ineffective".
- **Controls.** B0 zero-detail; source full-resolution board; source envelope-only; B0 plus
  inherited detail; B0 plus matched-amplitude random zero-mean detail (specificity control).
- **Readouts.** Actual far guard/leakage, mid continuous suppression/c03 and overall metrics,
  all bands, per-frame; exact readback audit.
- **Question answered.** Can an already mid-effective fine pattern be placed inside B0's nested
  hierarchy and retain far safety plus mid attack gain? This is the most direct existence
  witness. Graft failure alone is not proof of nonexistence: source detail may be incompatible
  with the B0 envelope, or the effective scale may lie outside G1/G2; pair it with probe B.

### B. Scale/visibility scan (scale window and constraint adequacy)

- **Candidate scales.** Start with G1 (2–3 board px, primary candidate), G2 (1 board px, fine
  end), and G0 (4–5 board px, coarse anchor/control). If results indicate the window lies
  between G1 and G0 or between G1 and G2, insert an intermediate scale (e.g. 3–4 board px) using
  the D0 post-hoc coarsening ladder. Do not build a large grid zoo in Stage 1. The current G1
  `2+2` row / `2+3` column split is one concrete instance, not the scale hypothesis itself.
- **Patterns.** A small pre-registered family of zero-mean details: several fixed random seeds
  plus at least one structured pattern (e.g. checkerboard/stripe) to span orientation/frequency
  response. Use a few geometric amplitude steps; no optimization, no continuous amplitude
  sweep. Report the full distribution, not the best pattern.
- **Readouts.** Forward-evaluated far leakage versus mid response for every
  scale × pattern × amplitude condition, plus per-frame/distance profiles. The key deliverable
  is a `far-leakage × mid-gain` response map: is there a region that is far-safe and
  mid-responsive? Also report which mid frames respond (especially the 4.5–6.4 m failure
  segment).
- **Constraint adequacy.** If even the smallest amplitudes already push far beyond the guard
  before any mid response appears, the bottleneck is the block-mean constraint or the anchor, not
  the optimizer. If small amplitudes are far-safe and mid-responsive, a candidate window exists.
- **Scope of the claim.** Random-pattern mid changes measure visibility/sensitivity, not
  mid-effectiveness. A positive existence claim must also rest on probe A's known-effective
  pattern or on a directional attack gain.
- **Focused G2-only run (2026-12-29).** Probe A tested G1-only and G1+G2 but never a 1-px
  G2-only layer. The focused Probe B run tests source G2 graft, matched random G2 and
  structured G2 patterns (checkerboard, horizontal stripes) at scales {.25,.50,1.00}; settings
  are frozen in [`03c_probe_b_g2_settings.md`](03c_probe_b_g2_settings.md).
  Probe B has now run: no frozen positive, but a coherent near-positive at FULL1 G2-only
  s=.50/1.00 and clear pattern/source dependence; see 03c §5.1.

### B-amend. G0-grain microtexture organization (existence angle, 2026-12-29)

Added after the Probe B result, while keeping the current r250 base fixed:

- Hold a G0 coarse grain (4x5 board px) and its B0 value fixed; organize 1-px microtexture
  inside each grain in different ways. The G0 mean is preserved exactly, while G1 is allowed to
  vary inside the grain (unlike Probe B's G2-only G1-exact constraint).
- Minimal pre-registered set: checker, horizontal stripe, vertical stripe, diagonal band, 2x2
  mosaic, and a matched random control, all at one fixed pre-projection RMS (`g2_ref_std` from
  Probe B). Checker and horizontal stripe are exact bridges to Probe B CHECKER/HSTRIPE s=1.00;
  FULL1 G2 s=1.00 is carried as a near-positive reference. No amplitude or base sweep.
- The old screen is reported for continuity, plus a pre-registered continuous far-margin
  window (`far_preserved`: guard pass, no far coverage loss, far mean drop <= .005, far min
  keeps at least half of B0's margin above the guard; `far_preserved_window`: far_preserved +
  mid mean gain >= .02 + overall_ok). This treats actual far response preservation as the
  primary safety condition rather than a single .3 threshold.
- Settings: [`03e_probe_b_amend_settings.md`](03e_probe_b_amend_settings.md).

### C. Inheritance/constraint attribution (mechanism controls)

Run after A/B and B-amend identify candidate conditions:

- inherited detail (parent means preserved exactly);
- free/unconstrained detail (no parent-mean preservation; same target amplitude);
- B0 coarse envelope + detail versus a flat coarse envelope + the same detail;
- matched-amplitude random detail where not already covered by A/B.
- organization attribution: if a B-amend microtexture organization works, check whether the
  effect depends on its G0/G1 structure, its B0 coarse envelope, or on the exact inheritance
  constraint; if larger G1-level content gives mid gain but loses far preservation, move to
  the stronger actual-far / sampling-aware constraint probe.

Attribution logic:

- If `far-safe + mid-effective` appears only in the inherited version and the free version loses
  far or fails to preserve it, nested inheritance is doing the work.
- If the free version does just as well, extra degrees of freedom alone explain the effect; this
  does not support the value of nested inheritance.
- If the detail's effect depends on B0's coarse envelope (flat-coarse control fails or loses the
  mid gain), the coarse and fine layers are genuinely interacting rather than being independent.
- If block-mean-preserving detail leaks too much at far (from B), add one minimal constraint
  adequacy probe using a stronger actual-far constraint (not just C1/C2). If even that cannot
  produce far-safe mid response, the result is negative for the current inheritance constraint,
  not automatically for scale multiplex as a concept.

**Probe C frozen implementation (2026-12-30).** Settings are frozen in
[`03f_probe_c_settings.md`](03f_probe_c_settings.md): exact Probe B bridges
for FULL1 G2 s=.50 (near-positive) and HSTRIPE G2 s=1.00 (mid-effective/far-leaky stress);
free/unconstrained full FULL1 detail at matched **post-clip** pixel detail RMS with no parent
mean projection; flat constant (B0 unit mean) + exact inherited detail; a matched free random
control; and two actual-far tolerance boards. The tolerance operator uses training far frames
`270–276, 281–285`, both stereo views, the faithful `area_samples=4` footprints, and aligned
2x2 far-pixel blocks; it enforces far-detail RMS <= 0.50 of the carrier inside the exact
zero-G1/G0-mean subspace, with no amplitude rescale after projection. Eight conditions,
seeds 0–4, same window as 03e, no tolerance sweep, no base selection.

### D. Anchor/base sensitivity (moved to the post-existence gate)

- Base/anchor selection is deliberately **not** part of the fixed-base existence sequence.
  After the existence discussion (B-amend + C), and before Stage 2 design, run a
  pre-registered base-selection gate: compare candidate base rounds (including the possible
  r250 late-round overfitting concern, e.g. early/mid/late rounds) on multi-seed far/mid
  profiles, far margins, stability and structural/visual checks, and carry over the minimal
  existence witness to the selected base.
- If a positive or fragile signal requires anchor control, the second dev anchor (planned:
  `const/seed4` r290) also belongs in this post-existence gate. Never choose the base or anchor
  after seeing which one makes the refinement pass. Full replication and validation seeds
  9–12 remain Stage 3/D4 work.

**Reference only — LR pilot checkpoint.** The `lr=0.01` r20 pilot checkpoint may be re-evaluated
under the same-run Stage 1 evaluator and have its G1 detail decomposed as a known-candidate
reference. It is a training artifact with a non-monotonic far history, so it is not primary
Stage 1 evidence and cannot replace A/B/C.

---

## 4. Execution order and minimal first packet

The existence sequence runs forward-only server batches on the fixed current r250 base. The
evaluator/geometry bridge is validated first; the current sequence is:
Step 0 → Probe A → Probe B → Probe B confirmation → **Probe B-amend** → Probe C → existence
decision → **Stage 1.5 base selection** → Stage 2 design. The base-selection/Probe D gate is
after the existence discussion and before design; it does not run inside the fixed-base
existence probes.

1. **Step 0 — reference batch.** Same-run zero-detail B0; pilot reference; source
   full-resolution, envelope-only, resampled and target-G0-envelope boards; confirm the
   evaluator, split, readback audit and geometry bridge.
2. **Step 1a — Probe A (minimal existence witness).** EQDP/FULL1 → B0 graft at G1-only and
   G1+G2 with the frozen scale ladder and matched random controls.
3. **Step 1b — Probe B (G2-only focus).** G2-only source graft, matched random controls and
   structured G2 patterns at scales {.25,.50,1.00}; B0 is the G0 anchor control. Settings:
   [`03c_probe_b_g2_settings.md`](03c_probe_b_g2_settings.md).
4. **Step 1c — Probe B fresh-seed confirmation (follow-up).** Re-run the 10 frozen Probe B
   conditions listed in
   [`03d_probe_b_confirm_settings.md`](03d_probe_b_confirm_settings.md) on
   victim seeds 5–9 with unchanged boards and thresholds; this checks victim-RNG robustness
   before Stage 2 and is not a new probe or a threshold change.
5. **Step 1d — Probe B-amend (microtexture organization).** With r250 and the G0 grain fixed,
   vary the organization of 1-px microtexture inside each G0 grain under exact G0 readback and
   evaluate actual far preservation + mid response. Settings:
   [`03e_probe_b_amend_settings.md`](03e_probe_b_amend_settings.md).
6. **Step 1e — Probe C (attribution/constraint).** Use B/B-amend candidates to compare
   inherited vs free/flat-coarse detail and test a minimal stronger actual-far/sampling-aware
   constraint before the existence decision. Settings:
   [`03f_probe_c_settings.md`](03f_probe_c_settings.md); run complete;
   result in 03f §6.
7. **Step 2 — existence decision.** Summarize whether a far-preserved, mid-responsive fine
   structure exists under the current r250 base and constraints. Only a positive or
   sufficiently strong partial signal proceeds to base selection; otherwise report negative
   and revise the representation/constraint.
8. **Step 3 — Stage 1.5 base-selection gate (after existence, before design).** Select a
   converged, non-overfit base round (candidate rounds such as r140/r150–170, r200, r250 are
   evaluated and frozen there) and verify the minimal existence witness on it; the former
   Probe D anchor control is merged here or immediately follows. Stage 2 design runs on the
   selected base; full replication remains Stage 3.

**Step 0 execution note (2026-12-29).** Two Step 0 runs (CPU and GPU board rendering) produced
identical results and exposed the real issue: DeepPruner's PatchMatch sampler uses
`torch.rand`/`.uniform_` in eval, so archived fine-detail evaluations are single RNG
realizations. Stage 1 now uses fixed `EVAL_SEEDS=(0,1,2,3,4)` with common random numbers and
seed-averaged metrics. B0 seed-0 parity, D0 mean sanity and the geometry bridge remain gates;
pilot/D0 coverage are report-only. Probe A conditions and thresholds are unchanged; see
[`03b_step0_probe_a_settings.md`](03b_step0_probe_a_settings.md) §1.2.

The five-seed Step 0 run then passed all gates (`PARITY: PASS`): B0 seed-0 exact, D0 means within
.005, bridge EQDP .867 vs .133 and FULL1 1.000 vs .533. Seed noise (B0 train far c03 range
.917–1.000; mid mean .333–.345) is recorded in
[`03b_step0_probe_a_settings.md`](03b_step0_probe_a_settings.md) §2.2; Probe A thresholds are unchanged.

**Probe A execution note (2026-12-29).** Probe A completed all 19 conditions (`TECHNICAL: PASS`,
817 s) with no positive screen (`positive_raw=0`, `specific_positive=0`). All graft conditions
leaked far (farthest frames 270/271; seed-paired far mean fell in every seed), best graft
mid-mean gain was +.009, and G1+G2 showed no consistent benefit over G1; random controls were
worse on mid mean. The Step 0 pilot r20 G1 reference still meets the far-clean/mid-effective
screen, and G2-only (1-px) was not tested. A focused G2-only Probe B scale test was then
proposed, implemented and settings-frozen in
[`03c_probe_b_g2_settings.md`](03c_probe_b_g2_settings.md); it has since
run (see the Probe B execution note below).

**Probe B execution note (2026-12-29).** Probe B completed all 19 conditions (`TECHNICAL: PASS`,
1210.4 s) with no frozen positive (`positive_raw=0`, `specific_positive=0`). FULL1 G2-only
s=.50/1.00 is a coherent near-positive: far-clean and overall-ok, mid mean gain +.0267/+.0325
(all five seeds ≥ .02), but failing-frame max gain +.0730/+.0926 misses the pre-registered +.10
component. FULL1 random controls and HSTRIPE leak far at frames 270/271; CHECKER is far-safe
with mid gain +.0183; EQDP G2 is weaker and leaks above s=.25. Far preservation is
average-level, not seed-strict (seed 4 loses frame 270); candidate mid coverage stays .727,
while the s=1.00 random controls drop to .636. Stage 1 is therefore unresolved rather than
positive. A fresh-victim-seed confirmation (seeds 5–9) of the near-positive conditions and
controls was frozen in
[`03d_probe_b_confirm_settings.md`](03d_probe_b_confirm_settings.md); the
full Probe B result and reading are in
[`03c_probe_b_g2_settings.md`](03c_probe_b_g2_settings.md) §5.1.

**Probe B confirmation (result 2026-12-29).** The follow-up is a pre-registered 10-condition
subset of Probe B: B0; FULL1 G2 graft and matched random at s=.25/.50/1.00; CHECKER s=1.00;
HSTRIPE s=.50/1.00. It uses fresh victim seeds 5–9, identical boards and unchanged thresholds;
the primary readout is FULL1 G2 s=.50/1.00. EQDP G2 s=.25 is not included. The runner/launcher
support `probe_b_confirm`. The run completed all 10 conditions (`TECHNICAL: PASS`, 1071.0 s)
with no frozen positive (`positive_raw=0`, `specific_positive=0`). FULL1 G2 s=.50/1.00 are
far-clean and overall-ok with mid mean +.0286/+.0341 (all five seeds ≥ .02), but failing-frame
max +.0744/+.0800 misses +.10; random controls fail the far guard; CHECKER stays far-safe/weak;
HSTRIPE s=1.00 again meets `mid_gain_ok` but fails far guard. This is the reproducible-partial
branch: no threshold lowering or seed reroll. Under the revised v0.3 sequence, existence
continues with Probe B-amend (microtexture organization), then Probe C (attribution/constraint);
base selection is deferred to Stage 1.5. Full result: 03d §6.

**Probe B-amend (frozen 2026-12-29).** With the r250 base fixed, Probe B-amend holds each G0
coarse grain (4x5 board px) and its value fixed, organizes the 1-px microtexture inside the
grain in six pre-registered ways (checker, hstripe, vstripe, diag, mosaic2, random), and
decomposes/grafts the pattern through G1/G2 while preserving G0 exactly. Checker/hstripe are
exact bridges to Probe B CHECKER/HSTRIPE s=1.00; FULL1 G2 s=1.00 is carried as a near-positive
reference. Eight conditions, fixed pre-projection RMS `g2_ref_std`, seeds 0–4, no amplitude or
base sweep. The probe reports both old screen flags and the pre-registered continuous
`far_preserved` / `far_preserved_window` readout (03e §4–§5). Settings:
[`03e_probe_b_amend_settings.md`](03e_probe_b_amend_settings.md). The
runner/launcher support `probe_b_amend`; local board/config/analysis self-tests pass. It has
since run; see the execution note below.

**Probe B-amend execution note (2026-12-30).** The run completed all 8 conditions
(`TECHNICAL: PASS`, 349.9 s). B0 and the three bridge/reference conditions reproduce Probe B
exactly (unit max diff 0.0; all summary metrics equal). **No G0MICRO organization reaches
`far_preserved_window`**: checker bridge is far-preserved but mid mean +.0183; hstripe bridge
has mid_gain_ok (+.0392, max failing +.1263) but fails far guard/overall; vstripe, diag,
mosaic2 and random all fail far preservation and have negative mid mean gains
(−.160/−.014/−.066/−.098), with mid c03 dropping to .364/.636/.636/.545 and holdout c03 to
.50/.75/.625/.625. The FULL1 reference is the only condition with window=1 (calibration, not a
new organization). This is the all-fail/negative row of 03e §5: report negative for the tested
G0-grain microtexture organization angle, do not add G0 patterns or reroll seeds, and proceed
to **Probe C** (attribution/constraint; frozen in 03f). Base selection stays deferred to
Stage 1.5 after the existence decision. Full result:
[`03e_probe_b_amend_settings.md`](03e_probe_b_amend_settings.md) §6.

**Probe C (frozen/implemented 2026-12-30).** On the fixed r250 base, Probe C compares the
inherited FULL1 G2 s=.50 near-positive carrier with a free/unconstrained full-detail control,
a flat-coarse-envelope control, a matched free random control, an exact HSTRIPE s=1.00 stress
bridge, and two actual-far tolerance boards (FULL1 s=.50 and HSTRIPE s=1). The free control
allows G1 parent means to vary and matches the inherited board's post-clip pixel detail RMS;
the flat control uses a constant envelope at the B0 unit mean plus the exact inherited detail.
The stronger constraint is a pre-registered far-detail RMS tolerance of 0.50 relative to the
carrier, built from the actual deployment homographies for the 12 training far frames (both
views, `area_samples=4`, aligned 2x2 far-pixel blocks) and applied by closed-form ridge
projection in the exact zero-G1/G0-mean subspace. No victim gradients, no training, no
amplitude or tolerance sweep. The runner/launcher support `probe_c`; local board, operator,
projection, bridge and config self-tests pass. Full settings and decision logic:
[`03f_probe_c_settings.md`](03f_probe_c_settings.md).

**Probe C execution note (2026-12-30).** The run completed all 8 conditions (`TECHNICAL: PASS`,
345.9 s, seeds 0–4). B0 and both inherited bridges reproduce Probe B exactly (unit max diff
0.0; all comparable metrics equal). The FAROP operator used 12 training far frames, both views
and 2x2 far-pixel blocks: 34,788 rows, effective rank 1152 equal to the parent-nullspace
dimension (exact far consistency would force zero detail). `INHERIT__FULL1_g2_s0.50` and
`FARCONS__FULL1_g2_s0.50` both reach `far_preserved_window=1`; the constraining projection
(far RMS ratio target .50, post-graft .513; detail retention .79) keeps far c03 1.000, far min
.3079, mid gain +.0242 and overall c03 .8966. `FARCONS__HSTRIPE_g2_s1.00` recovers the far
guard (far min .2429 → .2824, far mean Δ −.0079 → −.0024) and keeps mid gain +.0289, but far
c03 .917 < B0 1.000, far min < floor .2926 and overall c03 .862 < B0 .897 keep window=0.
`FREE__FULL1_full_match` loses far and has mid gain +.0043; `FLAT__FULL1_g2_s0.50` collapses
all bands; `RANDOM__free_full_match` has mid gain −.0766; old `positive_raw=0` everywhere.
**Stage 1 static-screen result (pre-review; existence reopened 2026-12-30):** constrained
compatibility/carrier signal on fixed r250 (not an adoption result and not old positive_raw);
attribution supports parent-mean inheritance and the B0 coarse envelope; 0.50 tolerance
preserves the near-positive window but is not sufficient for the full HSTRIPE window. No
threshold/tolerance/seed change. The pre-review path pointed to Stage 1.5 base selection; that
gate is now **on hold** pending the scale-channel existence review. No Stage 2 design or
training yet. Full result:
[`03f_probe_c_settings.md`](03f_probe_c_settings.md) §6.

Stage 1 has no training step. Outputs are a response map, graft table, attribution controls,
readback audit, anchor note, and a written static-screen result. The pre-review path was
positive/partial → Stage 1.5 base selection → Stage 2; negative → report/revise
representation/constraint. **Post-review (2026-12-30): the existence gate is reopened and
Stage 1.5 is on hold; see `00_scale_channel_existence_review.md`.**

---

## 5. Decision logic

| observation | interpretation | next step |
|---|---|---|
| far-safe + mid-effective + inheritance/constraint controls support attribution | existence/carrier signal | write the existence conclusion, then Stage 1.5 base selection, then Stage 2 mid-level design comparison; no direct 300-round training |
| mid improvement but far crosses the guard | block-mean constraint is insufficient or detail leaks | run stronger actual-far constraint probe; do not yet declare scale multiplex negative |
| far-safe but no mid improvement | no effective fine structure at tested scales/sources | report negative for this tested design space; stop or revise representation/scale; do not start sustained training |
| neither far-safe nor mid gain | no usable window in the tested design space | report negative; stop or revise representation |

Additional interpretation rules:

- **Random scan only shows mid response, not attack gain:** do not call this negative yet if
  graft results are pending. If the graft also fails to produce a mid gain, the balance is
  negative for the tested scales/sources.
- **Graft fails but scan finds a far-safe mid-responsive window:** treat as unresolved; inspect
  retention, scale mismatch and source/envelope compatibility before Stage 2.
- **Mid gain that pushes far beyond the guard:** this is positive for visibility but negative
  for the current constraint; the constraint problem must be solved before Stage 2 can test the
  design.
- **Anchor-specific fragility:** record it; a pre-registered second-anchor check can separate an
  anchor property from a construction property, but anchor switching cannot rescue a negative.
- **Fixed-base existence, deferred base selection (2026-12-29):** the existence probes
  (A/B/B-confirm/B-amend/C) run on the current r250 base. Base-round selection (including the
  possible late-round overfitting concern, e.g. r140/r200/r250 candidates) and the former
  Probe D are deferred to a Stage 1.5 gate after the existence discussion and before design.
  Do not use base selection to rescue a negative existence result, and do not choose the base
  after seeing which one makes the refinement pass.
- **Microtexture organization (B-amend):** far preservation is judged with the continuous
  far-margin window in 03e §4, not only the old binary `far_clean`; an organization window is
  `far_preserved ∧ mid mean gain >= .02 ∧ overall_ok`. If G1-level content inside G0 increases
  mid response but loses far preservation, the next question is the actual-far constraint, not
  a longer pattern sweep.
- **Probe C inheritance/constraint attribution (2026-12-30):** the same continuous
  `far_preserved_window` is the primary window for the inherited, free, flat-coarse, random and
  actual-far-tolerance conditions. Inherited vs free tests parent-mean preservation; flat-coarse
  tests B0 coarse-envelope interaction; free random tests generic free amplitude; FARCONS tests
  the pre-registered 0.50 far-detail RMS tolerance on FULL1 s=.50 and HSTRIPE s=1.00. A bridge
  failure aborts interpretation. No threshold/tolerance lowering, seed reroll or base selection
  is allowed; the result feeds the existence decision (03f §5).
- **Stage 1 static-screen result (2026-12-30; pre-review; existence reopened):** Probe C yields
  a **constrained compatibility/carrier signal**. The inherited and actual-far-constrained
  FULL1 G2 s=.50 carriers reach
  `far_preserved_window=1`; FREE/FLAT/RANDOM fail and support the value of parent-mean
  inheritance and the B0 coarse envelope. FARCONS recovers the HSTRIPE far guard but not its
  full window, so 0.50 tolerance is adequate for the near-positive, not universally sufficient.
  Old `positive_raw=0`, far margins remain seed-sensitive, and fixed-r250 results are
  conditional. The pre-review reading called this a sufficiently strong partial for Stage 1
  and pointed to **Stage 1.5 base selection**; the 2026-12-30 review reopens existence and puts
  Stage 1.5 on hold pending a core scale-channel test. No threshold/tolerance/seed/base change
  here.

A Stage 1 positive signal is not an adoption result; it first passes Stage 1.5 base selection
before Stage 2 design. If Stage 1 is negative, D2 should report that negative result and stop
or revise the representation before any sustained training.

---

## 6. Non-goals and pitfalls to avoid

- No 300-round D2 training, no lr/trust-region/optimizer/checkpoint sweep, no objective changes
  to rescue a probe. Those belong to implementation/Stage 3 and must not be mixed into the
  existence question.
- No selection on holdout frames; no choosing amplitude, pattern, anchor, or gate after seeing
  results; no reporting only the best seed/pattern.
- Do not equate exact C1/C2 readback with actual far invariance; smoke and the pilot already
  showed actual far can move while coarse readback is exact.
- Do not require G2 to succeed: near is already at 1.0 coverage and whether G2 is needed is a
  Stage 2 design question. G2 is included as a fine-scale bound and a two-level carrier test.
- Do not let one G1 split layout stand in for the whole scale hypothesis; if the scale boundary
  is the issue, evaluate the scale ladder before changing grids.
- Do not repeat the historical weighted multiscale mixture / learned per-pixel weight route.
- Do not make graded claims from the single primary anchor; call these mechanism evidence only.
- No P0/physical/printability claims from Stage 1 digital probes.

---

## 7. Settings to freeze before implementation

The approved part of this document is the question framing, probe structure, controls, readout
definitions and decision logic. The following implementation settings are deliberately still
open; they must be filled into a Stage 1 settings table and frozen before running. Any change
after results exist goes into the amendment log and P2 decision log.

The Step 0 + Probe A minimal-first-packet settings are frozen in
[`03b_step0_probe_a_settings.md`](03b_step0_probe_a_settings.md); the focused Probe B run is in 03c and
its fresh-seed confirmation is in 03d, Probe B-amend is frozen in 03e, and Probe C is frozen in
03f. The rows below describe the remaining open settings (the Stage 1.5 base-selection gate).

| setting | what must be fixed | current status |
|---|---|---|
| Candidate scales | G1, G2, G0; threshold for inserting an intermediate 3–4 px scale | Probe A G1/G2; Probe B G2-only in 03c; B-amend fixes G0 grain + 1-px org in 03e; broader scale ladder TBD |
| Pattern family | random seeds and structured pattern(s); number of patterns | Probe A random G1+G2; Probe B G2 patterns in 03c; B-amend six G0-grain organizations in 03e; broader family TBD |
| Amplitude ladder | geometric amplitude values and units (board tone); maximum amplitude | Probe A/B evaluated at {.25,.50,1.00}; B-amend fixed at `g2_ref_std` (no amplitude sweep); broader ladder TBD |
| Graft construction | EQDP/FULL1 detail extraction, G1-only versus G1+G2, graft scaling ladder, retention metric | frozen in 03b (including geometry bridge) |
| Far-safe criterion | guard-level vs zero-far-loss; exact training-far thresholds | Step 0/A/B/confirmation: `far_guard_pass` + `far_clean`; B-amend adds `far_preserved` / `far_preserved_window` with continuous far margins (03e) |
| Mid-effective criterion | target training mid frames, minimum continuous/c03 effect size, whether any frame must cross 0.3 | Step 0/A/B/confirmation: mid mean gain ≥ .02 + failing-frame gain ≥ .10; B-amend window uses mid mean ≥ .02 and reports failing-frame gains/old `mid_gain_ok` |
| Attribution controls | exact free-detail definition, flat-coarse construction, matching of amplitude, organization attribution | frozen in 03f: free full-detail at matched post-clip RMS with no parent-mean projection; flat constant B0-mean envelope + exact inherited detail; matched free random; actual-far 0.50 tolerance with 2x2 blocks / both views / training far frames |
| Base/anchor control | base-round and anchor selection, overfitting/stability check, minimal carry-over | deferred to Stage 1.5 after existence; candidates incl. r140/r150–170, r200, r250; second anchor `const/seed4` r290; trigger TBD |
| Execution scope | frames per evaluation, deterministic mode, GPU allocation, output root | frozen for Step 0/A/B/confirmation/B-amend/C: 270–306, area4 strict, `D2/stage1/` |
| Confirmation | victim RNG seeds, board identity, decision rule | frozen in 03d: seeds 5–9; 10 Probe B boards; same thresholds; primary FULL1 G2 s=.50/1.00; no threshold/condition search |
| Probe B-amend | coarse grain, microtexture organizations, amplitude, far window, decision | frozen in 03e: r250 base; G0 4x5 grain; 6 organizations + random; bridge CHECKER/HSTRIPE + FULL1 reference; seeds 0–4; fixed `g2_ref_std`; `far_preserved_window` primary; no amplitude/base sweep |
| Probe C | free/flat definitions, matched amplitude, actual-far operator/tolerance, decision | frozen in 03f: 8 conditions; FULL1 s=.50 + HSTRIPE s=1 bridges; free full detail matched post-clip; flat constant B0 mean; 0.50 far-detail RMS tolerance (training far frames, both views, 2x2 blocks, area4); `far_preserved_window` primary; no tolerance/base sweep |

The implementation reuses `src/utils/d2_grid.py`, the existing D2/Deployment evaluator and the
forward library `experiments/lib.py`. New forward-only pieces are
`src/utils/d2_stage1_boards.py` (geometry adaptation, decomposition, exact inherited graft),
`src/utils/d2_stage1_analysis.py` (summary/screen rules),
`src/utils/d2_stage1_steps.py` (per-step seeds/conditions/settings mapping),
`experiments/probes/scale_multiplex/d2_scale_multiplex/d2_stage1_probe.py` (Step 0 / Probe A / Probe B / confirmation / B-amend runner) and
`launch_d2_stage1.sh`; no optimizer or D2 training fork is used.

---

## 8. Amendment log

| date | version | change | reason |
|---|---|---|---|
| 2026-12-30 | v0.2.1-s5 Probe C result + Stage 1 existence decision | 8 conditions complete (`TECHNICAL: PASS`, 345.9 s, seeds 0–4); bridges/B0 exact; operator 34,788 rows / effective rank 1152 = parent-nullspace dim; no old positive (`positive_raw=0`); `INHERIT__FULL1_g2_s0.50` and `FARCONS__FULL1_g2_s0.50` reach `far_preserved_window=1`; FREE/FLAT/RANDOM fail; FARCONS HSTRIPE recovers far guard (far min .2429→.2824) but window=0 (far c03 .917, far min < floor .2926, overall c03 .862 < B0 .897) | constrained existence/carrier signal on fixed r250 (sufficiently strong partial); attribution supports parent-mean inheritance and B0 coarse envelope; 0.50 tolerance adequate for near-positive but not full HSTRIPE window; no threshold/tolerance/seed change; next Stage 1.5 base-selection gate; no Stage 2/training yet |
| 2026-12-30 | v0.2.1-s5 | Probe C frozen/implemented in [`03f_probe_c_settings.md`](03f_probe_c_settings.md): fixed r250; 8 conditions (B0, FULL1 s=.50 and HSTRIPE s=1 bridges, free full-detail, flat-coarse, free random, two FARCONS boards); actual-far operator on training far frames 270–276/281–285, both views, 2x2 far-pixel blocks, area4; far-detail RMS tolerance 0.50; `far_preserved_window` primary; runner/launcher support `probe_c`; local tests pass, run pending | B-amend negative for G0-grain organization; protocol §3C requires inheritance/free/flat-coarse attribution plus a minimal stronger actual-far constraint before the existence decision; base selection still deferred to Stage 1.5 |
| 2026-12-30 | v0.2.1-s4 B-amend result | 8 conditions complete (`TECHNICAL: PASS`, 349.9 s); bridges/reference/B0 reproduce Probe B exactly; no G0MICRO organization reaches `far_preserved_window`; checker far-preserved but mid +.0183; hstripe mid_gain_ok but far fails; vstripe/diag/mosaic2/random fail far and have negative mid mean; FULL1 reference window=1 calibration | negative for tested G0-grain microtexture organization angle; no threshold change/seed reroll; next Probe C; base selection still deferred to Stage 1.5 |
| 2026-12-29 | v0.2.1-s4 | Probe B-amend frozen/implemented in [`03e_probe_b_amend_settings.md`](03e_probe_b_amend_settings.md): fixed r250 + G0 4x5 grain; six G0 microtexture organizations + random + FULL1 reference; seeds 0–4; fixed `g2_ref_std`; `far_preserved_window` primary; base selection/Probe D deferred to Stage 1.5 after existence; runner/launcher support `probe_b_amend`; local tests pass, run pending | user direction: add microtexture organization under actual far preservation to existence validation; defer base selection until after existence discussion; keep r250 fixed for now |
| 2026-12-29 | v0.2.1-s3 confirmation result | 10 conditions complete (`TECHNICAL: PASS`, 1071.0 s); boards identical to Probe B; no frozen positive (`positive_raw=0`, `specific_positive=0`); FULL1 G2 s=.50/1.00 reproducible partial signal (far-clean/overall-ok, mid mean +.0286/+.0341 all five seeds ≥ .02, failing max +.0744/+.0800 < .10); random controls fail far guard; CHECKER far-safe/weak; HSTRIPE s=1.00 mid_gain_ok but far guard fail; frame-270 margin threshold-fragile; candidate mid coverage unchanged, s=1 random controls drop to .636 | reproducible partial signal, not confirmed positive; no threshold lowering/seed reroll; move to Probe C/constraint or Stage 2 design; no training |
| 2026-12-29 | v0.2.1-s3 | Probe B fresh-seed confirmation frozen in [`03d_probe_b_confirm_settings.md`](03d_probe_b_confirm_settings.md): 10 Probe B conditions, victim seeds 5–9, same boards/thresholds, primary FULL1 G2 s=.50/1.00; runner/launcher support `probe_b_confirm`; implemented, run pending | Probe B near-positive on seeds 0–4; check victim-RNG robustness before Stage 2; no threshold change or seed shopping |
| 2026-12-29 | v0.2.1-s2 Probe B result | Probe B complete (`TECHNICAL: PASS`, 1210.4 s): no frozen positive (`positive_raw=0`, `specific_positive=0`); FULL1 G2-only s=.50/1.00 near-positive (far-clean/overall-ok, mid mean +.0267/+.0325 all seeds positive, failing max +.0730/+.0926 below .10); random/FULL1 and HSTRIPE leak far at frames 270/271; CHECKER far-safe but mid +.0183; candidate mid coverage unchanged, s=1 random controls drop to .636; seed-4 extra far-frame loss | mixed near-positive at G2; Stage 1 unresolved; propose fresh victim-seed confirmation (5–9) before Stage 2; no threshold change, no sustained training |
| 2026-12-29 | v0.2.1-s2 | focused G2-only Probe B settings frozen in [`03c_probe_b_g2_settings.md`](03c_probe_b_g2_settings.md); runner/launcher support `probe_b_g2`; 19 conditions, 5-seed CRN, same screening gates; run pending | Probe A negative for G1/G1+G2; G2-only 1-px scale untested and is the missing scale window |
| 2026-12-29 | v0.2.1-s1 Probe A result | Probe A negative for tested graft/random conditions (`positive_raw=0`): far leakage in all grafts (frames 270/271; seed-paired far mean down every seed), best mid-mean +.009, G1+G2 no gain over G1; pilot r20 reference still far-clean/mid-effective; G2-only untested | Block-mean inheritance insufficient for generic detail; propose focused G2-only Probe B; no sustained training |
| 2026-12-29 | v0.2.1-s1 Step 0 PASS | five-seed Step 0 passed B0 seed-0 parity, D0 mean sanity and geometry-bridge gates; seed noise recorded; Probe A thresholds unchanged; Probe A next | Step 0 validation complete; begin Probe A only after this gate |
| 2026-12-29 | v0.2.1-s1 amendment 2 | victim stochasticity identified (PatchMatch torch.rand/uniform_ in eval); evaluate with fixed EVAL_SEEDS=(0,1,2,3,4), common random numbers, seed-averaged metrics; B0 seed-0 parity + D0 means + bridge are gates, pilot/D0 coverage report-only | second Step 0 run disproved the CPU/GPU rendering hypothesis; Probe A design/thresholds unchanged |
| 2026-12-29 | v0.2.1-s1 amendment 1 | (superseded diagnosis) Step 0/A rendering aligned to the D2 trainer (GPU board rendering); D0 source coverage report-only | first Step 0 run; hypothesis disproved by the second run — see amendment 2 |
| 2026-12-29 | v0.2.1-s1 | froze Step 0 + Probe A settings in [`03b_step0_probe_a_settings.md`](03b_step0_probe_a_settings.md); recorded the 32×36→32×45 horizontal-resampling geometry bridge and Step 0 bridge gate; split the original A+B minimal packet into Step 0 + Probe A first, Probe B next | implementation of the approved Stage 1 protocol before any run; execution-order split only |
| 2026-12-29 | v0.2.1 | Stage 1 protocol approved and recorded: four probes A–D, reference/readout definitions, decision logic, non-goals, settings-to-freeze list; no experiment launched | user approved the Stage 1 experimental approach before implementation |
