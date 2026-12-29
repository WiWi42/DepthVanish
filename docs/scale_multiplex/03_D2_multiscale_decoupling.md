# D2 — Scale-inherited refinement (v0.1 initial draft)

**Status (2026-12-28).** **Initial implementation draft v0.1, approved by the user as the
starting point for D2; Step 0 preflight and 2-round smoke passed; D2 training is not yet
launched.** Smoke at lr=0.1 showed immediate far instability, so the next step is a short
learning-rate stability pilot before the 300-round D2-A. The user approved this version with the
understanding that more specific settings will be updated stepwise as experiments are run.
Every change from this baseline must be recorded (see §11 and the P2 decision log); do not
reword gates after seeing results.

**Implementation progress (2026-12-28).** Step 0a math/readback layer is implemented and passed
the local NumPy self-test; the D2 board wrapper, D2 trainer fork, default-off config keys, torch
preflight and preflight launcher are written and syntax-checked. Server preflight (anchor fetch,
torch readback, 2-round strict smoke) and D2-A are **not yet run**; see §7.

**Preflight debugging (2026-12-28).** First server preflight (via
`launch_d2_preflight.sh`) passed Step 0a grid/readback math, then failed Step 0b at the
`clamp_units` tone-bound assertion: `unit_min=-0.517797`, `unit_max=0.514971`, with exact
readback errors 5.96e-8. The alternating clamp/projection was replaced by a per-parent exact
box + weighted-mean projection (`project_parents_values` / `_project_children`), and an explicit
anchor/B0 range check + failure-artifact logging were added. Local NumPy projection tests pass;
the second server preflight passed Step 0a and Step 0b: anchor SHA-256
`47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2`, anchor/B0 range
`[-0.5, 0.5]`, round-0 max difference 5.96e-8, gradient max-abs 4.37e-3.

**Round-0 reference note.** The zero-detail smoke checkpoint (round 1, before any optimizer
step) reproduced the anchor's coverage (training overall c03 .8966, all-37 .8649; far c03 1.0;
near c03 1.0) but had small mean differences from the archived D3a report (training mean .4374
vs .4387; far mean .4369 vs .4321; mid c03 .7273 vs D3a all-37 .667). For comparing D2
checkpoints and computing the far guard, use a same-run zero-detail baseline (or the D2
evaluator on the anchor), not mixed archived/all-37 numbers; the pre-registered guard thresholds
remain far c03 >= .90, far min >= .273, far mean >= .410.

**Smoke result and LR instability (2026-12-28).** The 2-round strict smoke
(`D2/_preflight/d2_smoke_g1`) completed mechanically with strict deterministic mode, D2 stage g1,
optimizer Adam lr=0.1, and checkpoint artifacts. Round 1 was the zero-detail anchor baseline
(training overall c03 .8966; far c03 1.0). Round 2 (after one optimizer step) collapsed:
training overall c03 .5172, training far c03 .4167, far mean .2533, far min .0226; all-37
coverage .4865, far c03 .4375. The detail amplitude after one step was [-0.160, +0.160]
(std .082) and 69/288 G1 cells (24%) were clamped at the +/-0.5 boundary (baseline 24/288,
8.3%). This is an optimization-stability failure at constant lr=0.1, not a readback/mapping
failure; **D2-A is not launched at lr=0.1.** The preflight launcher's smoke path check was also
fixed: the trainer writes to `$SMOKE_DIR/<exp.name>/`, not directly to `$SMOKE_DIR/`.

D2 builds on a successful far-effective coarse board `B0`: refine it through nested, deterministic
coarse-to-fine projections, with fine detail that is invisible (or nearly invisible) at far and
can produce new attack-relevant behaviour at closer distances. The hierarchy is anchored on `B0`
and invertible by construction: coarse readback reconstructs the parent at every level, and a
failed refinement can be rolled back by truncation to the previous accepted level.

**Archive note (old D2 plan).** The previous multiscale A/B/C plan (`Level 0 = D3 winner`,
learned mixture, mid-first gate) was never executed and is superseded. Its text is preserved in
git history (`git show 882ad84:docs/scale_multiplex/03_D2_multiscale_decoupling.md`) and
summarised in [`12_D2_design_brief_20261228.md`](12_D2_design_brief_20261228.md) §5.1. Do not
run the old plan.

**Depends on.** D1/D1b B1 base and D3 closure; anchor `B0` = D3a strict
`d3as_const_s2024` selected round 250.
**Blocks.** D4. D2 results feed the D4 freeze and later validation.

---

## 1. Question and hypothesis

**Question.** Given a frozen far-effective coarse board `B0`, can we add nested fine structure
that (i) reconstructs `B0` exactly under a fixed coarse-graining operator, (ii) leaves the actual
far victim effect intact, and (iii) improves the overall trajectory effect — in particular the
currently failing mid frames — at closer distances?

**Hypothesis.** An attack texture can be inherited across scales: fine detail can live in the
part of pattern space that is removed by far observation but becomes resolvable at mid/near
distances, where it creates new effective matching relations. A nested hierarchy with parent
aggregation and exact readback should make far preservation structural rather than dependent on a
learned multi-scale mixture.

**Why this is not the old multiscale mixture.** The old experiments optimized independent level
textures with learned per-pixel softmax weights from scratch, with no parent constraint and no
guaranteed coarse readback. Here `B0` is fixed and the coarse state is a deterministic projection
of the finer state; the fine detail is constrained to the kernel of that projection, and there are
no learned per-pixel mixing weights. The evidence that the old mixture was unstable is a warning,
not a refutation of this different construction.

---

## 2. Fixed anchor and current baseline

- Anchor: **`B0 = D3a strict d3as_const_s2024`, round 250** (`_unit.npy`).
  - Raw artifact is on the server under `results/temporal/scale_multiplex/D3a_strict/`; the local
    repo has the D3a `effect.csv` files but not the raw checkpoints. Use the exact float32
    `_unit.npy`, never the lossy `_unit.jpg`; record its SHA-256 in the run manifest.
- Fixed setting (do not change in D2 v0.1): VKITTI2 Scene18 clone, frames 270–306; far 270–285,
  mid 286–300, near 301–306; DeepPruner; board 128×181, unit 32×45, leaf 8×9, `area_samples=4`,
  `period_k=1`, all-frame equalisation ON, 300 rounds, strict deterministic mode.
- Current baseline, training-frame metrics (29 training frames; 8 holdout frames never used for
  selection):

| metric | `B0` training frames |
|---|---:|
| overall coverage@0.3 | .8966 (26/29) |
| overall mean suppression | .4387 |
| overall worst suppression | +.0161 |
| far c03 / min / mean | 1.000 / .3035 / .4321 |
| mid c03 | .7273 |
| near c03 | 1.000 |

Full-window descriptive values (all 37): coverage@0.3 = .8649 (32/37), mean = .4222, worst =
+.0005. Far 16/16 and near 6/6 pass; the five failing frames are all mid: **293/294** (holdout,
6.36/6.12 m) and **297/298/300** (training, 5.32/5.08/4.56 m). D2 coverage gains can therefore
only come from these mid frames; holdout frames are not available for tuning.

The D3a baseline is continuous tone (`binarize_ste=False`, `quant_levels=0`), unit values in
`[-0.5, 0.5]`; D2 v0.1 keeps that domain. Palette/printability remains P0 work.

---

## 3. Hierarchy and notation

Use the same notation as the design discussion:

```text
C_s : V_s → V_{s-1}     coarse-graining / projection
U_s : V_{s-1} → V_s     lift / piecewise-constant refinement
W_s = ker C_s           detail space at level s
B_s = U_s B_{s-1} + w_s,   w_s ∈ W_s
C_s B_s = B_{s-1}
```

For this first implementation use three levels:

| level | grid | cell size | state | role |
|---|---|---|---|---|
| `G0` | 8×9 | 4×5 board px | `B0` fixed | far-effective coarse board |
| `G1` | 16×18 | 2×2 or 2×3 board px (alternating; average ≈2×2.5) | `B1` learned in D2-A | first refinement; main target is the failing 5–6 m mid frames |
| `G2` | 32×45 | 1×1 board px | `B2` learned in D2-B (conditional) | finest refinement; optional step after D2-A succeeds |

### 3.1 Integer grid layout

Because each `G0` cell is 4×5 board px, D2 v0.1 uses an exact integer partition rather than a
2.5-px raster:

- rows: each 4-px coarse row splits into 2 px + 2 px;
- columns: each 5-px coarse column splits into 2 px + 3 px (fixed order);
- therefore each `G0` cell has four `G1` children with areas 4, 6, 4, 6 px²;
- every `G1` cell (2 rows × 2 or 3 cols) splits into its 1×1 pixels at `G2`.

Thus `C1` is the area-weighted average of each `G0` cell's four `G1` children; `C2` is the
unweighted mean of the pixels in each `G1` cell. `U1` replicates a `G0` value to its four `G1`
children; `U2` replicates a `G1` value to its pixels. Then `C1 U1 = I` and `C2 U2 = I` exactly.

**Degrees of freedom.**

- `G1`: `16×18 = 288` values minus `8×9 = 72` parent-mean constraints → **216 new DOF**.
- `G2`: `32×45 = 1440` values minus `16×18 = 288` G1-mean constraints → **1152 new DOF**
  relative to `B1`.
- Relative to `B0`, the full hierarchy has 1368 zero-mean detail DOF.

The raw count is not the bottleneck; the question is how much of this space is far-insensitive
and mid-effective.

### 3.2 Reconstruction and rollback

- `B1 = U1 B0 + w1`, `w1 ∈ W1`, so `C1 B1 = B0` exactly.
- `B2 = U2 B1 + w2`, `w2 ∈ W2`, so `C2 B2 = B1` and `C1 C2 B2 = B0`.
- In D2-A the rendered board is `U2 B1` (the G1 texture lifted to the 32×45 unit).
- D2-B renders `B2`; if it fails, roll back to the accepted `B1`; if D2-A fails, keep `B0`.
- The algebraic reconstruction is audited by a numerical readback check at every checkpoint. It is
  **not** a substitute for actual far victim metrics; actual far frames are still guarded (§6).

### 3.3 Parameterization and bounds

- `w1`: per parent, 4 child offsets with weighted sum zero. Implement as raw 4 values minus their
  per-parent weighted mean; 3 effective DOF per parent, 216 total.
- `w2`: per G1 cell, raw pixel offsets minus that cell's mean; 1152 effective DOF.
- Keep all unit values in `[-0.5, 0.5]`. After each optimizer step, apply clamp + zero-mean
  re-projection (iterate if necessary) and assert the readback error is within tolerance.
- If a parent value is at a boundary with no local headroom for nonconstant children, record it
  in preflight and freeze details for that parent; do not silently break exact reconstruction.
- Initial details are zero (`w1=0`, `w2=0`), so the starting board equals its parent exactly.
  Preflight checks that the gradient with respect to `w1` is non-zero at this state; if it is zero,
  a fixed-seed zero-mean small perturbation may be tested as a diagnostic, not silently assumed.

---

## 4. Training protocol

### 4.1 Base recipe (D3a `const` objective; lr set by Step 1 pilot)

- Objective/loss: same all-frame equalized attack loss as D3a constant-lr baseline; no coverage
  weights, no distance target, no delayed/cosine schedule, no new far-consistency loss in the first
  batch.
- Optimizer: Adam, constant lr **selected by the Step 1 stability pilot** from candidates
  {0.01, 0.02, 0.05}; 300 rounds; checkpoint every 10 rounds. The original v0.1 suggestion of
  lr=0.1 is retired by the smoke result above. Selection rule for the pilot: run 20 rounds per
  candidate from the anchor (checkpoints every 2); choose the largest lr whose training far
  guard passes at every checkpoint (far c03 >= .90, far min >= .273, far mean >= .410). If no
  candidate passes, try a lower lr or stop; do not start D2-A.
- `exp.equalize_frames=true`; `model.loss.period_k=1`; `deploy.area_samples=4`;
  `exp.strict_deterministic=true`; CPU grid-sample strict path; `DPA_RENDER_EMPTY_CACHE=0`.
- Training frames: 270–306 minus holdout (29 frames); holdout 277–280, 291–294 scored only, never
  used for selection.
- Initial details zero; no random coarse initialization. The anchor is loaded, not retrained.

The first batch isolates representation and uses a warm-start-safe constant lr. The LR pilot is an
optimization-stability step, not a hyperparameter search for the attack claim; its candidates and
selection rule are fixed before running. Any further optimization fallback must be declared in the
log and must not post-hoc redefine the main gate.

### 4.2 D2-A — G1 refinement (main experiment)

1. Load and verify `B0`; construct the fixed `G0→G1→G2` maps.
2. Optimize only `w1` (216 effective DOF); `B0` is frozen, `w2=0`.
3. Render the full 32×45 unit as `U2 B1`; take gradients from the same D3a training loss.
4. At each checkpoint evaluate `B0` (reference) and the current `B1` (rendered at 32×45) on training
   frames, holdout, and all 37 for reporting.
5. Select a checkpoint by the rule in §6. If no checkpoint satisfies the D2-A success gate, record
   D2-A as negative, keep `B0`, and stop (do not launch D2-B).
6. If successful, freeze the selected `B1` and its artifacts for D2-B.

### 4.3 D2-B — G2 refinement (conditional)

Only after D2-A selects an accepted `B1`:

1. Load the accepted `B1`; freeze it.
2. Optimize only `w2` (1152 effective DOF relative to `B1`), initialised at zero.
3. Render `B2 = U2 B1 + w2`; evaluate prefixes `B0`, `B1`, `B2`.
4. Select a checkpoint with the same overall-first principle relative to `B1`, with far guard
   always referenced to `B0`.
5. If D2-B is not better than `B1` or fails far guard, roll back to `B1`.

### 4.4 Run order and decision points

1. **Step 0 — preflight** (`d2_preflight`): anchor hash/readback, operator identities, zero-detail
   round-0 equivalence, non-zero gradient, 2-round strict smoke. No 300-round run starts until
   preflight passes.
2. **Step 1 — LR stability pilot** (`D2/pilot/lr{0.01,0.02,0.05}_g1`): 20 rounds at each constant
   lr from the anchor; choose lr by the pre-registered rule in §4.1. D2-A waits for this choice.
3. **Step 2 — D2-A** (`d2a_g1_s2024`): 300 rounds from `B0` at the selected lr. Analyze and decide.
4. **Step 3 — D2-B** (`d2b_g2_s2024`): only if D2-A is positive; otherwise stop.
5. **Step 4 — replication/validation**: if D2-A/B positive, replicate the frozen protocol on the
   second dev anchor (`const/seed4`, r290) and later validation seeds 9–12; D4 owns the n≥3
   graded freeze.

No D2-B or replication runs are launched in the first step. The LR pilot is launched only after
preflight passes.

---

## 5. Checkpoint selection

Selection is on training frames only. At each checkpoint compute the whole-window (29 training
frames) and band metrics; holdout and all-37 are reported but not used.

**Proposed selection rule (D2-A, relative to `B0`):**

1. **Far guard (hard, absolute reference to `B0` training far frames):**
   - far coverage@0.3 ≥ 0.90 × 1.000 = **0.90**;
   - far min suppression ≥ 0.90 × .3035 = **0.273**;
   - far mean suppression ≥ 0.95 × .4321 = **0.410**.
2. **Safety:** no training-frame suppression below 0; training overall mean ≥ 0.95 × .4387 =
   **.4168**.
3. Among checkpoints satisfying (1) and (2), select by lexicographic
   `(overall coverage@0.3, overall mean, overall worst)` on training frames.
4. **D2-A is positive** if the selected checkpoint satisfies:
   - overall coverage@0.3 at least +1 frame over `B0` (27/29 or more), **or**
   - overall coverage@0.3 unchanged and overall mean at least +.005, with worst-frame not lower.
5. Otherwise D2-A is negative.

**D2-B (relative to accepted `B1`):** same far guard referenced to `B0`; safety relative to `B1`
(training mean ≥ 0.95 × `B1` mean; no negative frame); progress relative to `B1` by the same
coverage/mean rule. If D2-B fails, keep `B1`.

No old D2 mid +.1 / worst +.1 gate is used. Far/mid/near and distance profiles are reported as
profiles and used to interpret where any gain comes from. All-37 and holdout metrics are reported
for every checkpoint; adoption beyond mechanism requires replication/validation.

---

## 6. Metrics and outputs

- Primary overall readout: training whole-window coverage@0.3; companions: overall mean, worst,
  coverage@0.5.
- Band profiles: far/mid/near coverage@0.3/@0.5, mean, worst, per-frame suppression; target-frame
  reporting for 293/294 (holdout) and 297/298/300 (training).
- Audit: exact readback errors (`C1 C2 B2 - B0`, `C2 B2 - B1`), tone range, active/frozen parent
  cells, operator identities; far guard checks; level contribution (`B0` vs `B1`, `B1` vs `B2`).
- Every checkpoint saves `_unit.npy` (full B2/rendered unit), `_b1.npy`, `_w1.npy`/`_w2.npy`, a
  readback report, resolved config, log, effect.csv, and manifest (git rev, anchor SHA-256).
- Outputs:
  - `results/temporal/scale_multiplex/D2/D2A_g1_s2024/`
  - `results/temporal/scale_multiplex/D2/D2B_g2_s2024/` (conditional)
  - `results/temporal/scale_multiplex/D2/analysis/<stamp>/`

---

## 7. Implementation map and current build status

| path | purpose |
|---|---|
| `src/utils/d2_grid.py` | pure-NumPy G0/G1/G2 layout + dense C/U operators; self-test and exact DOF audit (216/1152/1368) |
| `src/utils/d2_hierarchy.py` | `D2HierarchyBoard`: load anchor, build G0/G1/G2 maps, `C1/C2/U1/U2`, zero-mean projection, `assemble_unit()`, readback audit |
| `src/opt_video_case_d2.py` | D2 fork of the D3 trainer; uses `D2HierarchyBoard`, otherwise same equalization/loss/checkpoint machinery |
| `src/config/temporal/deeppruner.py` | default-off D2 keys, e.g. `exp.d2_stage=off\|g1\|g2`, `exp.d2_anchor`, `exp.d2_parent`, `exp.d2_anchor_sha256` |
| `experiments/probes/scale_multiplex/d2_grid_selftest.py` | pure-NumPy grid/readback self-test (local and server) |
| `experiments/probes/scale_multiplex/d2_preflight.py` | anchor/grid/operator/round-0/gradient/strict-smoke checks |
| `experiments/probes/scale_multiplex/launch_d2_preflight.sh` | Step 0 runner: NumPy self-test, torch anchor/board preflight, optional 2-round strict trainer smoke |
| `experiments/probes/scale_multiplex/launch_d2_lr_pilot.sh` | Step 1 runner: 20-round LR stability pilot at constant lr {0.01, 0.02, 0.05} from the anchor; outputs under `D2/pilot/lr<lr>_g1/` |
| `experiments/probes/scale_multiplex/launch_d2_strict_3gpu.sh` | **not yet built**: preflight; D2-A; analysis; conditional D2-B; rollback-safe |
| `experiments/probes/scale_multiplex/d2_analyze.py` | **not yet built**: training-only selection, far guard, overall-first ranking, band profiles, holdout/all-37, readback audit |

Implementation constraints:

- Do not modify D3a/D3b scripts or results; D2 uses a separate fork with default-off config keys.
- Reuse existing renderer/tiling/strict-determinism code; only the unit parameterization changes.
- `D2HierarchyBoard` must expose the same unit/board interface the D3 trainer expects; if a wrapper
  is needed, keep `DPABoard` untouched.
- Raw anchor `_unit.npy` must be fetched from the server D3a strict results; record SHA-256.
- Preflight must pass before any training. It checks:
  1. anchor exists/shape/hash; anchor is block-constant on `G0` (or stop and investigate);
  2. `C1 U1 = I`, `C2 U2 = I`; random `w1`/`w2` readback error within tolerance;
  3. `w1=w2=0` reproduces `B0`'s baseline per-frame metrics;
  4. `w1` gradient is finite and non-zero at zero detail;
  5. 2-round strict smoke completes and saves artifacts.

**Current build status (2026-12-28, after preflight/smoke).**

- Implemented: `d2_grid.py`, `d2_hierarchy.py`, `opt_video_case_d2.py`, D2 config keys,
  `d2_grid_selftest.py`, `d2_preflight.py`, `launch_d2_preflight.sh`,
  `launch_d2_lr_pilot.sh`.
- Passed on server: Step 0a grid/readback math; Step 0b anchor/board preflight (anchor sha
  `47ef9cb...`, range `[-0.5,0.5]`, round-0 5.96e-8); Step 0c 2-round strict smoke (mechanical).
- Smoke scientific result: lr=0.1 gives one-step far collapse (training far c03 .4167,
  mean .2533); D2-A must use the LR pilot-selected lr.
- Next: run Step 1 LR pilot; then build D2-A launcher/analyzer and run D2-A.
- Not yet built: D2-A launcher, `d2_analyze.py`.

---

## 8. Risks and interpretation

- **Far leakage:** block-mean preservation is algebraic; actual far frames use perspective, area4
  and discrete sampling. Far guard is the empirical test. If far guard fails consistently while
  readback is exact, the structural constraint is insufficient for the real forward; record that
  as an important negative/modification point rather than weakening the guard post hoc.
- **No mid-effective directions:** if D2-A has no progress, the likely interpretation is that the
  fine-scale space at 2–3 board px does not yield far-null, mid-effective matching for this
  baseline; it may also be an optimization failure (hence the pre-registered lr diagnostic).
- **Print/camera:** fine detail at 2–2.5 board px at 5–6 m must eventually survive P0; D2 is
  digital-first and cannot by itself guarantee physical retention.
- **Single-anchor result:** D2-A/B are mechanism tests on one dev anchor; replication on
  `const/seed4` and validation seeds 9–12 is required before any graded/adopted claim.
- **Near/far ceilings:** current far and near coverage are already 1.00; D2's likely coverage
  upside is the 5 failing mid frames. Far ceiling is not a D2 lever.

---

## 9. What is fixed vs expected to change

Fixed in v0.1: anchor `const/seed2024` r250; hierarchy G0/G1/G2; exact readback constraints;
training-frame split; far guard reference; overall-first selection; D2-A before D2-B; rollback
semantics.

Expected to evolve with results (record every change): learning rate/optimization fallback,
number of rounds/checkpoints, projection/clipping implementation details, far-consistency
amendments if needed, second-anchor/validation schedule, and any `B2`/further-level decision.
Changes that affect pass/fail interpretation must be logged before citing results; do not silently
reinterpret a failed primary.

---

## 10. Results (to fill after runs)

**Executed by:** TODO
**Date(s):** TODO
**git rev:** TODO
**anchor SHA-256:** TODO

| stage | board | selected r | overall c03 (train) | overall mean | far c03/min/mean | mid c03 | near c03 | far guard | decision |
|---|---|---:|---:|---:|---|---:|---:|---|---|
| D2-A | `B1` | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| D2-B | `B2` | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

**Decision:** TODO (D2-A positive/negative; D2-B positive/rollback; chosen board; next step).

---

## 11. Initial-draft amendment log

| date | version | change | reason |
|---|---|---|---|
| 2026-12-28 | v0.1 implementation 0c | Step 0 preflight PASS; 2-round strict smoke mechanically PASS; smoke at lr=0.1 shows one-step far collapse (training far c03 .4167, mean .2533); fixed smoke path check (`save_dir/name`); added LR stability pilot script and selected-lr protocol | optimization-stability finding; representation/gates unchanged; LR pilot before D2-A |
| 2026-12-28 | v0.1 implementation 0b | first server preflight: grid math PASS; clamp tone-bound assertion failed (`unit_min=-0.5178`, `unit_max=0.5150`, readback 5.96e-8). Replaced alternating clamp by exact per-parent box+weighted-mean projection; added anchor/B0 range checks and preflight failure logging | preflight debugging; no plan/gate change; rerun pending |
| 2026-12-28 | v0.1 implementation 0a | added grid/operator module, D2 board class, D2 trainer fork, default-off config keys, preflight/selftest scripts and launcher; local NumPy selftest PASS | begin Step 0; no plan/gate change |
| 2026-12-28 | v0.1 | initial draft: G0/G1/G2 hierarchy, D2-A/D2-B staged protocol, overall-first gates, implementation map | user-approved starting point; settings to be refined as experiments run |
