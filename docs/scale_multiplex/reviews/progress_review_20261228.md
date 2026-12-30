# Progress review — 2026-12-28 (after D3 closure)

This is the whole-project status after closing D3. It supersedes
`session_handoff_20261224.md` for the overall picture; per-stage details remain in the
stage documents.

## 0. Current position

- **Completed:** D0, D1/D1b, strict-determinism/reproducibility work, D3a and D3b.
- **D3 is closed** without an adopted objective or schedule. The mid-first objective/schedule
  loop is stopped.
- **D3b delayed cosine is not adopted.** It was mechanically valid (4/4 prefix PASS,
  post-onset change YES) but gave 0/4 full-success and no whole-window coverage gain; only
  `deficit/seed4` was a clean one-seed positive.
- **Current descriptive whole-window snapshot (D3a selected checkpoints, dev seeds):**
  all-37-frame coverage@0.3 **0.811–0.865**, all-window mean suppression **0.399–0.425**.
  No D3 objective or schedule candidate exceeded the constant-lr controls on the overall
  readout. The best coverage values are tied at 0.865 (`const/seed2024`, `deficit/seed4`).
- **D2/D4/P0–P2 remain planned**; D2 is the next stage in the stage map, but its entry base,
  primary readout and gate must be re-framed after the D3 closure (see §7).
- **User direction 2026-12-28:** first evaluate the **overall effect the pipeline can get**;
  adjust distance-specific (far/mid/near) profiles after that. This supersedes mid-first
  gating for the next stage.

## 1. Goal and fixed setting

One physically printable patch that keeps a stereo video attack effective over a trajectory,
then get it through print-and-capture. The fixed test case is VKITTI2 scene18 clone (frames
270–306; far 270–285, mid 286–300, near 301–306), primary victim DeepPruner, board 128×181,
unit 32×45, leaf 8×9, `area4`, 300 rounds, `init_noise=0.02`.

The workflow is **digital first, physical after**: D0→D1/D1b→D3→D2→D4→P0→P1, with P2 as the
decision tree when a gate fails. Cross-model transfer is deferred; P0/P1 have not started.

## 2. Stage status

| stage | status | what it established / what is next |
|---|---|---|
| D0 | complete 2026-12-11 | Far effect is low-frequency; legal leaf is 8×9 = 4×4 board px; cells above ~5 board px collapse. Print physicality is a representation-time constraint (C1 high risk if P0 finds `c* ≥ 5.1` board px). |
| D1/D1b | complete | Legal single-scale N4/k1 envelope works for far: B1 all-frame far .88 / mid .60 / near 1.00; selected r210 far .81 / min .204 / mid .733. Mid gap is partly a training-schedule issue, not proved to be a single-scale representation limit. |
| Reproducibility | complete | Strict deterministic mode + CPU grid_sample gives bitwise-identical 300-round repeats. Strict far success is sparse: 2/14 across the pre-registered seed panels (seed2024, seed4) vs legacy 7/19; no magic seed. Development seeds: 2024, 4; validation seeds 9–12 not run. |
| D3a | complete 2026-12-25 | Strict control reproduced archived seed2024/4. No clean objective winner: `deficit` only candidate (seed2024 full-success .813/.209, mid .733, but loses far; seed4 far 1.0/.300, mid .667), `disttarget` negative, `noeq` fails, equalisation stays ON. |
| D3b | complete 2026-12-28 | Onset-aware delayed cosine: 4/4 prefix PASS; `const` delayed not useful under rule; `deficit` delayed passes literally on both seeds only because of a mid-blindness flaw in the usefulness rule; only `deficit/seed4` is a clean one-seed positive. Delayed schedule not adopted. D3 closed. |
| D2 | **next (not run)** | Multiscale decoupling, still planned and not skipped; entry base/readout must reflect the overall-first reorientation. |
| D4 | planned | Digital candidate freeze (n≥3 seeds, print-ready artefact, legality audit, cross-model inference). |
| P0 | planned | Print-capture calibration (`r_min`, `K`, `c*`), first physical step. |
| P1 | planned | Physical verification (static distances + moving trajectory; D435i). |
| P2 | decision document | Invoked when a gate fails. |

## 3. What D3 showed

### D3a — objective screen (strict; 4 arms × 2 dev seeds)

Selected checkpoint, all-frame metrics:

| arm | seed | selected | far c03/min | far mean | mid c03 | far range 200–300 | verdict |
|---|---:|---:|---|---:|---:|---:|---|
| const | 2024 | r250 | 1.000/.303 | .441 | .667 | .3125 | partial |
| const | 4 | r290 | .938/.243 | .420 | .667 | .8125 | partial |
| deficit | 2024 | r170 | .813/.209 | .381 | .733 | .0625 | full-success* |
| deficit | 4 | r240 | 1.000/.300 | .419 | .667 | .1875 | partial |
| disttarget | 2024 | r220 | .813/.209 | .364 | .667 | .2500 | partial |
| disttarget | 4 | r10 | .000/−.016 | −.005 | .000 | .0000 | fail |
| noeq | 2024 | r10 | .000/−.020 | −.010 | .000 | .0000 | fail |
| noeq | 4 | r210 | .063/−.015 | .014 | .000 | .0625 | fail |

\* `deficit/seed2024` is full-success only by the absolute thresholds; it loses far relative to
same-seed const (far min .303→.209, 15/16 far frames lower, hard 270–272 coverage 3/3→0/3).
Its mid gain is one frame (10/15→11/15, frame 298); held-out mid c03 is .50 for all feasible
arms. The only consistent benefit is stability (far range shrinks .3125→.0625 and .8125→.1875).

**D3a decision:** partial / no clean objective winner; `deficit` is a mid-first provisional
candidate; `disttarget` negative; equalisation ON.

### D3b — onset-aware delayed cosine

`lr_schedule=delayed_cosine` holds lr=0.1 through each run's D3a onset (first of two consecutive
far c03≥.75 checkpoints), then cosine-decays to 0.01 at r300:
const r140/220 (seed2024/4), deficit r130/150.

| arm | selected r | far c03 | far min | mid c03 | mid mean | far range 200–300 | verdict |
|---|---:|---|---|---|---:|---:|---|
| const / 2024 (base→D3b) | 250→180 | 1.000→.938 | .303→.260 | .667→.667 | .321→.355 | .313→.125 | partial→partial |
| const / 4 | 290→250 | .938→1.000 | .243→.315 | .667→.667 | .292→.318 | .813→.875 | partial→partial |
| deficit / 2024 | 170→160 | .813→.813 | .209→.219 | .733→.667 | .388→.346 | .063→.000 | full-success→partial |
| deficit / 4 | 240→180 | 1.000→1.000 | .300→.302 | .667→.667 | .310→.350 | .188→.125 | partial→partial |

Mechanical gate: **4/4 prefix PASS**, post-onset effect change YES (max |Δ| .515/.264/.308/.305).
Scientific outcome:

- `const/2024`: stability clearly better (far range −60%, mid mean +.034), but far min falls
  14.5% relative — outside the pre-registered 10% tolerance.
- `const/4`: selected far improves, but far range gets worse (.813→.875); no mid c03 gain.
- `deficit/2024`: far range becomes 0, but mid c03 .733→.667, mid mean −.041, full-success→partial.
- `deficit/4`: the only clean positive — far unchanged, far range −33%, mid mean +.039 — but
  still only partial (mid c03 .667) and one seed.
- **0/4 delayed runs are full-success**; delayed schedule never raises mid c03; whole-window
  37-frame coverage does not improve: .865→.838, .838→.865, .811→.784, .865→.865.

**Handling of the usefulness rule.** The pre-registered rule required far feasibility, ≤10%
relative far c03/min loss, and either far-range −25% or mid c03 +.03; it omitted a
"mid must not regress" clause. Literally it passes both `deficit` seeds (because of far-range
reduction), but `deficit/2024` loses the only full-success and is not a useful result. Record
this as a rule gap; do not use the literal loophole to adopt delayed cosine.

**D3b decision:** delayed schedule is **not adopted**; D3 is closed with constant lr.

## 4. Whole-window snapshot (descriptive)

The stage primary endpoints were band-based. For the reorientation requested on 2026-12-28,
the following descriptive whole-window numbers are derived from the selected per-frame rows
(all 37 frames; not a pre-registered primary endpoint):

| D3a selected candidate | selected r | whole-window c03 | whole mean suppression | far c03 | mid c03 | near c03 |
|---|---:|---:|---:|---:|---:|---:|
| `const/seed2024` | 250 | **.865 (32/37)** | .422 | 1.000 | .667 | 1.000 |
| `const/seed4` | 290 | .838 (31/37) | .399 | .938 | .667 | 1.000 |
| `deficit/seed2024` | 170 | .811 (30/37) | .425 | .813 | .733 | 1.000 |
| `deficit/seed4` | 240 | **.865 (32/37)** | .415 | 1.000 | .667 | 1.000 |

Readout:

- Whole-window coverage@0.3 plateaus at 0.865 (32/37) across the available candidates; no D3
  objective/schedule beats the constant-lr controls on it.
- The old mid-first rule promoted `deficit/seed2024` (only full-success) even though its
  whole-window coverage is only .811. Under an overall-first readout, `const/seed2024` and
  `deficit/seed4` tie at .865; `const` has the higher two-seed whole-window mean
  (const .852 vs deficit .838). The base choice should therefore be re-evaluated.
- Even the best candidates have 5–7 of 37 frames below .3 and min suppression .001–.060; a
  future overall metric should include a worst-frame/mean companion, not coverage alone.

## 5. Closed / negative results (do not repeat)

- Cosine decay from round 1: kills the onset.
- Coverage-weighted objective (`deficit`): mid mean shifts but no clean cross-seed gain; at
  seed2024 it costs far; D3b delayed does not fix that.
- Distance-dependent target: negative (no mid gain; seed4 far fail).
- Frame equalisation off: fails both seeds; keep equalisation ON.
- Far-only phase (B2): collapses; all-frame from round 1 is the base.
- Flat 2× depth criterion: retired (report-only); current far effects are coverage@0.3 with
  mean suppression ~.4, not a flat 2×.
- Seed search: no magic seed; strict far reachability sparse; optimization fragility parked.

## 6. Open items and artifacts

- **Not yet run:** independent validation seeds 9–12; D2; D4; P0; P1; cross-model transfer.
- **Raw data on server:**
  - `results/temporal/scale_multiplex/D3a_strict/` (9 effect.csv incl. repeat; local copy synced
    under the same repo path)
  - `results/temporal/scale_multiplex/D3b_strict/` (4 runs, raw remains on server)
- **Analysis archives:**
  - `results/temporal/scale_multiplex/D3_analysis/20261227-143307/`
  - `results/temporal/scale_multiplex/D3b_analysis/20261228-141121/`
- **Code:** `src/opt_video_case_video.py` = exact B1 old script; `src/opt_video_case_d3.py` =
  strict-capable D3 fork with optional `delayed_cosine`; `src/config/temporal/deeppruner.py`
  has the corresponding default-off keys.
- **Harnesses:** `launch_d3a_strict_3gpu.sh` + `d3a_control_gate.py`,
  `launch_d3b_strict_3gpu.sh` + `d3b_analyze.py`.
- **Optimization fragility (parked):** revisit after the patch scheme is fixed;
  `optimization_fragility_backlog.md`.

## 7. Reorientation and next decision

The user direction of 2026-12-28 is: **first see what overall effect the pipeline can obtain;
then tune distance-specific performance.** Accordingly:

1. **Close the mid-first D3 loop.** No further D3 objective/schedule screens.
2. **Define the overall readout before the next stage.** Proposed: whole-window coverage@0.3
   as primary, whole-window mean suppression + worst-frame companion, with far/mid/near
   coverage and per-distance profiles as secondary reporting (not gating).
3. **D2 is still the next stage** (not skipped), but the old "start from the D3 winner" entry
   rule no longer applies cleanly: no D3 recipe was adopted. Re-rank the base by the overall
   readout (`const` constant-lr has a slight two-seed edge; `deficit` constant-lr is the old
   mid-first provisional) and pre-register D2's A/B/C arms once the base is fixed.
4. Do not start P0/physical until D4; do not present D3a/D3b dev-seed results as graded claims
   until independent validation seeds 9–12 are run.

No new experiments have been launched from this review; this document records the closed D3
state and the reoriented entry point for the next decision.

**Update (2026-12-28, D2 design handoff and v0.1 plan).** The user rejected both the old multiscale
mixture direction and the coding assistant's earlier reformulations, and initially asked for an
independent design agent; the D2 background, evidence, user direction, constraints and open
questions are collected in [`D2_design_brief_20261228.md`](../d2/D2_design_brief_20261228.md).
After further analysis, the user approved a **D2 v0.1 initial implementation draft**
(scale-inherited refinement, anchored on `const/seed2024` r250; G0/G1/G2; D2-A → conditional D2-B;
overall-first with far guard; exact readback and rollback). It is now recorded in
[`D2_multiscale_decoupling.md`](../d2/D2_multiscale_decoupling.md); the old A/B/C plan is archived
in git history. D2 has not yet been implemented or launched; next step is preflight, then D2-A.

**Update (2026-12-29, D2 v0.2 three-stage mid-level plan).** Step 0 preflight/smoke and a 20-round
LR pilot (lr 0.01/0.02/0.05) were run. lr=0.01 showed a signal at r20 (all-37 coverage .892, mean
.461, holdout c03 .875, far guard passing at r20) but far guard failed transiently earlier; lr
.02/.05 were weaker. The user directed D2 away from low-level hyperparameter tuning toward the
big question of whether scale multiplex is reasonable/effective. D2 is now reorganized into
**three mid-level stages** in [`D2_multiscale_decoupling.md`](../d2/D2_multiscale_decoupling.md):
Stage 1 existence/mechanism feasibility probes → Stage 2 mid-level design comparison → Stage 3
stable training/rollback/generalization. The v0.1 D2-A/D2-B training protocol is superseded;
stage settings remain to be discussed before formal launch.

**Update (2026-12-29, D2 Stage 1 protocol approved).** The user approved the Stage 1
existence/mechanism approach before implementation. It is recorded in
[`03a_protocol.md`](../d2/stage1/03a_protocol.md): known-effective detail graft (EQDP/FULL1
→ B0 under exact inheritance); scale/visibility scan across G1/G2 (and G0 control) with a small
amplitude ladder; inheritance/constraint attribution controls; and a lightweight anchor-sensitivity
control. Stage 1 uses forward-only probes and no sustained training. Exact implementation
settings remain to be frozen; no Stage 1 probe has run yet.

**Update (2026-12-29, Stage 1 Step 0 + Probe A settings frozen / implemented).** The minimal
first packet was frozen in [`03b_step0_probe_a_settings.md`](../d2/stage1/03b_step0_probe_a_settings.md): Step 0
reference/parity (B0, pilot r20, D0 EQDP/FULL1 full + envelope, resampled source + target G0
envelope) and Probe A graft (G1-only/G1+G2 at scales {.25,.50,1.00}, matched random controls).
Implementation found D0 sources use 32×36 units (N=5) while B0 uses 32×45 (N=4); a horizontal
bilinear 32×36→32×45 bridge is recorded and gated by Step 0 parity/bridge checks. Forward-only
boards/analysis/runner/launcher are implemented and local NumPy self-tests pass; no Stage 1
server run has completed. Next: run Step 0, require `PARITY: PASS`, then Probe A.

**Update (2026-12-29, first Step 0 run / rendering alignment — diagnosis superseded by the next update).** The first Step 0 server run
completed all 10 reference boards: B0 parity and both geometry bridges passed; pilot/D0 coverage
parity failed while GT/`u_px` matched the archive. The cause was CPU vs GPU board rendering in
the probe vs the D2 trainer. The runner now moves boards to GPU before scoring; D0 archived
coverage is report-only (D0 was CPU-rendered), B0/pilot parity + D0 means + bridge remain gates;
Probe A conditions/thresholds unchanged. Step 0 rerun pending; Probe A not yet run.

**Update (2026-12-29, second Step 0 run / stochastic victim).** The second Step 0 run (GPU board
rendering) reproduced the first run's metrics exactly, disproving the CPU/GPU diagnosis. The
real cause is that DeepPruner's PatchMatch sampler uses `torch.rand`/`.uniform_` in eval mode;
archived D2/D0 values are single RNG realizations. Stage 1 now uses fixed seeds
`(0,1,2,3,4)` with common random numbers and seed-averaged metrics, saving per-seed columns and
`seed_summary.csv`; B0 seed-0 parity, D0 mean sanity and the geometry bridge are gates, while
pilot/D0 coverage are report-only. Probe A thresholds remain unchanged pending Step 0 noise
inspection; Step 0 rerun pending; Probe A not yet run. (Superseded by the following updates.)

**Update (2026-12-29, five-seed Step 0 PASS).** The fixed-seed Step 0 run passed all gates
(`PARITY: PASS`, 430 s): B0 seed-0 parity exact, D0 means within .005, bridge EQDP .867 vs .133
and FULL1 1.000 vs .533. B0 seed noise: train far c03 [.917,1.000], train mid mean [.333,.345],
failing-frame std .003–.008. Pilot archived r20 is report-only (seed-avg all c03 .865 vs .892;
holdout .75 vs .875). Mid thresholds (+.02 mean, +.10 failing frame) remain above B0 seed noise;
far verdicts are read with seed range. Probe A (19 conditions, same-run B0 and matched random
controls) is next; no Probe A result exists yet. (Superseded by the next update.)

**Update (2026-12-29, Probe A result).** Probe A completed all 19 conditions (`TECHNICAL: PASS`)
and is negative for the tested graft/random design space: `positive_raw=0`,
`specific_positive=0`. Far leakage occurred in every graft condition; FULL1 s=.25 G1/G1+G2
passed the coarse far guard but lost far frame 270 and failed far-clean; EQDP s=.25 lost frames
270/271. Seed-paired far mean fell in every seed. Best graft mid-mean gain was +.009 (FULL1
G1+G2 s=.25); best failing-frame gain +.10/+.13 came with overall c03 loss. G1+G2 showed no
consistent benefit; random controls were worse on mid mean. The Step 0 pilot r20 G1 reference
still meets the far-clean/mid-effective screen, and the **G2-only (1-px) scale was never
tested**; a focused G2-only Probe B (source graft + matched random + structured G2 patterns) is
the proposed next step, with settings to freeze before running.

**Update (2026-12-29, G2-only Probe B implemented/frozen).** A focused G2-only Probe B is now
frozen in [`03c_probe_b_g2_settings.md`](../d2/stage1/03c_probe_b_g2_settings.md):
19 conditions = B0 + EQDP/FULL1 G2-only source graft + matched random G2 controls + checkerboard
and horizontal-stripe G2 patterns at scales {.25,.50,1.00}; exact G0/G1 readback and 5-seed
CRN; same screening gates. Runner supports `--step probe_b_g2` and launcher supports
`STEP=probe_b_g2`; board self-test covers G2-only and structured patterns. Probe B has not run
yet; next is to run it and analyze. (Superseded by the next update.)

**Update (2026-12-29, Probe B result).** Probe B completed all 19 conditions in 1210.4 s
(`TECHNICAL: PASS`) with **no frozen positive** (`positive_raw=0`, `specific_positive=0`). It is
mixed/near-positive: `FULL1` G2-only s=.50/1.00 is far-clean and overall-ok, mid mean gain
+.0267/+.0325 (all five seeds ≥ .02), failing-frame max +.0730/+.0926 just below the
pre-registered +.10; FULL1 random G2 controls and HSTRIPE leak far at frames 270/271 and have
near-zero/negative mid mean (random) or far-guard failure (HSTRIPE s=1.00); CHECKER is far-safe
at every scale but mid gain is only +.0183 at s=1.00; EQDP G2 is weaker and leaks above s=.25.
Far preservation is average-level: B0 itself loses frame 270 in seed 2, and FULL1 G2 s=.50/1.00
additionally lose it in seed 4 (far c03 .917, overall .862 there); far mean is unchanged at
s=.50 and slightly lower in every seed at s=1.00. Candidate mid coverage stays .727 and no
failing frame crosses .3; the two s=1.00 random controls drop mid c03 to .636, while candidate
overall/holdout coverage is unchanged. G2-only is therefore
pattern/direction-dependent rather than uniformly far-invisible, and Stage 1 remains unresolved.
A fresh-victim-seed confirmation (seeds 5–9) of FULL1 G2 s=.50/1.00 and controls was proposed
before Stage 2 and is now frozen in 03d (see the next update); thresholds unchanged, no
sustained training. Full table and reading:
[`03c_probe_b_g2_settings.md`](../d2/stage1/03c_probe_b_g2_settings.md) §5.1.

**Update (2026-12-29, Probe B confirmation frozen/implemented).** The fresh-victim-seed
confirmation is now frozen in
[`03d_probe_b_confirm_settings.md`](../d2/stage1/03d_probe_b_confirm_settings.md) and
implemented, ready to run. It is a pre-registered 10-condition Probe B subset — B0; FULL1 G2
graft and matched random at s=.25/.50/1.00; CHECKER s=1.00; HSTRIPE s=.50/1.00 — evaluated on
previously unused victim seeds 5–9 with identical boards and unchanged thresholds. The primary
readout is FULL1 G2 s=.50/1.00; EQDP G2 s=.25 is excluded. Confirmation requires `positive_raw=1`
and `specific_positive=1` on at least one primary candidate; a reproducible far-clean + mid
mean ≥ .02 partial signal still leads to the constraint/co-adaptation question (Probe C or
Stage 2), with no threshold lowering or seed rerolls. Runner/launcher support
`STEP=probe_b_confirm`; seeds 5–9 are isolated in `d2_stage1_steps.py`; local config and
analysis self-tests pass. The confirmation has not run yet. No training. (Superseded by the
next update.)

**Update (2026-12-29, Probe B confirmation result).** The 10-condition confirmation completed
(`TECHNICAL: PASS`, 1071.0 s); all 10 units are identical to Probe B (max absolute difference
0.0), so only victim seeds 5–9 changed. **No frozen positive** (`positive_raw=0`,
`specific_positive=0`). FULL1 G2 s=.50/1.00 are far-clean and overall-ok with mid mean gains
+.0286/+.0341 (all five seeds ≥ .02; all ten seeds pooled ≥ .02), but failing-frame maxima
+.0744/+.0800 remain below +.10 (pooled +.0737/+.0860; only 2/10 seeds cross +.10 on frame 300
for s=1.00). Random controls all fail the far guard (far c03 .8333; far min .288/.277/.260) and
have near-zero or negative mid mean. CHECKER remains far-safe (far c03 1.000, mid +.0180, max
failing +.0487); HSTRIPE s=1.00 again meets `mid_gain_ok` (+.0415, max failing +.1214) but
fails the far guard (far min .2298). B0 itself lost frame 270 on seeds 5–9 (far c03 .9167,
overall c03 .8621 vs .8966 in Probe B); primary far coverage is equal to or better than
same-seed B0, but s=.50 far mean is neutral and s=1.00 is lower in every seed; pooled over ten
seeds frame 270 sits on the .3 threshold (.3035 B0 vs .2994/.2904 candidates). Candidate mid
coverage stays .7273 and no failing frame crosses .3; candidate overall c03 .8621 and all-37 .8378
equal B0; holdout .75. This is the pre-registered **reproducible-partial branch**: no threshold
lowering or seed reroll; next is Probe C (inherited/free/flat-coarse attribution + minimal
stronger actual-far constraint) or a Stage 2 constrained/co-adapted design. No training.
Details: [`03d_probe_b_confirm_settings.md`](../d2/stage1/03d_probe_b_confirm_settings.md) §6.

**Update (2026-12-29, D2 v0.3 order + Probe B-amend frozen/implemented).** Per user direction,
the existence sequence is revised while keeping the current r250 base fixed: Step 0 → A → B →
B confirmation → **Probe B-amend** → Probe C → existence decision; base-round selection and
the former Probe D move to a **Stage 1.5 base-selection gate** after the existence discussion
and before design. Current existence results remain conditional on r250. Probe B-amend freezes
the G0 coarse grain (4x5 board px) and organizes 1-px detail inside it in six pre-registered
ways (checker, hstripe, vstripe, diag, mosaic2, random) at fixed pre-projection RMS
`g2_ref_std`, with G0 exact and G1 allowed to vary inside the grain. It includes B0, the six
G0MICRO organizations, and the exact Probe B FULL1 G2 s=1.00 reference (8 conditions, seeds
0–4); checker/hstripe are exact bridges to Probe B CHECKER/HSTRIPE s=1.00. It adds the
continuous `far_preserved` / `far_preserved_window` readout (guard + no far coverage loss +
far mean drop ≤ .005 + far min keeps at least half of B0's guard margin; window adds mid mean
≥ .02 and overall_ok). Settings: [`03e_probe_b_amend_settings.md`](../d2/stage1/03e_probe_b_amend_settings.md).
Runner/launcher support `probe_b_amend`; board/config/analysis self-tests pass; the run has
not started yet. No amplitude/base sweep, no training.

**Update (2026-12-30, Probe B-amend result).** Probe B-amend completed all 8 conditions in
349.9 s (`TECHNICAL: PASS`). B0 and the checker/hstripe/FULL1 bridge/reference conditions
reproduce Probe B exactly (unit max diff 0.0; all summary metrics equal), so the construction
and evaluation path are sound. **No G0MICRO organization reaches `far_preserved_window`**:
checker is far-preserved but mid mean +.0183; hstripe has `mid_gain_ok` (+.0392, max failing
+.1263) but fails far guard/overall; vstripe, diag, mosaic2 and random all fail far preservation
and have negative mid mean gains (−.160/−.014/−.066/−.098), with mid c03 dropping to
.364/.636/.636/.545 and holdout c03 to .50/.75/.625/.625. The FULL1 reference is the only
condition with window=1 (calibration; old `positive_raw=0` because failing max +.0926 < .10).
This is the all-fail/negative row of 03e §5: negative for the tested G0-grain microtexture
organization angle; no more G0 patterns, threshold change or seed reroll; next is Probe C
(inherited/free/flat-coarse attribution + minimal stronger actual-far/sampling-aware
constraint), with base selection still deferred to Stage 1.5 after the existence decision.
Details: [`03e_probe_b_amend_settings.md`](../d2/stage1/03e_probe_b_amend_settings.md) §6.

**Update (2026-12-30, Probe C frozen/implemented).** Probe C is now frozen in
[`03f_probe_c_settings.md`](../d2/stage1/03f_probe_c_settings.md) and implemented on the
fixed r250 base. It has 8 conditions: B0; exact Probe B bridges `INHERIT__FULL1_g2_s0.50` and
`INHERIT__HSTRIPE_g2_s1.00`; `FREE__FULL1_full_match` (full FULL1 G1+G2 detail, no parent-mean
preservation, tone-clipped only, matched to the inherited board's post-clip pixel detail RMS);
`FLAT__FULL1_g2_s0.50` (flat constant at the B0 unit mean + exact inherited detail);
`RANDOM__free_full_match` (fixed-seed matched free random detail); and
`FARCONS__FULL1_g2_s0.50` / `FARCONS__HSTRIPE_g2_s1.00`. The FARCONS operator uses actual
deployment homographies on training far frames 270–276 and 281–285, both stereo views,
`area_samples=4` footprints, and aligned 2x2 far-pixel blocks; the pre-registered constraint is
far-detail RMS <= 0.50 of the carrier inside the exact zero-G1/G0-mean subspace, applied by
closed-form ridge projection with no amplitude rescale. Runner/launcher support `probe_c`;
local board, operator, projection, bridge and config self-tests pass; the run has since
completed (next update).
Primary readout remains `far_preserved_window`; no tolerance/base sweep, threshold change or
seed reroll. Base selection stays deferred to Stage 1.5 after the existence decision.

**Update (2026-12-30, Probe C result + Stage 1 existence decision).** Probe C completed all 8
conditions in 345.9 s (`TECHNICAL: PASS`, seeds 0–4). B0 and both inherited carriers reproduce
Probe B exactly (unit max diff 0.0; all comparable metrics equal). The actual-far operator
covered 12 training far frames and both views with 34,788 rows; its effective rank 1152 equals
the 1152-dimensional parent-mean-free subspace, so exact far consistency would force zero
detail. Results: `INHERIT__FULL1_g2_s0.50` and `FARCONS__FULL1_g2_s0.50` both reach
`far_preserved_window=1` (far c03 1.000, far min .3052/.3079, mid mean gain +.0267/+.0242,
overall c03 .8966); FARCONS FULL1 retains .787 of detail RMS with far RMS ratio .500→.513.
`FREE__FULL1_full_match` fails far and has mid gain +.0043; `FLAT__FULL1_g2_s0.50` collapses
all bands (far c03 0, mid gain −.2582); `RANDOM__free_full_match` has mid gain −.0766.
`INHERIT__HSTRIPE_g2_s1.00` remains far-leaky (far min .2429, window=0); `FARCONS__HSTRIPE_g2_s1.00`
recovers the far guard (far min .2824, far mean Δ −.0024) and keeps mid gain +.0289 but misses
the full window (far c03 .917, far min < floor .2926, overall c03 .862 < B0 .897). Old
`positive_raw=0` everywhere; failing-frame max +.093 < .10. **Stage 1 existence decision:**
constrained existence/carrier signal on fixed r250 (sufficiently strong partial, not adoption
and not old `positive_raw`); attribution supports parent-mean inheritance and the B0 coarse
envelope; 0.50 tolerance is adequate for the near-positive, not sufficient for the full
HSTRIPE window. No threshold/tolerance/seed change. **Pre-review next: Stage 1.5 base-selection
gate** (candidate rounds, overfit/stability, carry-over of FULL1 s=.50 witness); no Stage 2
design or training yet. Details: [`03f_probe_c_settings.md`](../d2/stage1/03f_probe_c_settings.md) §6.

**Update (2026-12-30, existence reopened — Stage 1.5 on hold).** After reviewing the completed
Stage 1 from the standpoint of what scale multiplex actually claims, the Stage 1 result is
reclassified as a **static compatibility screen on fixed r250**, not a reliable existence
verdict. D0 already shows detail-only far = 0 and detail-only mid near zero; CAP81's coarse
envelope reaches mid .87 while EQDP/FULL1 mid requires the full coherent board (coarse-fine
interaction). The 2026-12-30 review therefore:

- reopens the existence question around **scale-channel separability, cross-talk, cross-source
  crossover/double dissociation, reconstruction and single-scale sufficiency**;
- puts **Stage 1.5 base selection on hold**; base/source/constraint/optimizer work is
  downstream of the core scale-channel test;
- starts **no new experiment implementation**; the next step is a frozen protocol for the core
  test.

Authoritative document:
[`../00_scale_channel_existence_review.md`](../00_scale_channel_existence_review.md). Updated
statuses: [`../README.md`](../README.md),
[`../d2/D2_multiscale_decoupling.md`](../d2/D2_multiscale_decoupling.md),
[`../decisions/P2_decision_tree.md`](../decisions/P2_decision_tree.md).
