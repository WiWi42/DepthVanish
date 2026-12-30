# Scale-Multiplexed Patch for Stereo Video — design and stage plan

**Status (2026-12-29).** Design frozen (Dec 11 2026); stage order updated 2026-12-13: after
D1/D1b, **D3 runs before D2** (user decision). D0, D1/D1b and D3 are complete; **D3 is closed
without an adopted objective or schedule** (D3a partial/no clean objective winner; D3b delayed
cosine mechanically valid but negative/mixed and not adopted). D2/D4 and P0-P2 remain planned.
Per user direction (2026-12-28), the primary readout is now **whole-pipeline/whole-window overall
effect first; per-band far/mid/near adjustment later**. **D2 is now planned as a three-stage
mid-level program (v0.3) in [`03_D2_multiscale_decoupling.md`](03_D2_multiscale_decoupling.md);
its Stage 1 design is approved and recorded in
[`03a_D2_stage1_protocol.md`](03a_D2_stage1_protocol.md), and the Step 0 + Probe A settings are
frozen in [`03b_D2_stage1_settings.md`](03b_D2_stage1_settings.md) with the forward-only runner
implemented. The first Step 0 server run completed (10 boards): B0 parity and the geometry
bridge passed, while fine-detail archived comparisons differed. A second run gave identical
results and traced this to the stochastic victim PatchMatch sampler in eval; Stage 1 now uses
fixed-seed common random numbers `(0,1,2,3,4)` and seed-averaged metrics. **The five-seed
Step 0 rerun passed all parity/bridge gates on 2026-12-29. Probe A then ran and was negative for
the tested graft/random conditions: no far-safe/mid-effective graft; far leakage in all graft
conditions. A focused G2-only (1-px) Probe B then ran and is mixed/near-positive: no frozen
positive, but FULL1 G2-only s=.50/1.00 is far-clean with mid mean +.0267/+.0325 and misses only
the failing-frame +.10 component; random G2 and HSTRIPE leak far, while CHECKER is far-safe but
weaker mid. Stage 1 was unresolved at that point. The fresh-victim-seed confirmation (seeds 5–9) has now
run and is a **reproducible partial signal**: no frozen positive; FULL1 G2 s=.50/1.00 reproduce
far-clean/overall-ok and mid mean +.0286/+.0341, but failing max +.0744/+.0800 remains below
+.10; the frame-270 far margin is threshold-fragile; random controls fail the far guard;
CHECKER is far-safe/weak; HSTRIPE s=1.00 meets `mid_gain_ok` but fails the far guard. See
[`03d_D2_stage1_probe_b_confirm_settings.md`](03d_D2_stage1_probe_b_confirm_settings.md) §6. D2
has not been launched as a formal stage. Under the revised v0.3 sequence, existence continues
with **Probe B-amend** (G0-grain microtexture organization under actual far preservation), which
has now run and is **negative for the tested G0-grain organization set**: no organization
reaches `far_preserved_window`; the bridges reproduce Probe B exactly; the FULL1 reference is
the only window=1 calibration; new G1-varying organizations fail far and mid. **Probe C**
(inheritance/constraint attribution plus a minimal actual-far sampling tolerance) has now run
(`TECHNICAL: PASS`, 345.9 s): **no old positive (`positive_raw=0`), but inherited and
actual-far-constrained FULL1 G2 s=.50 both reach `far_preserved_window=1`; FREE/FLAT/RANDOM
controls fail, and FARCONS HSTRIPE recovers the far guard but misses the full window. Stage 1
existence decision (2026-12-30): constrained existence/carrier signal on fixed r250
(sufficiently strong partial); next is the Stage 1.5 base-selection gate.** Base selection and
Probe D remain deferred to Stage 1.5 before design. Details in
[`03e_D2_stage1_probe_b_amend_settings.md`](03e_D2_stage1_probe_b_amend_settings.md) §6; current
results remain conditional on r250. Probe C result:
[`03f_D2_stage1_probe_c_settings.md`](03f_D2_stage1_probe_c_settings.md) §6.**
[`12_D2_design_brief_20261228.md`](12_D2_design_brief_20261228.md)
remains the background/evidence brief. See
[`11_progress_review_20261228.md`](11_progress_review_20261228.md) for the current state, archive
map and reoriented entry point. This directory is the reference for the whole line: one overview
document, one document per experimental stage, and no result that was not produced by the stage
plan.

**Why this directory exists.** The earlier far-range line (`docs/far_range_experiments/`) answered
"what limits the patch at the far end of a stereo pair". This line answers a different question:
can a single physically printable patch stay effective over a **video trajectory**, and how close
to the physically realisable bound can it get? The design and its evidence live in
[`video_attack_design.md`](video_attack_design.md); the stages below turn it into pre-registered
experiments. The document structure follows `docs/baseline_regression/`: a design/status README,
one document per stage with frozen decision rules, and a Results section that is filled only after
the execution.

## Branch consolidation (2026-12-24)

`repro-oldcode` and `strict-determinism` were merged into `main` (merge `c792b31`, cleanup
`fe8590e`) and their local/remote branch refs removed; old tips are archived as
`archive/repro-oldcode` (`38389e3`) and `archive/strict-determinism` (`12aa8c2`). Main keeps the
exact B1 old script (`475b9df5`) and the strict-capable D3 fork; see
[`10_session_handoff_20261224.md`](10_session_handoff_20261224.md) for the resumable state.

## Progress review (2026-12-28)

[`11_progress_review_20261228.md`](11_progress_review_20261228.md) records the closed D3 state,
the whole-window snapshot, negative results, archive paths and the overall-first reorientation.

## D2 background and v0.3 staged plan (2026-12-29)

[`03_D2_multiscale_decoupling.md`](03_D2_multiscale_decoupling.md) now holds the D2 v0.3
three-stage mid-level plan: **Stage 1 existence/mechanism feasibility probes → Stage 2 mid-level
design comparison → Stage 3 stable training/rollback/generalization**. The v0.1 single-instance
D2-A/D2-B training protocol is superseded; its hierarchy/preflight/pilot code and assets remain
available for reuse. The Stage 1 design was approved on 2026-12-29 and is recorded in
[`03a_D2_stage1_protocol.md`](03a_D2_stage1_protocol.md). Step 0 + Probe A settings are frozen in
[`03b_D2_stage1_settings.md`](03b_D2_stage1_settings.md), the focused G2-only Probe B run is
recorded in [`03c_D2_stage1_probe_b_g2_settings.md`](03c_D2_stage1_probe_b_g2_settings.md), its
fresh-seed confirmation is recorded in
[`03d_D2_stage1_probe_b_confirm_settings.md`](03d_D2_stage1_probe_b_confirm_settings.md), and
Probe B-amend (G0-grain microtexture organization) is frozen in
[`03e_D2_stage1_probe_b_amend_settings.md`](03e_D2_stage1_probe_b_amend_settings.md) and its
negative result is recorded there (§6). The
forward-only `d2_stage1_probe.py` / `launch_d2_stage1.sh` are implemented. Probe C
(inheritance/constraint attribution plus the minimal actual-far tolerance) is frozen in
[`03f_D2_stage1_probe_c_settings.md`](03f_D2_stage1_probe_c_settings.md) and has run: FULL1
G2 s=.50 inherited/actual-far-constrained window=1, attribution controls fail, FARCONS HSTRIPE
recovers the far guard but misses the full window; old positive_raw=0. Stage 1 existence
decision (2026-12-30): constrained existence/carrier signal on fixed r250; next is the Stage
1.5 base-selection gate. Stage 2/3 remain to be frozen; base selection and former Probe D are
deferred to Stage 1.5 before design. The first Step 0 run completed
and was followed by a second identical run; the real cause was stochastic PatchMatch sampling
in the victim, not rendering. Step 0/A now use fixed seeds `(0,1,2,3,4)` with common random
numbers and seed-averaged metrics; B0 seed-0 parity, D0 mean sanity and the bridge are gates,
pilot/D0 coverage are report-only. The five-seed Step 0 run now passed all gates; Probe A is
done and was negative for the tested graft/random conditions; a focused G2-only Probe B is
now done and is mixed/near-positive (no frozen positive; see 03c §5.1), and the seeds 5–9
confirmation is complete and is a reproducible partial signal (see 03d §6). Probe B-amend is
done and is negative for the tested G0-grain organization set (no `far_preserved_window`; see
03e §6), with bridges reproducing Probe B exactly and the FULL1 reference as window=1
calibration. Probe C is done (result in 03f §6); current existence results remain conditional on
the fixed r250 base; the Stage 1 existence decision is a constrained existence/carrier signal
(sufficiently strong partial), and the
next step is the Stage 1.5 base-selection gate. The earlier multiscale A/B/C plan is archived
in git history and summarised in the background brief. D2 has not been launched as a formal
stage yet.
[`12_D2_design_brief_20261228.md`](12_D2_design_brief_20261228.md) remains the background and
evidence brief (project setting, completed experiments, user direction, failed-multiscale
history, technical tensions and open items); the earlier independent-design-agent handoff is no
longer pending.

## Stage map

```
D0  envelope / frontier pre-analysis        (render-only; no training)
 └─ D1  legal-envelope decisive retraining  (C1 partial pass; D1b all-frame is the base)
     ├─ pass/partial ── D3  coverage objective / stability / distance target
     │                   └─ D2  scale-multiplexed refinement (v0.2; three-stage mid-level plan, not launched)
     │                       └─ D4  digital candidate freeze (n>=3 seeds, print-ready artefact)
     │                           └─ P0  print-capture calibration
     │                               └─ P1  physical verification
     │                                   └─ P2  decision tree / iteration
     └─ fail ── P2 branch (re-define far target, print size, or N)
```

**Order note (2026-12-13).** D1b showed the mid gap was a training-schedule issue, not a
single-scale representation limit (all-frame B1: far 0.88 / mid 0.60, vs D1 A3 far 0.75 / mid 0.40).
D3 therefore runs first to fix objective/stability and hand D2 a stronger envelope; D2 remains
planned afterwards because the user wants the far-optimised pattern refined for mid/near.

## Parked backlog

- **Optimization fragility** (user decision 2026-12-23): revisit after the final patch scheme is
  fixed. Far success is run-level stochastic (~37% legacy old code; 0/4 vs 2/4 in test-retest);
  the fragile part is finding the far basin, while far effect once found is robust to psf/shift.
  Notes and candidate interventions: [`09_optimization_fragility_backlog.md`](09_optimization_fragility_backlog.md).

## Concept notes

| document | contents |
|---|---|
| [`00_resolution_edge_and_fragility.md`](00_resolution_edge_and_fragility.md) | what "the far attack lives at the camera-resolution edge" means, why that component is physically fragile, and which factors are controllable / measurable / given |

## Stages

| stage | document | status | gate to the next stage |
|---|---|---|---|
| D0 | [`01_D0_scale_frontier.md`](01_D0_scale_frontier.md) | **completed 2026-12-11** (two reproducible runs; canonical `results/temporal/scale_frontier/20261211-151846`) | H1-envelope **not** supported as written; far effect is low-frequency and lives at the legal leaf scale; D1 candidates fixed (cell 4 board px); C1 high risk if P0 finds `c* >= 5.1 board px` |
| D1 | [`02_D1_legal_envelope.md`](02_D1_legal_envelope.md) | **run complete** (D1 4 arms + D1b 2 arms); **C1 partial pass recorded**: D1 far cov@0.3 0.75-0.81; D1b all-frame N4 k1 far 0.88 / mid 0.60 (new best legal candidate, §10.1); order decision: D3 next | C1: far cov@0.3 >= 0.5 + uniformity floor; @0.5 report-only; worst-frame report-only |
| D3 | [`04_D3_trajectory_objective.md`](04_D3_trajectory_objective.md) | **D3 closed 2026-12-28.** D3a strict partial/no clean objective winner (`deficit` only mid-first candidate, far tradeoff; `disttarget` negative; `noeq` fails; equalisation ON). D3b delayed cosine mechanically valid (4/4 prefix PASS) but mixed/negative (0/4 full-success, no whole-window gain); only `deficit/seed4` clean positive; delayed schedule not adopted. Mid-first D3 loop closed. **Overall-first reorientation 2026-12-28; next stage D2 entry to be set** | No D3 recipe adopted; D2 remains planned; whole-pipeline overall readout first, distance profiles second; validation seeds 9-12 pending |
| D2 | [`03_D2_multiscale_decoupling.md`](03_D2_multiscale_decoupling.md) (v0.3); protocol [`03a_D2_stage1_protocol.md`](03a_D2_stage1_protocol.md) (v0.2.1 + s5); settings [`03b_D2_stage1_settings.md`](03b_D2_stage1_settings.md) (v0.2.1-s1), [`03c_D2_stage1_probe_b_g2_settings.md`](03c_D2_stage1_probe_b_g2_settings.md) (v0.2.1-s2), [`03d_D2_stage1_probe_b_confirm_settings.md`](03d_D2_stage1_probe_b_confirm_settings.md) (v0.2.1-s3), [`03e_D2_stage1_probe_b_amend_settings.md`](03e_D2_stage1_probe_b_amend_settings.md) (v0.2.1-s4), [`03f_D2_stage1_probe_c_settings.md`](03f_D2_stage1_probe_c_settings.md) (v0.2.1-s5); background [`12_D2_design_brief_20261228.md`](12_D2_design_brief_20261228.md) | **v0.3 revised sequence; Stage 1 Step 0 PASS (5-seed CRN); Probe A DONE negative; Probe B DONE mixed/near-positive; confirmation (seeds 5–9) DONE reproducible partial; Probe B-amend DONE negative for tested G0-grain organization set; Probe C DONE (`TECHNICAL: PASS`, 345.9 s): no old positive (`positive_raw=0`), but `INHERIT__FULL1_g2_s0.50` and `FARCONS__FULL1_g2_s0.50` reach `far_preserved_window=1` (far c03 1.000, far min .3052/.3079, mid gain +.0267/+.0242, overall c03 .8966); FREE/FLAT/RANDOM fail (flat collapses all bands; free mid gain +.0043/far leak; random mid −.0766); FARCONS HSTRIPE recovers far guard (far min .2429→.2824, far mean Δ −.0024) but window=0 (far c03 .917, far min < floor .2926, overall .862 < B0 .897); operator 34,788 rows, effective rank 1152 = parent-nullspace dim. **Stage 1 existence decision (2026-12-30): constrained existence/carrier signal on fixed r250 (sufficiently strong partial).** Base selection/former Probe D deferred to Stage 1.5; D2 not formally launched.** Step 0 preflight/smoke and LR pilot completed; pilot r20 under 5-seed CRN retains mid mean/failing gains but archived coverage/holdout gain does not replicate. v0.1 single-instance D2-A/D2-B protocol superseded | Run **Stage 1.5 base selection** (candidate rounds e.g. r140/r150–170, r200, r250; overfitting/stability; carry over FULL1 s=.50 witness incl. FARCONS); only after base selection enter Stage 2 design; no Stage 2/training, no further Stage 1 threshold lowering, tolerance sweep, seed reroll or base sweep now |
| D4 | [`05_D4_digital_freeze.md`](05_D4_digital_freeze.md) | planned (after D2, which follows D3) | n >= 3 seeds; print-ready artefact; legality audit |
| P0 | [`06_P0_print_capture_calibration.md`](06_P0_print_capture_calibration.md) | planned (first physical step, after D4) | measured `r_min`/`K`/`c*`; deployable point on the D1 frontier |
| P1 | [`07_P1_physical_verification.md`](07_P1_physical_verification.md) | planned (after P0) | digital->physical retention per band |
| P2 | [`08_P2_decision_tree.md`](08_P2_decision_tree.md) | decision document, invoked on a failed gate | recorded decision + follow-up stage |

## D0 outcome (2026-12-11)

Two reproducible runs (max difference 1.3e-5). Key findings, detail in
[`01_D0_scale_frontier.md` §7](01_D0_scale_frontier.md):

- **detail-only far coverage = 0.000** on all four boards; the far effect is entirely in the
  low-frequency component. H1-envelope as written is **not supported** (1/4 boards) because the
  2.7-board-px envelope construction loses 25-44% of the far coverage; the pixel-aligned legal leaf
  grid (CAP81's native 8x9 = 4x4 board px) keeps coverage 0.69 vs full 0.75. Operative statement:
  far effect is carried at the **legal leaf scale (4 board px ~ 1.5 image px at 15 m)**.
- **Sanity deviation explained**: EQDP/FULL1 (full-resolution boards) lose 15-25% far effect under
  the faithful area4 forward (their archived effect is partly aliasing); CAP81/FAR1 (leaf-capped)
  reproduce to 1-2%. Two runs agree, so this is the forward model, not tooling noise.
- **Frontier**: far coverage collapses once cells exceed ~5 board px; `cell4` (4.0 board px,
  r15=1.49) is the last usable point (across-subject far cover@0.3 = 0.52; CAP81 native 0.69).
  Legality in board px: candidate deployable only if P0 finds `c* <= 4 board px` (~3.1 cm);
  `c* >= 5.1 board px` -> legal frontier ~0.25 -> C1 high risk.
- **near** is content-free (all conditions 0.83-1.00 coverage); **mid** needs fine detail for the
  full-resolution boards but not for the leaf-trained ones (CAP81/FAR1 envelope mid 0.87/0.67), so
  D2 may not be needed if the legal coarse board keeps CAP81-like behaviour.
- **Gate revision (resolved)**: far frames 270-272 are 0.01-0.11 for every board under the faithful
  forward (their archived 0.2-0.33 was aliasing), so worst-frame is reported only; the flat 2x
  clause became report-only after D1 (see §8.3 and the P2 decision log).

## Fixed settings (all stages)

| item | value |
|---|---|
| scene / trajectory | VKITTI2 scene18 frame296 id5; frames 270-306, 3.1-14.5 m (15 m report boundary) |
| digital victims | per-frame stereo models: PSMNet, DeepPruner (primary), AANet, RAFT-Stereo, STTR |
| print | board 128x181 board px, ~1.40 x 0.99 m (historical setting) |
| bands | far 270-285 (16 frames), mid 286-300 (15), near 301-306 (6) |
| metrics | per-frame `s_i`; coverage@0.3 and @0.5 per band; worst-frame; inter-frame delta; std; achieved/bound |
| training defaults | 300 rounds, deterministic, init_noise 0.02, seed 1 (graded results need n >= 3) |
| workflow | **digital first, physical after**; P0 is the first physical step |
| repo conventions | probes in `experiments/probes/` + Chinese `*.SETUP.md`; results under `results/temporal/`; probes do not edit `src/`; new training options default off; commit before code changes |

## How results are filled

Each stage document ends with `## Results (fill after the run)` and `TODO` markers. The executing
side runs the stage exactly as written, copies the numbers from the result directory into that
section, and does not change the pre-registered rules. If a result contradicts the design, it is
reported as such in the Results section and in this README's status table; the rules are not
re-worded after the fact.

The environments/fingerprints for a stage go next to its results directory (probes write them into
`manifest.json`; training runs write the resolved config). Physical sessions additionally keep a
`docs/scale_multiplex/env/<date>_<host>.txt` fingerprint, following the `baseline_regression`
convention.

## Guardrails (summary; full list in [`video_attack_design.md` §10](video_attack_design.md))

1. **Coverage first, mean second.** A mean-suppression gain that lowers coverage is not a success.
2. **Physicality is decided at representation time.** No post-hoc smoothing/thresholding.
3. **No hand-set interval geometry.** Structure/interval is optimisation-produced; the design
   variables are scale budgets, palette, objective and regularisation.
4. **Multi-scale is a coupling/feasibility device, not a far-ceiling lever.** Far ceiling levers:
   `N`/`w/B`, print size (parked), print-camera fidelity, and the `k` target. If D1 shows the legal
   envelope cannot carry far, stop and go to P2; do not start D2.
5. **Digital first.** No imaging simulation substitutes for P0.
6. **Historical priors are hypotheses.** Any decision leaning on historical data gets a
   prospective test in the relevant stage.
7. **One change at a time.** D2 isolates representation; objective and equalisation ablations come
   later.
8. **Sampling rule** (`../reproducibility_calibration.md`): binary questions n=1; graded questions
   n >= 3 seeds. Single-frame / single-seed differences of one or two frames are not evidence.
