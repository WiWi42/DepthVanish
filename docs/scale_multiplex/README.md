# Scale-multiplexed patch for stereo video — active programme map

**Status (2026-12-31).** **High-legibility target clarified; route analysis recorded; Stage 1.5
on hold.** D0, D1/D1b and D3 are complete. D2 Stage 1 ran its pre-registered static-screen probes
(Step 0, A, B, confirmation, B-amend, C) and produced a constrained static signal on fixed r250,
but that is **not** a reliable existence verdict for scale multiplex. The current gate is the
revised existence review in [`00_scale_channel_existence_review.md`](00_scale_channel_existence_review.md):
**Gate A** asks whether the H-like success is genuinely scale-compositional (forward-only on
existing H/P/B0/B1 assets), and **Gate B** asks whether it can be realized as a distance-robust,
DepthVanish-prior-compatible texture. The user's 2026-12-31 clarification makes **high
legibility** (clear, clustered, high-contrast visible纹路; r100-style near-binary, not strict
K=2) a **primary target**, not only a downstream Gate B prior; H/CAP81/B1 are not legibility
witnesses. The three-route analysis and open settings are in
[`foundations/legibility_and_route_analysis.md`](foundations/legibility_and_route_analysis.md).
It stays within the current **32×45/N=4 scale-multiplex line**: `bandwidth` r100 is a visual
reference only, not an anchor source or a geometry switch. **Protocol v1 freezes the default
settings** (including a bounded naive sensitivity scan after the default run); **Stage 0 is
complete (negative K-tone result; S6 skipped); the Route 1b default packet is complete and
negative for high legibility; the naive scan was aborted/incomplete**. The Route 1b line
(algebraic G0/G1 block-mean readback + far hinge + clarity) is **closed and superseded**: it is
not a test of camera far-observation consistency. The **active scale-multiplex route** is the
observation-consistency route in [`redesign/README.md`](redesign/README.md)
([route design](redesign/observation_consistency_design.md)). The user confirmed the design on
2026-12-31: the constraint is the camera-sampled far image only; the coarse grid is derived
from the far reference (15 m → 8×9 grid, 4×5 design-px cells); the primary anchor is B0 r250
plus the rule-based early far-preserving anchor (provisional r210) and the user-requested
**r140 onset/trade-off anchor**; the full 32×45 unit is the fine variable; exact/tolerance
follows the Stage A rank audit. **Stage A is implemented (CPU core + server runner +
self-tests); the local anchor audit is done and the full server operator/victim run is
pending**; Stage B/C are gated plans
([Stage A](redesign/stage_a/protocol.md), [Stage B](redesign/stage_b/protocol.md),
[Stage C](redesign/stage_c/protocol.md), [implementation record](redesign/stage_a/implementation.md)).
No base selection, training or Stage 2 design should start before Stage A passes.
Separately,
a bounded **old-logic** probe
([`d2/oldlogic_coarse_anchored_refinement.md`](d2/oldlogic_coarse_anchored_refinement.md)) is
complete: its far-hinge arm H is a **positive old-logic signal** (r060 selected; mid mean +.142,
far preserved), while parent-only P is negative (far leak). This is a single-base
digital feasibility signal, not adoption and not physical/distance-robustness evidence. The
old-logic branch is **completed and archived** at user direction; no immediate follow-up is
planned; H/P/B0 are reused only as forward-only stimuli in Gate A.

---

## Read this first

1. [`00_scale_channel_existence_review.md`](00_scale_channel_existence_review.md) — the two-gate
   verification logic (Gate A mechanism, Gate B distance-robust realization), built from H/P,
   D0/D1 and the clarified physical-deployment definition.
2. [`foundations/legibility_and_route_analysis.md`](foundations/legibility_and_route_analysis.md)
   — the clarified high-legibility target, the three candidate routes (optimization-only,
   far-anchor + clarity rebuild, clarity-constrained envelope) within the current line.
3. [`d2/legibility_stage0_route1_protocol.md`](d2/legibility_stage0_route1_protocol.md) — protocol
   v1: Stage 0 audit + default Route 1b + bounded naive sensitivity scan (archived; default
   negative, scan aborted); Stage 0 result:
   [`d2/legibility_stage0_result.md`](d2/legibility_stage0_result.md) (no clear K-tone candidate;
   S6 skipped); Route 1b/scan exact settings:
   [`d2/legibility_route1b_settings.md`](d2/legibility_route1b_settings.md) (archived).
4. [`d2/legibility_route1b_result.md`](d2/legibility_route1b_result.md) — default packet
   result/postmortem; [`redesign/README.md`](redesign/README.md) — **active observation-consistency
   route**: confirmed decisions, derived 8×9 coarse grid, anchor policy and three-stage archive
   ([Stage A](redesign/stage_a/protocol.md), [Stage B](redesign/stage_b/protocol.md),
   [Stage C](redesign/stage_c/protocol.md)).
5. [`foundations/video_attack_design.md`](foundations/video_attack_design.md) — the design
   problem and hypotheses this programme exists to test.
6. [`foundations/resolution_edge_and_fragility.md`](foundations/resolution_edge_and_fragility.md)
   — why distance-dependent spatial scale matters and why far is fragile.
7. [`foundations/distance_robustness_and_depthvanish_priors.md`](foundations/distance_robustness_and_depthvanish_priors.md)
   — what "physical deployment" means here (distance robustness) and the DepthVanish
   black/white, sparse, high-distinguishability design priors.
8. Historical evidence: [`history/D0_scale_frontier.md`](history/D0_scale_frontier.md),
   [`history/D1_legal_envelope.md`](history/D1_legal_envelope.md),
   [`history/D3_trajectory_objective.md`](history/D3_trajectory_objective.md).
9. D2 plan and completed Stage 1:
   [`d2/D2_multiscale_decoupling.md`](d2/D2_multiscale_decoupling.md),
   [`d2/D2_design_brief_20261228.md`](d2/D2_design_brief_20261228.md),
   [`d2/stage1/`](d2/stage1/).
10. Old-logic coarse-anchored G1 probe (completed/archived; H positive, P negative):
   [`d2/oldlogic_coarse_anchored_refinement.md`](d2/oldlogic_coarse_anchored_refinement.md).
11. Reviews/decisions: [`reviews/progress_review_20261228.md`](reviews/progress_review_20261228.md),
   [`decisions/P2_decision_tree.md`](decisions/P2_decision_tree.md).

---

## Directory map

| path | role |
|---|---|
| [`00_scale_channel_existence_review.md`](00_scale_channel_existence_review.md) | current two-gate existence logic (Gate A mechanism, Gate B distance-robust realization); supersedes using Stage 1 static screen as an existence verdict |
| [`foundations/`](foundations/) | physical/design foundations for this line (`video_attack_design.md`, `resolution_edge_and_fragility.md`, `distance_robustness_and_depthvanish_priors.md`, `legibility_and_route_analysis.md`) |
| [`foundations/legibility_and_route_analysis.md`](foundations/legibility_and_route_analysis.md) | high-legibility target, three-route comparison, and settings to discuss/freeze |
| [`history/`](history/) | completed earlier stages: `D0_scale_frontier.md`, `D1_legal_envelope.md`, `D3_trajectory_objective.md` |
| [`d2/`](d2/) | D2 plan (`D2_multiscale_decoupling.md`), background brief, and `stage1/` protocol/settings/results |
| [`d2/legibility_stage0_route1_protocol.md`](d2/legibility_stage0_route1_protocol.md) | protocol v1: Stage 0 audit + default Route 1b + naive sensitivity scan; frozen defaults; Stage 0 and Route 1b/scan implemented |
| [`d2/legibility_route1b_settings.md`](d2/legibility_route1b_settings.md) | exact per-arm Route 1b / S1–S10 settings, clarity formulas/calibration, effective budgets, visual gate and server workflow |
| [`d2/legibility_stage0_result.md`](d2/legibility_stage0_result.md) | Stage 0 result: K-tone fail, no clear candidate, S6 skipped |
| [`next_stages/`](next_stages/) | planned `D4_digital_freeze.md`, `P0_print_capture_calibration.md`, `P1_physical_verification.md` |
| [`decisions/P2_decision_tree.md`](decisions/P2_decision_tree.md) | P2 branches and append-only decision log |
| [`reviews/`](reviews/) | progress review, session handoff, parked optimization-fragility backlog |
| [`env/README.md`](env/README.md) | physical-session environment fingerprint convention |

---

## Stage map

```
D0  envelope / frontier pre-analysis        (render-only; complete)
 └─ D1/D1b  legal-envelope retraining       (complete; B1 all-frame reference)
     └─ D3  coverage objective / stability  (closed without a winner)
         └─ D2  scale-multiplexed refinement
             ├─ Stage 1  static compatibility screen (DONE; static screen only)
             ├─ old-logic coarse-anchored G1 probe (completed/archived: H positive, P negative)
             ├─ existence review v2: Gate A mechanism -> Gate B distance-robust realization  <-- CURRENT GATE
             ├─ high-legibility route analysis + protocol v1; Stage 0 done; Route 1b/scan implemented (not yet run)
             ├─ Stage 1.5  base selection (ON HOLD)
             ├─ Stage 2  mid-level design comparison (not started)
             └─ Stage 3  stable training/generalization (not started)
                 └─ D4 digital freeze -> P0 print-capture -> P1 physical verification
P2 decision tree is the branch/iteration document for failed gates.
```

Execution order is D0 → D1/D1b → D3 → D2; D3 ran before D2 because D1b showed the mid gap was
not proved to be a single-scale representation limit and the mid-first objective/schedule loop
needed to be settled first.

---

## Status at a glance

| item | status | authoritative document |
|---|---|---|
| D0 frontier | complete; far effect is low-frequency and lives at the legal leaf scale; detail-only far = 0; near content-free; mid board-dependent | [`history/D0_scale_frontier.md`](history/D0_scale_frontier.md) |
| D1/D1b | complete; legal coarse envelope carries far (B1 far .88 / mid .60 / near 1.00; CAP81 far .75 / mid .87); mid gap not proved a single-scale limit | [`history/D1_legal_envelope.md`](history/D1_legal_envelope.md) |
| D3 | closed; no objective/schedule winner; constant lr retained; whole-window plateau ~.865; validation seeds pending | [`history/D3_trajectory_objective.md`](history/D3_trajectory_objective.md) |
| D2 plan | v0.3 three-stage mid-level plan recorded; no sustained training launched | [`d2/D2_multiscale_decoupling.md`](d2/D2_multiscale_decoupling.md) |
| D2 Stage 1 | static-screen probes complete (`TECHNICAL: PASS`); no old `positive_raw`; inherited/FARCONS FULL1 G2 s=.50 reach `far_preserved_window=1` on r250; free/flat/random fail; FARCONS HSTRIPE far guard recovered but window=0 | [`d2/stage1/`](d2/stage1/), especially [`03f_probe_c_settings.md`](d2/stage1/03f_probe_c_settings.md) §6 |
| D2 old-logic probe | **completed and archived** at user direction; P (parent-only) negative (far leak, no feasible checkpoint); H (parent + far hinge) positive at r060 (far c03 1.000, mid c03 .909, mid mean +.142, overall c03 .966); side evidence for multiplex success possibility; not adoption, not physical/distance-robustness evidence; no immediate follow-up; H/P/B0 reused only as forward-only Gate A stimuli | [`d2/oldlogic_coarse_anchored_refinement.md`](d2/oldlogic_coarse_anchored_refinement.md) |
| **scale-multiplex existence** | **two-gate review (v2)**: (A) is H-like success genuinely scale-compositional (forward-only H/P/B0/B1 decomposition, crossover, sufficiency)? (B) can it be realized as a distance-robust, DepthVanish-prior-compatible texture? Static compatibility is not an existence verdict | [`00_scale_channel_existence_review.md`](00_scale_channel_existence_review.md) |
| **high-legibility routes** | clarified 2026-12-31 (r100-style clear/clustered/high-contrast, not strict K=2); route analysis within current 32×45/N=4 line (optimization-only vs B0/H-anchor+clarity rebuild vs clarity-constrained envelope); protocol v1 froze default settings + bounded naive scan; Stage 0 complete; **Route 1b default negative, scan aborted, line archived/superseded**; bandwidth r100 visual reference only; H/CAP81/B1 are not legibility witnesses | [`foundations/legibility_and_route_analysis.md`](foundations/legibility_and_route_analysis.md), [`d2/legibility_stage0_route1_protocol.md`](d2/legibility_stage0_route1_protocol.md), [`d2/legibility_route1b_result.md`](d2/legibility_route1b_result.md) |
| **Route 1b / naive scan** | **default complete negative; scan aborted/incomplete; archived** (2026-12-31): R1b (trainable G0+G1, 4% clarity) and C0 (no clarity) fail far at every checkpoint (far c03 .917, G0 drift .448/.265); R1a (frozen G0, fine-only 1.4%) far-safe from r020 and attack-positive at r040 (mid mean +.153) but G0 unchanged and visual not clear → not high legibility. Scan incomplete due S2 teardown exit 134 + fail-fast cleanup; no report_scan. Root cause: algebraic block-mean readback + hinge is not camera far-observation consistency | [`d2/legibility_route1b_result.md`](d2/legibility_route1b_result.md), [`d2/legibility_route1b_settings.md`](d2/legibility_route1b_settings.md) |
| **Observation-consistency route (ACTIVE)** | **confirmed 2026-12-31; Stage A implemented (CPU core + server runner + self-tests), local anchor audit done, full server run pending; Stage B/C gated** — constraint is camera-sampled far image (native far pixels, 12 far frames, both views, area4; no manual far-pixel block); coarse-unit resolution derived from far reference (15 m → 8×9 grid of 4×5 design-px cells); primary anchor B0 r250, rule-based early far-preserving anchor (provisional r210), user-requested r140 onset/trade-off anchor; full 32×45 fine variable; exact/tolerance after rank audit and frozen; victim far response validation only; visual clarity primary; current geometry/mid target retained. Stage A forward-only operator/rank/tolerance audit first; minimal Stage B training only if Stage A GO; reuse Stage 1 Probe C sampling code | [`redesign/README.md`](redesign/README.md), [`redesign/stage_a/implementation.md`](redesign/stage_a/implementation.md), [`redesign/observation_consistency_design.md`](redesign/observation_consistency_design.md), [`redesign/stage_a/protocol.md`](redesign/stage_a/protocol.md), [`redesign/stage_b/protocol.md`](redesign/stage_b/protocol.md), [`redesign/stage_c/protocol.md`](redesign/stage_c/protocol.md), [`d2/legibility_route1b_result.md`](d2/legibility_route1b_result.md) |
| **Stage 0 result** | **complete** (two GPU shards; B0 parity 9/9 PASS; H/P replicate). K-tone transforms fail far: B0_G0_K2 far 0, B0_G0_K3 far .25, H_B1_K2 far .083, H_B1_K3 far .417; no clear candidate; **S6 skipped**; proceed default Route 1b | [`d2/legibility_stage0_result.md`](d2/legibility_stage0_result.md), [`d2/legibility_stage0_route1_protocol.md`](d2/legibility_stage0_route1_protocol.md) |
| Stage 1.5 base selection | **on hold** pending Gates A and B | [`d2/D2_multiscale_decoupling.md`](d2/D2_multiscale_decoupling.md) §4.5 |
| Stage 2 / Stage 3 | not started; settings not frozen | `d2/D2_multiscale_decoupling.md` §5–§6 |
| D4 / P0 / P1 / P2 | planned / calibration / physical verification / decision tree | [`next_stages/`](next_stages/), [`decisions/P2_decision_tree.md`](decisions/P2_decision_tree.md) |

---

## Key evidence inherited from the earlier line

- **D0:** detail-only far coverage is 0 on all four tested boards; envelope-only keeps 50–100%
  of full far coverage; far coverage collapses above ~5 board px cells (4 board px is the last
  usable frontier). Near is content-free; mid is board-dependent (full-resolution EQDP/FULL1
  need fine detail; leaf-trained CAP81/FAR1 envelope alone reaches mid .87/.67).
- **D1/D1b:** a legal coarse envelope can carry far; B1 (all-frame 4×5 board-px leaf) reached
  far .88 / mid .60 / near 1.00; CAP81 (area4) far .75 / mid .87 / near 1.00. Mid gap was not
  proved a single-scale representation limit; optimization/schedule fragility and far-basin seed
  sparsity remain major caveats.
- **D3:** no clean objective winner; `deficit` trades far for one mid frame; `disttarget`
  negative; `noeq` fails; D3b delayed cosine mixed/negative. Whole-window coverage plateaued
  around .865; no D3 recipe adopted.
- **D2 Stage 1 (static screen only):** fixed r250 + G0/G1/G2; inherited/FARCONS FULL1 G2 s=.50
  give far c03 1.000, far min .3052/.3079, mid mean gain +.0267/+.0242, overall c03 .8966 = B0;
  old `positive_raw=0`; G1/G1+G2/G0 organizations and free/flat/random controls fail. See
  [`00_scale_channel_existence_review.md`](00_scale_channel_existence_review.md) §3 for why
  this is not an existence verdict for scale multiplex.

---

## Why this directory exists

The earlier far-range line ([`../background/far_range_experiments/README.md`](../background/far_range_experiments/README.md))
asked what limits the patch at the far end of a stereo pair. This line asks whether a single
physically printable patch can stay effective over a **video trajectory**, and how close to the
physically realisable bound it can get. The design and its evidence are in
[`foundations/video_attack_design.md`](foundations/video_attack_design.md); the stages turn it
into pre-registered experiments.

## Documentation and result conventions

- Stage documents keep their frozen decision rules and results together; later status notes
  point to the current review/decision document instead of rewriting the historical record.
- Results live under `results/temporal/scale_multiplex/`; code lives under
  `experiments/probes/scale_multiplex/` (see
  [`../../experiments/probes/scale_multiplex/README.md`](../../experiments/probes/scale_multiplex/README.md)).
- `git show <rev>:<old-path>` references intentionally retain historical paths after the
  2026-12-30 directory reorganisation.
- D2/Stage 1-3 remain forward/feasibility work until the existence gate is settled; the
  old-logic probe was a short (60-round) bounded branch. Its H-positive/P-negative result is a
  single-base digital feasibility signal and side evidence for multiplex success possibility;
  it is not adoption, not physical/distance-robustness evidence, and not a substitute for the
  two-gate review. Its saved assets are reused only as forward-only Gate A stimuli; the
  old-logic training branch is closed for now.
