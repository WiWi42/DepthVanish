# D2 design brief — background, evidence, constraints, and open design questions

> **Update 2026-12-30 — existence reopened; Stage 1.5 on hold.** Stage 1 is retained as a
> static compatibility screen on fixed r250, not as an existence verdict for scale multiplex.
> The current existence logic is in
> [`../00_scale_channel_existence_review.md`](../00_scale_channel_existence_review.md);
> Stage 1.5 is on hold pending the two-gate review (Gate A mechanism, Gate B distance-robust
> realization).

**Date:** 2026-12-28
**Status (updated 2026-12-30):** background/evidence document. The active D2 **v0.3 three-stage
mid-level plan** is now recorded in
[`D2_multiscale_decoupling.md`](D2_multiscale_decoupling.md); the earlier v0.1
single-instance training protocol is superseded. Step 0 preflight/smoke and a 20-round LR pilot
have run; the Stage 1 design is approved and recorded in
[`03a_protocol.md`](stage1/03a_protocol.md); Step 0 + Probe A settings are frozen in
[`03b_step0_probe_a_settings.md`](stage1/03b_step0_probe_a_settings.md), and the forward-only runner is
implemented. Two Step 0 runs gave identical results and identified the real cause of archived
fine-detail mismatches: DeepPruner's PatchMatch sampler is stochastic in eval. Stage 1 now uses
fixed seeds (0..4) with common random numbers and seed-averaged metrics. **The five-seed Step 0
rerun passed all gates on 2026-12-29. Probe A then ran and was negative for the tested
graft/random design space: far leakage in every graft, no positive screen. Probe B (G2-only)
then ran and is mixed/near-positive: no frozen positive, but FULL1 G2-only s=.50/1.00 is
far-clean with mid mean +.0267/+.0325 and misses only the failing-frame +.10 component; random
G2 and HSTRIPE leak far, CHECKER is far-safe but weaker mid. Stage 1 was unresolved at that point; a
fresh-victim-seed confirmation (seeds 5–9) has now run and is a reproducible partial signal: no
frozen positive, FULL1 G2 s=.50/1.00 reproduce far-clean/overall-ok and mid mean +.0286/+.0341,
but failing max +.0744/+.0800 remains below +.10; frame-270 far margin is threshold-fragile,
random controls fail the far guard, CHECKER is far-safe/weak, HSTRIPE s=1.00 meets mid_gain_ok
but fails the far guard. Under the v0.3 sequence, Probe B-amend (G0-grain microtexture
organization) has now run and is negative for the tested G0-grain organization set: no
`far_preserved_window`; the bridges reproduce Probe B exactly; the FULL1 reference is the only
window=1 calibration; new G1-varying organizations fail far and mid. Next is Probe C; base
selection/Probe D are deferred to Stage 1.5 after existence and before design. Details in
[`03d_probe_b_confirm_settings.md`](stage1/03d_probe_b_confirm_settings.md) §6 and
[`03e_probe_b_amend_settings.md`](stage1/03e_probe_b_amend_settings.md);
Probe C is complete: no old positive, but inherited and actual-far-constrained FULL1 G2 s=.50
both reach `far_preserved_window=1`; attribution supports parent-mean inheritance and the B0
coarse envelope, while FARCONS HSTRIPE recovers the far guard but misses the full window.
Stage 1 existence decision: constrained existence/carrier signal on fixed r250 (sufficiently
strong partial; **pre-review reading, reopened 2026-12-30**); the pre-review path pointed to
Stage 1.5 base selection, which is now on hold.**
D2 has not been launched as a formal stage.
This brief remains the evidence,
failure-history and user-direction background; sections that speak of a pending design or a
design-agent deliverable describe the earlier state of the discussion.
**Audience:** the user and coding team implementing D2; the original design-agent handoff context
is retained in the document for traceability.

**Why this document exists.** The coding/experiment assistant and the user have gone back and forth
on D2 without converging on the intended design. The user asked for all D2-related context to be
exported so that a separate design agent can design D2, after which the work returns to coding and
experiments. This document collects the project setting, completed evidence, prior failed
experiments, the user's own statements, hard constraints, code/asset state and the questions a D2
design must answer. **It is not a design proposal, not a pre-registered plan, and must not be cited
as approval for any D2 method.** The user's quoted statements in §3 are the primary statement of
intent.

**How to read this.**
- §1–§2: where the project stands and the fixed experimental setting.
- §3: the user's own direction, verbatim; read this before designing anything.
- §4: completed evidence relevant to D2 (D0, D1/D1b, strict reproducibility, D3).
- §5–§6: the old (unrun) D2 plan, the prior failed weighted-superposition experiments and the
  assistant proposals that the user rejected.
- §7–§8: technical tensions the design must resolve and the current code/asset reality.
- §9–§11: expected design deliverable, open questions, evidence map.

---

## 1. Project context and current stage

**Goal.** Produce one physically printable patch that keeps a stereo-video depth attack effective
across a moving deployment trajectory, then carry it through print-and-capture. The fixed digital
test case is VKITTI2 Scene18 clone, frames 270–306, primary victim DeepPruner. Workflow:
**digital first, physical after**: D0 → D1/D1b → D3 → D2 → D4 → P0 → P1, with P2 as the decision
tree when a gate fails.

**Where the project is (2026-12-28):**

| stage | status | relevant outcome |
|---|---|---|
| D0 | complete 2026-12-11 | far effect is low-frequency and lives at the legal leaf scale; detail-only far coverage = 0; legal frontier ends around 4 board px cells and collapses above ~5 board px |
| D1/D1b | complete | a legal single-scale envelope can carry far; all-frame N=4, k=1 B1 is the base (far .88 / mid .60 / near 1.00 at final); mid gap not proved to be a single-scale representation limit |
| strict determinism / reproducibility | complete | strict mode reproduces 300-round runs bitwise; far-success across seeds is sparse (2/14 strict panel) and seed-fragile |
| D3a | complete 2026-12-27 | strict objective screen; no clean objective winner; `deficit` is only mid-first candidate, with far trade-off; `disttarget` negative; `noeq` fails; equalisation stays ON |
| D3b | complete 2026-12-28 | onset-aware delayed cosine mechanically valid (4/4 prefix PASS) but negative/mixed; 0/4 full-success; not adopted |
| **D3** | **closed 2026-12-28** | mid-first objective/schedule loop stopped; constant lr retained; no D3 winner |
| **D2** | **v0.3 revised sequence recorded; Stage 1 static screen DONE (Step 0 PASS, A negative, B near-positive, confirmation partial, B-amend negative, C constrained static signal); existence reopened 2026-12-30; Stage 1.5 on hold; not formally launched** | D2 doc: Stage 1 static compatibility screen (protocol in `03a_protocol.md`; settings in `03b`/`03c`/`03d`/`03e`/`03f`) → **current existence review** (`../00_scale_channel_existence_review.md`) → Stage 1.5 base selection → Stage 2 mid-level design comparison → Stage 3 stable training/generalization; v0.1 protocol superseded; preflight/smoke and LR pilot run; old A/B/C plan archived |
| D4 | planned | digital candidate freeze (n ≥ 3 seeds, print-ready artefact, legality audit, cross-model inference) |
| P0 / P1 / P2 | not started | print-capture calibration; physical verification; conditional decision tree |

**Consequences for D2:**

- The old D2 document assumed “Level 0 = the D3 winner”. **D3 has no winner**, so that entry rule
  no longer has an object.
- The user's direction of 2026-12-28 is **overall effect first, distance-specific adjustment
  later**. The old mid-first D2 gate and the D3 mid-first loop are not current targets.
- D2 was previously approved and explicitly “not skipped” (user decision 2026-12-13). After D3
  closure and the overall-first reorientation, the user approved the D2 v0.1 scale-inherited
  refinement initial draft on 2026-12-28 and asked for stepwise experiments; the old A/B/C plan is
  archived and the active plan is in
  [`D2_multiscale_decoupling.md`](D2_multiscale_decoupling.md).
- After these discussions, the user approved the v0.2 three-stage mid-level reorganization on
  2026-12-29; preflight/smoke and a 20-round LR pilot were run. On 2026-12-29 the user also
  approved the Stage 1 existence/mechanism approach, recorded as
  [`03a_protocol.md`](stage1/03a_protocol.md); implementation settings remain to be
  frozen. D2 is not yet formally launched.

---

## 2. Fixed setting and vocabulary

### 2.1 Site and repository

- Local repo: `/Users/yxing/Project/stereo_PhysicalAttack`
- Git head before this brief was added: `1826fe8` (`docs: archive D3b results and record
  overall-first progress review`); the handoff commit adds only documentation.
- Remote: `origin` → `https://github.com/WiWiN42/DepthVanish.git`, branch `main`
- Server repo: `/data3/luqi/yxing/stereo_PhysicalAttack`
- Server conda Python: `/data3/luqi/yxing/conda_env/dpa/bin/python` (torch 2.5.1, CUDA 12.1, A40)
- Dataset: `/data3/luqi/yxing/dataset/Virtual_KITTI2`
- DeepPruner checkpoint:
  `/data3/luqi/yxing/stereo_PhysicalAttack/src/model/_checkpoints/DeepPruner-best-kitti.tar`

### 2.2 Scene, trajectory, and bands

- VKITTI2 Scene18 clone, frames 270–306 (37 deployed frames).
- Bands are frame windows; distances below are GT depth over the deployment mask from the D3a
  per-frame analysis:

| band | frames | n | GT distance range |
|---|---|---:|---|
| far | 270–285 | 16 | 8.5712–14.4827 m |
| mid | 286–300 | 15 | 4.5633–8.2888 m |
| near | 301–306 | 6 | 3.0794–4.3216 m |

**10 m is in the far band**, not mid. This matters when interpreting the user's 10 m / 15 m
illustration (§3, §7).

### 2.3 Victim, patch, and representation baseline

- Primary victim: DeepPruner per-frame stereo model. Per-frame stereo models only; temporal video
  models and cross-model transfer are out of scope for this round.
- Print/board: 128 × 181 board px, ~1.40 × 0.99 m (historical setting; fixed print size in this
  line).
- Unit: 32 × 45 board px, repeated N = 4; leaf grid 8 × 9 → each optimized leaf cell covers
  **4 × 5 board px** (minimum cell 4 board px).
- Baseline D3 recipe: 300 rounds, constant lr 0.1, `init_noise=0.02`, all-frame from round 1,
  `period_k=1` (one-period target), `area_samples=4` (area-integrated faithful forward),
  `equalize_frames=True`. Strict-deterministic mode for D3.
- Tone domain in the current baseline: unit float32 in `[-0.5, 0.5]`, assembled board `+0.5` in
  `[0, 1]`; `binarize_ste=False`, `quant_levels=0`. The design documents mention a printable
  palette (K=2 / K=3), but **the D3a baseline was optimized with continuous tone, not a binary
  palette**. Physical palette/printability is calibrated later in P0.
- The baseline leaf grid is already a coarse legal grid (4 × 5 board px cells). There is **no
  finer optimized detail inside each leaf cell** in this baseline; “decomposing” the baseline is
  therefore not decomposing an existing fine texture. See §7.2.

### 2.4 Per-frame metric and historical gates

Per-frame suppression on the deploy mask:

```text
s_i = 1 - mean(predicted disparity_i) / mean(true disparity_i)
```

- Band coverage@t = fraction of frames in the band with `s_i >= t`; historically coverage@0.3 is
  the primary, coverage@0.5 report-only (flat 2× was retired as arbitrary).
- Worst-frame is reported; far worst-frame is not a gate.
- D1/D3 also report mean suppression, far range/stability, held-out coverage, inter-frame
  delta/std, `k_eff`, achieved/bound.
- **New user direction (2026-12-28): overall effect first, distance-specific profiling second.**
  No D2-specific primary endpoint or gate has been frozen. The old D2 gate (mid +.1 / worst +.1
  over A) is historical and conflicts with the overall-first direction.
- D3b exposed a pre-registration loophole: its “usefulness” rule omitted a “mid must not
  regress” clause and literally would pass a run that lost the only full-success. D2 gates must
  be written so that all material harms are covered; do not inherit that rule.

### 2.5 Train / holdout split (important for any D2 protocol)

The project's current split is already in the D3a launcher:

- `deploy.train_frames=270,306`, `deploy.holdout_frames=277,280,291,294` (two blocks of four
  frames: 277–280 and 291–294).
- **29 training frames** give gradients / are used for checkpoint selection; **8 holdout frames**
  are scored but never used for selection (`split=1`); all 37 are the deployment window.
- Training frame counts by band: far 12, mid 11, near 6. Holdout: far 4, mid 4, near 0.
- D3 analysis follows “training frames only” for selection; some summary tables (including the
  whole-window snapshot) report all 37 frames descriptively.

Baseline D3a `const/seed2024` r250, recomputed from the per-frame CSV:

| scope | n | coverage@0.3 | mean suppression | worst |
|---|---:|---:|---:|---:|
| training frames | 29 | .8966 (26/29) | .4387 | +.0161 |
| holdout frames | 8 | .7500 | .3622 | +.0005 |
| all 37 | 37 | .8649 (32/37) | .4222 | +.0005 |

Training-band detail for the same baseline: far 12 frames c03=1.00, mean=.4321, min=.3035; mid 11
frames c03=.7273; near 6 frames c03=1.00.

Do not mix the `.865/.422` all-37 snapshot with the `.897/.439` training-only selection numbers
without saying which split is meant. A D2 design must state its evaluation/selection split.

### 2.6 Seeds and prior knowledge of fragility

- Strict determinism makes a fixed run repeatable bitwise over 300 rounds, but **finding a far
  basin is seed-fragile**: strict far success was 2/14 across the pre-registered seed panels (the
  two successes were seed2024 and seed4), versus legacy 7/19; no magic seed was found.
- Development seeds used for D3: **2024** and **4**. Validation seeds 9–12 have **not** been run.
  Graded/claim-level results need n ≥ 3 seeds (D4); single-seed differences are not evidence.
- The user explicitly says stability can be discussed later: D2 may start from an existing
  successful baseline artifact even though rediscovering such a basin is unreliable. A D2 design
  should still state how it will avoid treating a single-anchor mechanism result as a general
  recipe.

### 2.7 Repository conventions and working constraints

- Digital first; P0 is the first physical step.
- Probes live in `experiments/probes/` with a pre-registered `.SETUP.md`; results under
  `results/temporal/`; new training options default off; commit before code changes.
- Historical guardrails (`video_attack_design.md` §10): coverage first / mean second; physicality
  decided at representation time; per-level/per-frame legality; one change at a time; binary
  questions n=1, graded questions n≥3; multi-scale is not a far-enhancement device; no imaging
  simulation substituting for P0.
- Some of those guardrails reflect the old D2/mid-first design (e.g. coverage-first gating, “no
  hand-set interval geometry”, D2 = multiscale A/B/C). The user's 2026-12-28 direction and the
  design handoff supersede them for D2 where they conflict. A new design should explicitly say
  which old decisions it keeps and which it changes.

---

## 3. The user's stated direction (verbatim and authoritative)

The following are the user's messages in the current D2 discussion. They are reproduced because
the design should be judged against the user's intended problem, not against the assistant's
reformulations.

### 3.1 Overall-first direction (2026-12-28, after D3b)

> 看起来对mid的补救效果都不太好，其实我之前就提到过我们应该先考虑pipeline能获取到的整体效果，后续再调整各个不同距离下的表现。请先把当前的实验结果和分析都归档，然后整理到目前为止我们整体的方案进度。

### 3.2 The user's understanding of D2 (2026-12-28)

> 首先，我们目前已经能够获取到取得很好远端效果的baseline了，虽然不同seed下的效果极其不稳定，但是我们可以先基于该baseline来实现攻击目标，后续再讨论其稳定性如何提升。另外，基于以往的分析，我们可以断定patch纹理在不同距离下的表现主要受纹理内部元素尺度的影响。基于这两点，我们可以想见如果我们想要确保远端优越的patch能够在中端也保持好的表现，那么我们的细节纹理的添加应该受限于已经取得优越效果的远端纹理。举例来说，在10m我们看到的纹理在被下采样后应该和15m距离看到的样子完全一致，这样才能保证远端patch的效果不受损。当然，详细的过程还涉及到更多细节的analytic和optimizing设定。一句话来说，我理解的D2是对远端有效纹理进行细粒度分解，并且保证分解过程能够反向重建。

### 3.3 Rejection of weighted scale superposition and request for progressive, rollbackable design

> 我之所以会有以上想法，是因为之前我已经尝试过把不同尺度的unit进行加权叠加，但是得到的效果都不好，你可以检查项目里的文档。所以，这使得我更倾向于基于已有的成功效果来进行逐步设计，以保证最终得到的结果是稳步向前可回退的。从我对你解释的D2来看，你的设计思路和我已经做过的实验非常相似，这并不是我想要的。请重新衡量并给出你的方案，配上直觉式的解释和实验设定。

### 3.4 Rejection of the assistant's second proposal and request for this handoff

> 我觉得你理解的重点出现了严重偏差。考虑到我们一直进行的是编码和实验，你可能不擅长设计，请将D2相关内容导出为详细的背景文档，我交给设计agent专门进行设计，然后我们再回到编码事务上来。

### 3.5 What is clear and what is still open

**Clear user requirements / preferences:**

1. Start from an **existing, successfully far-effective baseline**; do not throw it away and
   re-search from scratch. Seed instability is acknowledged and deferred, not a current design
   objective.
2. Distance behaviour is strongly governed by the **spatial scale of elements inside the patch
   texture**.
3. Added fine detail must be **constrained by the already-successful far texture**, so that the
   far effect is not damaged. The 10 m / 15 m downsample statement is the user's illustration of
   this constraint.
4. D2 is understood by the user as **fine-grained decomposition of the far-effective texture with
   inverse reconstruction**, plus analytic and optimization formulation.
5. The design should proceed **progressively from the existing success**, in a way that moves
   steadily forward and can **roll back**.
6. **Prior attempts at weighted superposition of different-scale units gave bad results.** Do not
   repeat that design without a clear explanation of how the failure is overcome.
7. **Overall pipeline/window effect is the first consideration**; distance-specific performance is
   adjusted later.
8. The user wants a **design agent** to independently design D2; the coding/experiment assistant's
   proposed designs were rejected.

**Not settled / to be resolved by design work and user discussion:**

- The precise mathematical meaning of “decomposition” and “reverse reconstruction” (exact
  invertibility? observation consistency? lossless edit/rollback? a new representation?).
- Whether “10 m downsample = 15 m appearance” is meant literally or as an intuition for a
  per-frame far-observation constraint; 10 m is actually inside the far band and real rendering is
  not a simple downsample (§7.1).
- What object is being decomposed: the current coarse leaf pattern itself, a new fine synthesis
  constrained by it, or something else.
- Which existing baseline/anchor(s) to use; whether D2 is still a single-anchor mechanism stage or
  uses multiple seeds; how D4/validation fits.
- Whether D2 remains the next stage before D4/P0 under the overall-first reorientation.
- The D2 representation, objective, optimization procedure, staged/rollback protocol, arms,
  metrics and gates.
- Whether D2 may change the objective/schedule, or must isolate representation as originally
  intended; how “one change at a time” applies.

---

## 4. Evidence accumulated before D2

This section is a compact record of facts a D2 design must respect. Full details are in the cited
stage documents.

### 4.1 D0 — far effect is low-frequency and lives at the legal leaf scale

Source: [`D0_scale_frontier.md`](../history/D0_scale_frontier.md); canonical result
`results/temporal/scale_frontier/20261211-151846/`.

- Subjects: EQDP r200, CAP81 r300, FAR1 r70, FULL1 r300; area4 faithful forward.
- **Detail-only far coverage = 0.000 on all four boards.** Far effect lives entirely in the
  low-frequency component, not fine residual detail.
- Envelope-only keeps 50–100% of full far coverage (EQDP .312/.562, CAP81 .562/.750, FAR1
  .500/.500, FULL1 .438/.625); strict H1 (≥.8 on 3/4 boards) was **not** supported, partly due to
  a non-divisor envelope construction. Operative statement: far effect is carried at the legal
  leaf scale (4 board px ≈ 1.5 image px at 15 m), not by coarser content.
- Frontier: far coverage collapses above ~5 board px cells; **4.0 board px is the last usable
  published frontier point** (r15=1.49; across-subject far cover .52; CAP81 native leaf .69). Legal
  boundary: `c* <= 4 board px ≈ 3.1 cm`; `c* >= 5.1 board px` is C1 high-risk.
- Near is content-free (all conditions .83–1.00 coverage). Mid is board-dependent: full-resolution
  EQDP/FULL1 need fine detail (envelope mid .27/.47 vs full 1.00/.93); leaf-trained CAP81/FAR1
  envelope alone already gets mid .87/.67 (CAP81 full mid .87; area4 reference far .75, far mean
  .366, far c05 .31).
- The three farthest frames 270–272 are weak (.01–.11) for every board under area4; worst-frame is
  report-only; far frames 270–272 are not a usable gate.
- D2 relevance: fine detail cannot raise the far ceiling; the far carrier is the legal coarse
  envelope. The old design itself said multi-scale is a coupling/feasibility device, not a
  far-enhancement device. D0 also warns that a coarse-trained legal board may not need D2 for mid,
  so the D2 premise must be tested, not assumed.

### 4.2 D1/D1b — legal single-scale envelope works; all-frame schedule is the base

Source: [`D1_legal_envelope.md`](../history/D1_legal_envelope.md) §8, §10.1.

D1b results (300 rounds, N=4, k=1, constant lr 0.1):

| arm | schedule | far c03 | far c05 | far mean | far min | mid c03 | near c03 | held c03 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B1 `d1b_allframe` | all-frame from round 1 | **0.88** | 0.00 | **0.413** | 0.197 | **0.60** | 1.00 | **0.75** |
| B2 `d1b_farprotect` | far-only 200 + mid/near-only phase 2 | 0.12 | 0.00 | 0.093 | −0.015 | 0.33 | 1.00 | 0.12 |

- B1 beats D1 A3 final on every band and is the base for D3. Its selected checkpoints are not
  interchangeable: final r300 far .88 / mid .60; r210 far .81 / min .204 / mid .733. The final
  checkpoint is the pre-registered primary; r210 is the balanced checkpoint.
- B2 failed **before** its far-protected phase: far-only training collapsed around round 174.
  All-frame from round 1 is the base; excluding far from later gradients cannot repair a lost far
  structure.
- CAP81 still has much better mid (.87) than B1 (.60) and a far c05 tail; B1 has higher far coverage
  and mean. The mid gap was assessed as partly a schedule/optimisation issue, not proved to be a
  single-scale representation limit. Hence **D2 was postponed, not skipped** to let D3 try
  objective/schedule first.
- D1 decisions still in force: far c03 ≥ .5 + uniformity floor was the revised C1 pass; flat 2×
  retired as arbitrary; worst-frame report-only; equalisation tested and stays ON; `period_k=1` is
  the base target.

### 4.3 Strict determinism and seed fragility

Sources: [`D3_trajectory_objective.md`](../history/D3_trajectory_objective.md),
[`progress_review_20261228.md`](../reviews/progress_review_20261228.md) §2, §5.

- Strict mode (`exp.strict_deterministic=true` + CPU grid_sample path +
  `DPA_RENDER_EMPTY_CACHE=0`) makes 300-round runs bitwise repeatable; this is the mode used for D3.
- Finding a far-working board is nevertheless seed-fragile: strict far success was **2/14** across
  pre-registered seed panels (seed2024 and seed4) vs legacy 7/19; no magic seed. The user accepted
  this as run-level stochasticity and parked optimization-fragility work.
- Development seeds: **2024, 4**. Validation seeds **9–12 not run**.
- D2 relevance: an existing successful board can be used as an anchor for mechanism work, but
  single-seed/single-anchor success cannot be presented as a stable recipe. How D2 handles
  validation and rollback across seed variability is part of the design.

### 4.4 D3 — closed without a winner

Sources: [`D3_trajectory_objective.md`](../history/D3_trajectory_objective.md) §8.25–8.29,
[`progress_review_20261228.md`](../reviews/progress_review_20261228.md) §3–§4,
`results/temporal/scale_multiplex/D3_analysis/20261227-143307/`,
`results/temporal/scale_multiplex/D3b_analysis/20261228-141121/`.

D3a selected checkpoints, all-37 descriptive snapshot:

| D3a candidate | selected r | whole-window c03 | whole mean | far c03/min/mean | mid c03 | near c03 | verdict |
|---|---:|---:|---:|---|---:|---:|---|
| `const/seed2024` | 250 | **.865 (32/37)** | .422 | 1.000/.303/.441 | .667 | 1.000 | partial |
| `const/seed4` | 290 | .838 (31/37) | .399 | .938/.243/.420 | .667 | 1.000 | partial |
| `deficit/seed2024` | 170 | .811 (30/37) | .425 | .813/.209/.381 | .733 | 1.000 | full-success* |
| `deficit/seed4` | 240 | **.865 (32/37)** | .415 | 1.000/.300/.419 | .667 | 1.000 | partial |

\* `deficit/seed2024` passed only by the absolute mid-first threshold; it lost far relative to
const (15/16 far frames lower, hard 270–272 3/3→0/3), and its mid gain was a single frame.

D3a conclusions:
- No clean objective winner; `disttarget` negative; `noeq` fails on both seeds; equalisation stays
  ON. `deficit` is only a provisional mid-first candidate; it does not dominate on overall effect.
- Whole-window coverage plateaus at .865 (32/37) across candidates; no D3 objective/schedule beats
  constant-lr controls. Best candidates still have 5–7 of 37 frames below .3 and min suppression
  .001–.060.
- D3b delayed cosine was mechanically valid (4/4 prefix PASS; post-onset change YES) but
  negative/mixed: 0/4 full-success; whole-window coverage .865→.838, .838→.865, .811→.784,
  .865→.865; only `deficit/seed4` was a clean single-seed positive; delayed schedule not adopted.
- **D3 is closed. The mid-first objective/schedule loop is stopped; keep constant lr.** This
  history matters for D2: do not silently reopen D3-style mid-first tuning as a D2 side effect.
- The user's overall-first direction follows directly from this: use a whole-window overall readout
  (coverage/mean, with worst-frame reported as a safety companion) first; far/mid/near should be
  reported as profiles and tuned later. The old D3 “far feasibility + maximize mid” selection rule
  is no longer the right D2 gate.

### 4.5 D2 current state

- D2 has **not been launched as a formal stage**; no formal D2-A/D2-B training has run.
- [`D2_multiscale_decoupling.md`](D2_multiscale_decoupling.md) now contains the **v0.3
  three-stage mid-level plan** (existence/mechanism probes → design comparison → stable
  training/generalization), with a post-existence Stage 1.5 base-selection gate before design.
  The v0.1 single-instance D2-A/D2-B training protocol is superseded.
- [`03a_protocol.md`](stage1/03a_protocol.md) records the **approved Stage 1
  protocol** (probes A–D, readout definitions, controls, decision logic, settings to freeze).
  Step 0, Probe A and Probe B have run; Probe B is mixed/near-positive.
- [`03b_step0_probe_a_settings.md`](stage1/03b_step0_probe_a_settings.md) freezes the **Step 0 + Probe A**
  minimal-first-packet settings, including the D0 32×36 → target 32×45 geometry bridge; the
  forward-only runner and launcher are implemented. The first Step 0 run completed: B0 parity
  and bridge passed, pilot/D0 coverage mismatched; a second run gave identical results and
  traced this to stochastic PatchMatch sampling in eval. Stage 1 now uses fixed seeds (0..4)
  with common random numbers and seed-averaged metrics. The five-seed Step 0 run then passed
  all gates. Probe A then completed and was negative for the tested graft/random conditions
  (far leakage in all grafts; no positive screen). Probe B (G2-only) then completed and is
  mixed/near-positive: no frozen positive, but FULL1 G2-only s=.50/1.00 is far-clean with mid
  mean +.0267/+.0325 and misses only the failing-frame +.10 component; random G2 and HSTRIPE
  leak far, CHECKER is far-safe but weaker mid. Stage 1 remains unresolved; a fresh-victim-seed
  confirmation (10 Probe B conditions, victim seeds 5–9, unchanged thresholds) then completed
  and is a reproducible partial signal: FULL1 G2 s=.50/1.00 reproduce far-clean/overall-ok and
  mid mean +.0286/+.0341 but failing max +.0744/+.0800 remains below +.10; random controls fail
  the far guard; CHECKER is far-safe/weak; HSTRIPE s=1.00 meets mid_gain_ok but fails far
  guard; the frame-270 far margin is threshold-fragile. See
  [`03d_probe_b_confirm_settings.md`](stage1/03d_probe_b_confirm_settings.md) §6.
- Probe B-amend is frozen in
  [`03e_probe_b_amend_settings.md`](stage1/03e_probe_b_amend_settings.md) and
  implemented: fixed r250 base + G0 4x5 grain; six G0 microtexture organizations (checker,
  hstripe, vstripe, diag, mosaic2, random) + FULL1 reference; fixed `g2_ref_std`; seeds 0–4;
  `far_preserved_window` primary readout; base selection and former Probe D deferred to
  Stage 1.5 after existence. Current existence results remain conditional on r250.
- Probe B-amend then completed (`TECHNICAL: PASS`, 349.9 s): bridges/B0 reproduce Probe B
  exactly; no new G0MICRO organization reaches `far_preserved_window`; checker far-preserved
  but mid +.0183; hstripe mid_gain_ok but far fails; vstripe/diag/mosaic2/random fail far and
  mid (mid mean −.160/−.014/−.066/−.098); FULL1 reference window=1 calibration. Negative for
  the tested G0-grain organization angle.
- Probe C is recorded in
  [`03f_probe_c_settings.md`](stage1/03f_probe_c_settings.md):
  inherited vs free/flat-coarse/free-random attribution on FULL1 G2 s=.50, exact HSTRIPE s=1.00
  stress bridge, and FARCONS (actual-far operator on training far frames, both views, 2x2
  far-pixel blocks, area4; far-detail RMS tolerance 0.50). No old positive; inherited and
  FARCONS FULL1 G2 s=.50 both reach `far_preserved_window=1`; FREE/FLAT/RANDOM fail; FARCONS
  HSTRIPE recovers far guard but misses full window. Pre-review reading: constrained
  compatibility signal on fixed r250; **existence reopened 2026-12-30 and Stage 1.5 on hold**
  (see [`../00_scale_channel_existence_review.md`](../00_scale_channel_existence_review.md)).
- Step 0 preflight/smoke passed; a 20-round LR pilot was run on anchor `const/seed2024` r250
  (lr 0.01/0.02/0.05). lr=0.01 gave an existence/effectiveness signal at r20 (all-37 coverage
  .892, mean .461, holdout c03 .875, far guard passing at r20) but far guard failed transiently
  earlier; under five-seed CRN re-evaluation (Step 0), the mid mean/failing-frame gains replicate
  but the archived coverage/holdout gain does not (all-37 c03 .865, holdout .750). Full numbers
  are in the D2 v0.2 doc §2. This is mechanism/pilot evidence, not a formal D2 result.
- The old A/B/C plan is preserved in git history
  (`git show 882ad84:docs/scale_multiplex/03_D2_multiscale_decoupling.md`) and summarised in
  §5.1 below; do not execute it. The v0.1 protocol text is preserved at
  `git show a82a30a:docs/scale_multiplex/03_D2_multiscale_decoupling.md`.

---

## 5. The old (unrun) D2 plan and what has already been rejected

### 5.1 What the old D2 document says

Source: the old A/B/C plan, archived in git history
(`git show 882ad84:docs/scale_multiplex/03_D2_multiscale_decoupling.md`) and summarised here; the
active v0.2 plan is in [`D2_multiscale_decoupling.md`](D2_multiscale_decoupling.md).

- Question: does adding fine levels above the legal envelope recover mid/near **without losing
  far**? Explicitly a “coupling/feasibility device”, not a far-ceiling lever.
- Proposed design: Level 0 = D3 winner (frozen or low lr), add 1–2 finer levels whose cell sizes
  are legal over their intended frame range; `area_samples=4`; all-frame D3 objective/schedule;
  same training-frame-only checkpoint rule. Arms:
  - A = envelope-only (D1/D3 winner);
  - B = multiscale (envelope + 1–2 fine levels);
  - C = single-scale fine (EQDP-style) as digital ceiling / physical counterexample.
- Implementation idea: reuse `patch.levels` / `n_levels` and learned mixture or nested arrangement;
  add per-level legality asserts; no hand-set interval geometry.
- Old D2 gate: B far coverage@0.3 ≥ 0.95 × A far coverage@0.3 **and** (B mid
  coverage +≥ .1 **or** B worst-frame +≥ .1 over A).
- Old risks: energy split; fine levels weaken far; if only mid/near short and far fine, D2 is the
  intended fix; if far short, the answer is P2, not D2.
- Old run plan: 300 rounds per arm, 2 GPUs, `results/temporal/scale_multiplex/D2/<name>/`; launcher
  was never written.

Why it is not executable as-is:
1. It depends on a D3 winner, and D3 closed without one.
2. Its gate is mid-first, superseded by the user's overall-first direction.
3. Its representation/mixture family is the family the user says has already failed (§6).
4. It has no fixed baseline anchor, no inverse-reconstruction requirement, and no rollback
   protocol.
5. The user rejected the assistant's explanation of it.

### 5.2 Assistant proposals in this session (both rejected; not design inputs)

- **Proposal A:** continue/restate the old D2 A/B/C (multiscale levels + learned mixture, D3 winner
  base). The user rejected this as very similar to their already-failed weighted superposition.
- **Proposal B:** after the pushback, the assistant proposed variants of freezing a successful
  far board and adding zero-mean fine residual / local edit ratchet with rollback. The user
  rejected this too: “你理解的重点出现了严重偏差” and asked for this independent design handoff.
- Neither proposal is approved or frozen. **Do not treat the “ratchet”, “local edit”, “zero-mean
  residual”, or “coarse-anchored residual” ideas as requirements or as the expected answer.**
  They are recorded here only to prevent the design agent from mistaking them for settled context.
  The user's messages in §3 are the authoritative design brief.

---

## 6. Prior failed weighted multiscale superposition — what is known

The user explicitly says: “之前我已经尝试过把不同尺度的unit进行加权叠加，但是得到的效果都不好，你可以检查项目里的文档。” This section records that history. The design agent should read it carefully and explain, if proposing anything adjacent, why it does not repeat the failure.

### 6.1 The construction

Source: [`multiscale_mixture.md`](../../background/multiscale_mixture.md) (its own status line still says
“implementation complete and unit-verified; not yet run against a full sweep”, which is stale
relative to the local result directories).

- Independent level textures `u_l`, nearest-upsampled to unit resolution.
- Per-pixel softmax mixture logits `m` on the unit; `A_l[p] = softmax_l(m_l[p]/τ)`.
- `unit[p] = Σ_l A_l[p] · u_l[φ_l(p)]`; board tiled from unit; all levels and mixture logits
  optimized jointly from a fresh initialization (zero mixture logits; seeded Gaussian noise on the
  texture leaves in the recorded runs, not a warm start from a successful board).
- Motivation: the softmax lets levels compete rather than superpose; coarse/fine balance is learned
  per pixel; far frames' low-frequency gradients route to coarse levels, near frames' to fine
  levels.
- The document itself acknowledges: the mixture **does not expand the reachable set** (any board
  reachable by (2) is reachable by a single 32×36 tensor); it changes parameterization geometry
  only. It also notes the weights are per-unit-pixel, shared across all frames, because the board
  must be one physical object.

### 6.2 Prior results (old config, local `results/temporal/multiscale`)

These runs predate the current strict D3a setup: resolved configs show unit 32×36, board 128×181,
200 rounds, `binarize_ste=False`, `init_noise=0.02`, equalization True, 4 levels for the learned /
frozen arms, deterministic mode not the current strict D3 mode. **Do not compare their absolute
numbers directly with strict D3a.** They are the user's earlier failed attempts and should be read
for failure mode, not as a current baseline.

Local final-round (r200) band coverage from the per-run `effect.csv`:

| run | far c03 | mid c03 | near c03 |
|---|---:|---:|---:|
| `A_single_seed0` | .06 | .13 | .67 |
| `A_single_seed1` | .06 | .47 | 1.00 |
| `A_single_seed2` | .00 | .00 | .67 |
| `A_single_rep0` | .00 | .00 | .50 |
| `B_frozen_seed0` | .00 | .00 | .50 |
| `B_frozen_seed1` | .00 | .00 | .50 |
| `B_frozen_seed2` | .00 | .00 | .50 |
| `C_learned_seed0` | .50 | .80 | 1.00 |
| `C_learned_seed1` | .00 | .00 | 1.00 |
| `C_learned_seed2` | .00 | .00 | .50 |
| `MULTI_L4_seed0` | .75 | 1.00 | 1.00 |

- `A_single` is the single-scale control (n_levels=0); `B_frozen` is 4 levels with a frozen uniform
  mixture (`learn_mix=False`); `C_learned` is 4 levels with a learned per-pixel mixture.
- Frozen uniform blend failed (all far 0); learned mixture succeeded only on seed0; single-scale
  controls themselves mostly failed; one `MULTI_L4_seed0` run was successful. The pattern is
  unstable/seed-dependent, not a reliable recipe.
- `docs/background/far_range_design.md` §6 already names the core failure: a free per-pixel weight “that the
  optimizer can use to memorize individual frames, which is what sank the learned mixture.”

### 6.3 Related evidence (not the same experiment, but relevant)

- [`bandwidth_cap_experiments.md`](../../background/bandwidth_cap_experiments.md) and
  [`bandwidth_cap_design.md`](../../background/bandwidth_cap_design.md): capping the finest detail is necessary
  but not sufficient; capped boards retain more under blur but far is not rescued; a 72-parameter
  coarse board reaches the same digital level as a 1152-parameter board with fine speckle; fine
  detail is not needed to reach the digital level. `MULTI_L4` appears there only as a reference.
- [`patch_scale_design.md`](../../background/patch_scale_design.md), [`far_range_design.md`](../../background/far_range_design.md):
  far failure is tied to resolution/usable structure scales, not only to printability; random
  blur/large capacity are not the root fix.

### 6.4 What the design agent must take from this

- The user has already rejected weighted multi-scale unit superposition empirically. Any new
  design adjacent to it must explicitly identify which failure mechanisms it removes and why.
- The old evidence does not prove every possible decomposition/refinement is impossible; it does
  show that jointly learning a new multi-scale mixture from scratch is unstable and can lose far.
- Do not assume the old `patch.levels`/softmax mixture is a neutral implementation vehicle. Its
  semantics (learned per-pixel weights, independent levels, no guaranteed coarse readback) are
  entangled with the failure.
- The user's request for progressive, rollbackable design is a response to precisely this
  instability: the next design must make it clear how the already-successful far behavior is
  preserved at every step, rather than depending on a new optimization to rediscover it.

---

## 7. Technical facts and tensions the design must address

These are not proposed solutions; they are issues a rigorous D2 design has to resolve explicitly.

### 7.1 “10 m downsampled = 15 m appearance” is an intuition, not the actual observation operator

- 10 m is a **far** frame in this trajectory; far spans ~8.57–14.48 m, mid ~4.56–8.29 m, near
  ~3.08–4.32 m. There is no separate mid regime at 10 m.
- At 15 m one camera pixel covers roughly 2.7 board px (D0); at closer distances the footprint
  changes with perspective and geometry. A faithful forward also includes `area_samples=4`
  area integration, perspective mapping, and (in physical evaluation) PSF/optics; simple
  image-space downsampling is not equivalent to the far observation at 15 m.
- A design should define the relevant consistency object: e.g. an observation operator per far
  frame, an analytic low-pass/projection, or a derived corruption/constraint, and say whether it
  is required exactly, within a tolerance, or only as a design prior. It should also define how
  actual victim far metrics are measured, not only the proxy.
- The user's constraint “细节纹理的添加应该受限于已经取得优越效果的远端纹理” is the design
  intent; the mathematical form is open.

### 7.2 The current baseline has no fine optimized detail to decompose

- D3a baseline uses `patch.leaf_size=8,9` on a 32×45 unit: each cell is 4×5 board px and the
  optimized unit is constant within each cell. There is no finer trained structure inside a leaf.
- Therefore “fine-grained decomposition of far-effective texture” can mean at least:
  (a) decomposing/representing the coarse leaf pattern itself; (b) constructing new finer elements
  subject to consistency with the coarse pattern; (c) an invertible lifting/refinement around the
  existing board; or another analytic construction. The design must say which.
- The assembled board is tiled from the unit with N=4; edits to the unit repeat across tiles.
  The baseline's far-successful layout is a property of the whole board and its rendered
  projection, not only a local patch convention.

### 7.3 “Reverse reconstruction” must be made precise and testable

Possible meanings, none approved:
- an algebraic invertible decomposition (full board → components → exact reconstruction);
- an observation-consistency property (the far observation of the refined board matches that of the
  baseline/far envelope, within tolerance);
- a staged refinement with exact rollback to the previous successful state;
- a learned encoder/decoder or inverse transform.

The old softmax-level mixture is **not** invertible and does not guarantee that a coarse readback
equals the coarse board. If the design claims inverse reconstruction, it should define the inverse
map/procedure and how it is checked, including whether exactness is algebraic or approximate, and
whether it is verified only on proxies or also with actual victim metrics.

### 7.4 Physical legality, palette, and printability

- The legal cell condition is per level/scale and per frame range:
  `r(Z) = c * p_b * f / Z >= r_min`, with `p_b = 7.71 mm`, `f = 725.01`, `r_min` provisional
  until P0. A coarse level must be legal at the farthest distance it serves; finer levels only
  where their intended frame range resolves them.
- D0/D1's deployed legal far frontier is around 4 board px cells (r15=1.49); D0 treats smaller
  cells as below the legal boundary for far service, while larger cells collapse far coverage.
  `c*`, `r_min`, and palette `K` are P0 calibration quantities; P0 has not run, so the exact
  sub-4-px legality is provisional rather than an eternal physical limit.
- Current baseline tone is continuous `[0,1]` (unit `[-0.5,0.5]`); palette K=2/K=3 appears in the
  old design document but is not active in D3a. If D2 introduces fine textures, the design must
  state the tone/quantization assumption and whether the result is still physically meaningful
  under the eventual print process.
- Fine levels can only be expected to help frames whose distance resolves them. Do not assume a
  fine level serves the whole mid band; check the legality map per frame/distance.

### 7.5 Overall-first metrics vs far preservation

- The user now wants **whole-pipeline overall effect first**; the old D2 gate (B mid +.1 or worst
  +.1, far ≥ .95 A) is not current.
- No final D2 primary end point is frozen. Historical coverage@0.3 is the primary metric; mean
  and worst-frame are report-only companions in D3, though the progress review recommends not
  using coverage alone (5–7 of 37 frames below .3, min .001–.060). D2 should propose a coherent
  overall readout and say what is primary, secondary, and gated.
- The user's original D2 concept (fine detail constrained by far-effective texture) implies far
  must remain effective. The design must specify how far is protected (hard constraint, tolerance,
  or explicit trade-off) and how that coexists with overall-first. Do not silently revert to the
  mid-first gate or silently drop far protection.
- The training/holdout split matters. D3 selection uses training frames only; holdout is scored
  but not used for selection. A D2 design should state whether it keeps that discipline and how
  validation seeds 9–12 and n≥3 seeds enter before any adopted claim.
- Because D3b had a rule loophole, gate rules should be checked against all metrics they could
  harm, not only the headline metric.

### 7.6 Anchor, seeds, and rollback under fragility

- D2 can use an existing successful far board as a starting point; the user accepts that seed
  instability is deferred. But no anchor is frozen yet. Candidate strong boards, with D3a
  all-37 numbers, include `const/seed2024` r250 (.865/.422), `deficit/seed4` r240 (.865/.415),
  `const/seed4` r290 (.838/.399), `deficit/seed2024` r170 (.811/.425). The design should state
  which anchor(s) it uses and why; do not choose after seeing D2 results.
- The user requires progress to be steady and rollbackable (“稳步向前可回退”, “逐步设计”). Its
  operational form is open: e.g. staged refinement from a frozen baseline, saved prior states,
  acceptance/rejection tests, rollback of failed changes, or something else. The design must
  define what state is saved, what can be rolled back exactly, and how the previous successful far
  behavior is found again; it need not use the assistant's rejected “ratchet” framing.
- A single-anchor mechanism result is not a graded claim. The design should state its validation
  plan and how it avoids overfitting one seed/board, while respecting the user's request to defer
  stability work.

### 7.7 Scope control

- Old D3/D4 plan treated D2 as a representation experiment: fix objective/schedule/equalisation on
  the single-scale base, vary representation only. The user's new conception may require analytic
  and optimization design; the design agent should state explicitly whether it changes objective,
  schedule, initialization, loss, or representation, and justify why each change is necessary.
  Avoid silently combining multiple unvalidated changes.
- Cross-model transfer and physical P0/P1 are out of scope for D2 design; D4 will later freeze
  digital candidates and run validation seeds, and P0 will calibrate print/capture reality.
- Both digital and physical constraints matter at representation time: D0's legal scale rule is
  not to be treated as post-hoc processing.

---

## 8. Code and artifact landscape (for later implementation)

The design agent does not need to write code. The coding team will need the design to be
implementable against the current repo. Key realities:

| item | current state |
|---|---|
| strict D3 fork | `src/opt_video_case_d3.py` — strict-deterministic mode, D3 objective options, delayed-cosine schedule, and multiscale/mixture machinery inherited from the multiscale fork. Not a D2 implementation. |
| old multiscale entry | `src/opt_video_case_multiscale.py` — old entry behind the failed mixture experiments; not the current strict D3 path. |
| B1 old script | `src/opt_video_case_video.py` — exact B1 script, kept for reproduction. |
| board assembly | `src/utils/assemble.py`: `DPABoard` supports single tensor, `levels`, per-pixel softmax mixture, `learn_mix`, `init_noise`; initializes from zeros/noise only. **No warm-start/load from an existing `_unit.npy`.** |
| config | `src/config/temporal/deeppruner.py`: default-off keys for strict determinism, lr schedule, coverage weights, distance target, equalization, `patch.leaf_size`, `n_levels`, `levels`, `mix_temp`, `learn_mix`, `init_noise`, `quant_levels`, etc. |
| conflicts | `patch.leaf_size` cannot be combined with `patch.levels` / `n_levels` (`assert` in `opt_video_case_d3.py`). Auto-derived level grids from `n_levels` may not preserve the D1 leaf (8×9). |
| checkpoints | D3 training saves exact float32 `_unit.npy` and lossy `_unit.jpg` every 10 rounds, plus per-round configs/logs/effect.csv. `_unit.npy` is the exact artifact; `_unit.jpg` is 8-bit and lossy. |
| D2 harness | No D2 launcher (`launch_d2_2gpu.sh` does not exist), no D2 result dirs, no D2 analysis code, no D2 anchor frozen. |
| D3a raw | Local: `results/temporal/scale_multiplex/D3a_strict/<run>/effect.csv` (9 files incl. repeat). Raw checkpoints/`_unit.npy` remain on the server under `D3a_strict/`. |
| D3b raw | `results/temporal/scale_multiplex/D3b_strict/` on server; local only the analysis archive. |
| D3 analysis | `results/temporal/scale_multiplex/D3_analysis/20261227-143307/` and `D3b_analysis/20261228-141121/` locally; `per_frame.csv`, `check.txt`, `comparison.csv` etc. |
| D0 tooling | `experiments/probes/scale_multiplex/d0_scale_frontier/scale_frontier.py` + `scale_frontier.SETUP.md`; `results/temporal/scale_frontier/20261211-151846/`; can render bands/envelopes/frontier and rescore. |
| old mixture results | `results/temporal/multiscale/` locally (old configs at 32×36, 200 rounds); docs status is stale relative to these runs. |
| launchers | D1/D1b/D3a/D3b launchers live in `experiments/probes/scale_multiplex/`; no D2 launcher. |
| server | `luqi@10.200.56.142`, repo `/data3/luqi/yxing/stereo_PhysicalAttack`, conda env `/data3/luqi/yxing/conda_env/dpa/bin/python`; results symlinked under server paths; raw GPU checkpoints remain there. |

Implementation implications for a D2 design (not a design itself):

- Reusing the old `patch.levels` path would likely require new code for legality per level, a
  warm-start/anchoring mechanism, and a reconstruction audit. The existing `DPABoard` does not load
  an existing successful board; a new D2 path would need that if the design starts from an
  existing artifact.
- Any new representation should preserve the exact `_unit.npy` artifacts and reproducibility
  conventions; D2 must be pre-registered and default-off where it touches shared source.
- The coding team will need a precise written specification of inputs (anchor artifact), outputs
  (boards/states), evaluation protocol, and acceptance/rollback rules before implementation.

---

## 9. Expected design deliverable

The design agent is asked to produce a **D2 design document** (not code, not a launched
experiment) that can be reviewed by the user and then implemented by the coding team. It should
cover:

1. **Goal and hypothesis.** Restate D2 in the user's terms: starting from an existing
   far-effective texture, fine-grained decomposition/refinement with inverse reconstruction,
   progressive and rollbackable progress, overall-effect first, and no repetition of the failed
   weighted superposition. State clearly what is being tested and what is out of scope.
2. **Precise definitions.** Define “decomposition”, “inverse reconstruction”, “far preservation”,
   and the relevant distance/observation operator. Resolve the 10 m/15 m intuition and the
   difference between algebraic equality, observation consistency, and victim-level far metrics.
   Say whether exactness is claimed or approximate, and how it is audited.
3. **Representation and anchoring.** Specify the object(s) optimized, their resolution/grids,
   tone/palette treatment, how the existing successful baseline enters (anchor/frozen
   initializer/constraint), what remains free, and how the representation avoids the old mixture's
   failure modes.
4. **Analytic formulation.** Present any scale/legality relations, per-distance observation
   operators, reconstruction constraints, parameterization/initialization, and structural
   regularizers. Make the math explicit enough to implement and test.
5. **Optimization and schedule.** Specify objective/loss, initialization, optimizer/lr/schedule,
   what is frozen/learned, and how the design isolates D2 from D3's closed objective/schedule loop.
   If more than one change is required, justify why and propose factorial/ablation controls.
6. **Staged/rollback protocol.** Define what is saved, what constitutes one stage/step, how
   acceptance or rejection works, and how rollback is exact or bounded. Explain how the previous
   successful far behavior is preserved throughout; if the design is not stagewise, explain how
   the user's progressive/rollback requirement is satisfied.
7. **Experimental design.** Baseline/anchor, arms and necessary controls (including controls that
   separate extra capacity from the proposed mechanism), seeds, train/holdout/validation usage,
   compute budget, and what will be run first. A negative or null result must be interpretable.
8. **Metrics and gates.** Overall-first primary endpoint(s), mean/worst/coverage@0.5 companions,
   far-protection guard, mid/near/distance profiles, and rules against loopholes. State explicitly
   what counts as success, partial success, negative, and when to stop or roll back. Do not simply
   reuse the old D2 mid +.1 gate.
9. **Falsifiable predictions and risks.** What outcome would falsify the core hypothesis? Which
   failure modes from the prior mixture could recur, and how would the design detect them? Include
   an honest assessment of why this design is not just another weighted multiscale superposition.
10. **Implementation requirements and open questions.** A short list of what the coding team must
    build, plus decisions that need user input before freezing.

The design need not follow the assistant's rejected proposals. Its quality is judged by whether it
addresses the user's stated concept, the accumulated evidence, the physical/legality constraints,
and the failure history above.

---

## 10. Open questions

### 10.1 Questions that may need user decisions

1. Is “inverse reconstruction” meant to be an exact algebraic invertible decomposition, an
   observation-consistency constraint with tolerance, or a staged rollback/provenance property?
2. Is the “10 m downsampled = 15 m” statement a hard design constraint or an illustration of the
   intended analysis? If hard, what exact operator/tolerance is acceptable?
3. Which successful baseline board(s) should anchor D2? One dev anchor for mechanism, or matched
   anchors across dev seeds? How should validation seeds 9–12 be used?
4. Under overall-first, what trade-off between overall effect and far degradation is acceptable?
   Is far a hard constraint, a tolerance, or just a reported profile?
5. Is D2 still required before D4/P0, or can it be time-boxed/optional if the successful baseline is
   already sufficient for the overall pipeline?
6. Does D2 have permission to change objective/schedule/initialization, or should it keep D3's
   closed constant-lr recipe and vary representation only?
7. What is the acceptable GPU/time budget for D2, and is a negative result acceptable to stop and
   move to D4/P0?
8. Does “progressive and rollbackable” require stage-by-stage acceptance/rollback from one
   successful anchor, or can a design be staged in another way (e.g. ablation ladder, checkpoints)
   while still preserving the baseline effect?

### 10.2 Questions the design agent should answer in its document

- What is decomposed, what is reconstructed, and what is held invariant?
- What is the exact role of distance/scale? How do per-frame legality and per-frame far observation
  enter the design and evaluation?
- How does the design avoid the failure of jointly learned per-pixel multiscale weights?
- What are the controls that distinguish the proposed mechanism from “more parameters”, “just
  fine-tuning”, or “different optimization noise”?
- What is the primary overall readout and far guard, and why are they not a new mid-first gate?
- How would the design detect that the premise is false (e.g. mid/near cannot improve without
  losing far, or the baseline is already locally saturated)?
- What can be implemented with the current codebase, and what new code is required?

---

## 11. Evidence map

| path | contents |
|---|---|
| [`progress_review_20261228.md`](../reviews/progress_review_20261228.md) | current whole-project status after D3 closure; archive paths; overall-first reorientation |
| [`video_attack_design.md`](../foundations/video_attack_design.md) | original design hypotheses, fixed settings, stage plan, guardrails; some D2 assumptions are historical |
| [`D2_multiscale_decoupling.md`](D2_multiscale_decoupling.md) | active D2 v0.3 three-stage mid-level plan with post-existence Stage 1.5 base-selection gate; LR pilot results; old v0.1 training protocol and A/B/C plan archived in git history |
| [`03a_protocol.md`](stage1/03a_protocol.md) | approved D2 Stage 1 protocol (v0.2.1): graft, scale/visibility scan, inheritance attribution, anchor control; readouts, decision logic and settings-to-freeze list |
| [`03f_probe_c_settings.md`](stage1/03f_probe_c_settings.md) | Probe C settings/result: inherited vs free/flat-coarse/free-random attribution; actual-far 2x2-block observation operator; far-detail RMS tolerance 0.50; static-screen compatibility signal (existence reopened 2026-12-30; Stage 1.5 on hold) |
| [`D3_trajectory_objective.md`](../history/D3_trajectory_objective.md) | D3a/D3b protocols, results, closure; baseline numbers and objective/schedule conclusions |
| [`D0_scale_frontier.md`](../history/D0_scale_frontier.md) | D0 envelope/frontier evidence and C1 flags |
| [`D1_legal_envelope.md`](../history/D1_legal_envelope.md) | D1/D1b base, B1 vs B2, far/mid/near findings |
| [`../multiscale_mixture.md`](../../background/multiscale_mixture.md) | ABA-derived per-pixel softmax multiscale mixture design; prior failed route |
| [`../far_range_design.md`](../../background/far_range_design.md) | far-range diagnosis; §6 explicitly warns about free per-pixel weights memorizing frames |
| [`../bandwidth_cap_experiments.md`](../../background/bandwidth_cap_experiments.md), [`../bandwidth_cap_design.md`](../../background/bandwidth_cap_design.md) | detail cap / bandwidth evidence; capping is necessary not sufficient; fine detail not required for digital level |
| [`../patch_scale_design.md`](../../background/patch_scale_design.md) | earlier scale/printability and resolution reasoning |
| `results/temporal/scale_frontier/20261211-151846/` | canonical D0 frontier (`check.txt`, `frontier.csv`, `per_frame.csv`, `summary.csv`) |
| `results/temporal/scale_multiplex/D3_analysis/20261227-143307/` | D3a analysis (`selection.csv`, `per_frame.csv`, `check.txt`, etc.); baseline split numbers |
| `results/temporal/scale_multiplex/D3b_analysis/20261228-141121/` | D3b pair comparison and prefix/onset check |
| `results/temporal/scale_multiplex/D3a_strict/` | local D3a effect CSVs (raw checkpoints on server) |
| `results/temporal/multiscale/` | old multiscale run outputs (A_single, B_frozen, C_learned, MULTI_L4/L6); old configs, 200 rounds |
| `experiments/probes/scale_multiplex/` | D0/D1/D3 launchers and analysis scripts; no D2 launcher |

**User messages:** the verbatim statements in §3 are reproduced from the current conversation; they
are not stored in the repo. If there is any conflict between this brief's summaries and the user's
words in §3, the user's words and the user's eventual design decisions take precedence.
