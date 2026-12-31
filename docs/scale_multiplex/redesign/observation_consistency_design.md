# Scale multiplex — observation-consistency route (active design)

**Status (2026-12-31).** **Active scale-multiplex experimental route; design confirmed by the
user, Stage A prepared for implementation but not yet implemented or run.** The three-stage
archive is in [`stage_a/protocol.md`](stage_a/protocol.md),
[`stage_b/protocol.md`](stage_b/protocol.md) and [`stage_c/protocol.md`](stage_c/protocol.md);
the decision index and derived numbers are in [`README.md`](README.md). Route 1b and its naive
scan are archived and superseded ([postmortem](../d2/legibility_route1b_result.md)). No
training may start before Stage A passes.

---

## 1. Why the previous line is superseded

Route 1b enforced:

- exact algebraic parent readback: the area-weighted average of the four fine cells in each
  coarse cell equals the coarse value;
- a one-sided far hinge relative to B0;
- a soft clarity loss.

The default packet was negative for the intended goal: trainable-G0 arms R1b and C0 failed far
at every checkpoint; the only far-safe arm, R1a, froze G0 and left the grey coarse layout
unchanged. A far hinge is a response-level penalty, not an observation-invariant constraint;
old-logic P and Stage 1 Probe C both show that exact block means can still leak far. Those
experiments therefore do not answer the intended question.

The user's statement of the goal:

> Fine values inside a coarse unit may be optimized, provided that the coarse unit result
> computed through the camera sampling process remains unchanged as distance changes. Just as
> different sharp images may blur to the same out-of-focus image, the map from fine detail to
> far observation is many-to-one.

This is an **observation-consistency / approximate-nullspace** problem. The route is built
around that definition, not around algebraic block means.

---

## 2. Confirmed core definition

Let `u ∈ R^{1440}` be the full 32×45 design unit and let `u0` be the frozen anchor. Let
`A_far` be the **camera-sampled far observation operator**:

- 12 training far frames `270–276, 281–285`, both left/right views; actual deployment
  homographies; `area_samples=4` midpoint area sampling; fully board-covered interior only;
  4×4 tiling folded to the 32×45 unit;
- **one row per native far camera pixel** (no arbitrary far-pixel block `b`).

The target is the anchor's far observation `g0 = A_far u0`; a candidate's far observation is
`g = A_far u`. The mechanism constraint is `g = g0` in the exact case or within a frozen
tolerance in the approximate case:

```text
RMS_far(u) = ||A_far (u − u0)||_2 / sqrt(M)
rho(u)     = ||A_far (u − u0)||_2 / ||A_far u0||_2
```

The **coarse unit** is the base perceptible cell at the far reference distance: at 15 m
(14.5 m gives the same grid) it is a 4×5 design-px cell, giving the derived **8×9 coarse grid**
per unit. It is **not** an algebraic design-grid averaging constraint; the fine values inside
each coarse cell are the 20 design pixels, and any pattern within the tolerance is allowed.
The 8×9 grid is used for anchor interpretation, per-coarse-unit residual diagnostics and
clarity panels; the constraint is checked on the full far observation vector.

`u` is the full 32×45 unit: no forced 8×9/16×18 zero-mean parameterization. The victim's far
response is **not** the training constraint (the downstream model is unknown); it is an
independent validation. A far-response hinge may be used only as a secondary guard after the
image-space constraint.

---

## 3. Confirmed user decisions (2026-12-31)

| # | choice | confirmed decision |
|---|---|---|
| 1 | observation object | camera-sampled far image (`A_far`), not the downstream victim response; victim far response is validation only |
| 2 | coarse-unit resolution | derived from the far reference distance and prior camera/texture-granularity analysis: 4×5 design-px cells → **8×9 grid per unit** (at 15 m / 14.5 m); no manually chosen far-pixel block |
| 3 | anchor | primary **B0 r250**; rule-based early anchor candidate **r210** (five-seed CRN confirmed in Stage A); plus the user-requested **r140 onset anchor** (where the far effect visibly starts to rise) as a separate onset/trade-off branch |
| 4 | variable | **full 32×45 unit**; no algebraic parent-mean relation; 8×9/16×18 audit/visualization only |
| 5 | exact vs tolerance | Stage A rank/nullspace audit first; if exact nullspace is trivial, audit the pre-registered relative-RMS tolerance ladder and freeze one value before Stage B |
| 6 | clarity | visual clarity primary; TV/entropy, soft 2/3-tone palette and structured clear-pattern targets admissible; no strict K=2 requirement |
| 7 | geometry/attack | keep current 32×45 / N=4 / B0 / area4 / 11 mid frames / one-unit-width target for Stage A and minimal Stage B |

The full rationale, derivation and numbers are in [`README.md`](README.md).

---

## 4. Core formulas

**Exact consistency.** `A_far (u − u0) = 0`. If the nullspace basis is `Z` (1440×k),
`u = u0 + Z z`; if `k = 0` only `u = u0` is exact and tolerance is required.

**Tolerance projection.** For a proposed board `t`, solve

```text
min_u ||u − t||_2²   subject to   ||A_far (u − u0)||_2 <= eps * sqrt(M)
```

With SVD `A_far = U S Vᵀ`, the minimum-change solution is

```text
u(lambda) = u0 + V diag(1 / (1 + lambda sigma_i²)) Vᵀ (t − u0)
```

with `lambda >= 0` found by bisection to hit the tolerance; if `t` is already inside, `lambda=0`.
The box `u ∈ [−0.5, 0.5]` is enforced jointly by alternating projection (or Dykstra); the
final residual and box feasibility are checked. Stage A's pre-registered relative ladder is
`rho ∈ {0.01, 0.02, 0.05, 0.10, 0.20}`; one value is frozen after Stage A.

**Stage B objective.**

```text
minimize   L_mid(u) + lambda_clar * L_clarity(u) + lambda_vfar * L_vfar(u)
subject to u in C_far  and  u in [-0.5, 0.5]^{1440}
```

`L_mid` is the archived equalised 11-frame mid attack loss with the one-unit-width target; no
far data loss, no near gradient, holdout report-only. `L_clarity` is optional (light
full-resolution TV + binary entropy by default, soft palette or structured initialization as
alternatives). `L_vfar` is an optional one-sided far-response guard in dedicated arms only.
Frozen Stage A inputs, optimizer defaults and the minimal arm set are in
[`stage_b/protocol.md`](stage_b/protocol.md).

---

## 5. Anchors

- **Primary — B0 r250:** D3a strict `const/seed2024` r250, SHA-256
  `47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2`; piecewise constant on
  8×9. Five-seed far c03 1.000 / mean .4359 / min .3121; mid c03 .7273 / mean .3405; overall
  c03 .8966 / mean .4377.
- **Early anchor — by rule:** the earliest checkpoint on the same D3a strict const/seed2024
  trajectory meeting the full far-preserved rule under five-seed CRN. On the available
  single-seed curve, r200 is the first absolute-guard checkpoint but fails the relative
  far-c03/margin-floor clauses; **r210** is the first full far-preserved checkpoint
  (c03 1.000, mean .435, min .315) and is the provisional early anchor. Stage A verifies
  r200/r210 and freezes the earliest passing unit; if none earlier passes, the early-anchor
  branch is dropped. r210 and r200 (baseline check) are now available locally in the downloaded
  D3a strict checkpoint set.
- **User-requested onset anchor — R140:** added at the user's request after visual inspection
  of the far-effect curve (far effect visibly starts to rise at r140). Single-seed far c03
  .667 / mean .355 / min .207; it does not satisfy the full far-preserved rule and is a
  separate onset/trade-off branch. Stage A evaluates R140 at the same frozen tolerance as B0;
  final adoption still requires the full B0-reference far-preserved rule. Local clarity audit
  and contact sheets are in `results/temporal/scale_multiplex/oc_route/stage_a/anchor_audit/`.
- **Controls:** H r060 (far-safe/mid-effective old logic), P r060 (far-leaking old logic),
  B0, R140/R210/R200 baselines.

---

## 6. Staged plan and archive status

| stage | question | status | document |
|---|---|---|---|
| **Stage A** — forward-only observation audit | is there non-trivial fine detail consistent with the far camera observation, far-victim-safe and visually clearer than the anchor? What rank/nullspace and smallest viable tolerance? | **implemented (CPU core + server runner + self-tests); local anchor audit done; server operator/victim run pending** | [`stage_a/protocol.md`](stage_a/protocol.md), [`stage_a/implementation.md`](stage_a/implementation.md) |
| **Stage B** — minimal training proof | inside the frozen far-consistent set, can full-unit mid optimization (and clarity) succeed with far victim safety? Is a secondary far guard needed? | **gated plan archived; not started** | [`stage_b/protocol.md`](stage_b/protocol.md) |
| **Stage C** — extension | anchor/legibility trade-off, clarity styles, multi-distance/scale, robustness and later physical/cross-model tests | **outline archived; not started** | [`stage_c/protocol.md`](stage_c/protocol.md) |

Stage A go/no-go and tolerance freeze rules are in
[`stage_a/protocol.md`](stage_a/protocol.md) §7; Stage B entry and selection rules are in
[`stage_b/protocol.md`](stage_b/protocol.md) §7. Stage B starts only after Stage A GO and
user visual review.

---

## 7. Metrics and selection

- **Far observation consistency:** `RMS_far`, `rho`, per-frame/view residual, per-coarse-unit
  residual maps (8×9), and exact rank/nullspace diagnostics; primary axis new to this route.
- **Far victim safety:** existing far guard and far-preserved rule, relative to the anchor
  used; no hinge in Stage A, hinge only in dedicated Stage B guard arms.
- **Mid:** existing mid mean/c03/failing-frame rule, paired to the anchor (B0-relative also
  reported); near report-only; holdout never selects.
- **Clarity:** user visual review primary; quantitative clarity panel at full 32×45 (and
  diagnostic 16×18/8×9); no design-grid block-mean proxy as a gate.
- **Selection:** far observation consistency within frozen tolerance + far victim safety +
  overall-ok + mid-positive + user visual clarity; holdout report-only.

---

## 8. What is retained and what is retired

**Retained:** B0 r250 anchor; H r040/r060 and P r060 controls; D0/D1/D3 distance/scale facts;
faithful renderer, deployment geometry, area4, evaluator, five-seed CRN, report tooling;
Stage 1 Probe C actual-far observation operator and tolerance formulation; Stage 0 negative
warning on post-hoc K-tone quantization.

**Retired / archived:** Route 1b as a scale-multiplex mechanism test and its default/scan;
the algebraic G0/G1 block-mean readback as a hard constraint; the assumption that
"coarse=far, fine=mid" is a law; the old 10-arm scan; S6 / clear-G0 initialization; manual
far-pixel block `b` and design-grid coarse averaging as the observation.

---

## 9. Immediate next actions

1. Run **Stage A** on the server: build the native far-pixel operator, measure rank/nullspace
   on the full 32×45 unit, audit the pre-registered tolerance ladder with structured clear
   targets, forward-evaluate B0/R140/R210 anchors and controls, and freeze operator, anchor
   and tolerance if GO. The runner, self-tests, local anchor audit and launcher are implemented
   ([implementation record](stage_a/implementation.md)).
2. Review the Stage A report and contact sheets; fill the visual review if the technical gate
   passes. Do not start Stage B training or Stage C before that.
3. No resumption of the old Route 1b scan.
