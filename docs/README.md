# Project documentation map

This page is the entry point to `docs/`. The repository is now organised around one active
research line and one background/history block.

## Current priority (2026-12-31)

**Read [`scale_multiplex/00_scale_channel_existence_review.md`](scale_multiplex/00_scale_channel_existence_review.md)
and [`scale_multiplex/foundations/legibility_and_route_analysis.md`](scale_multiplex/foundations/legibility_and_route_analysis.md) first.**

The completed D2 Stage 1 is a **static compatibility screen on fixed r250**, not a reliable
existence test for scale multiplex. The existence question is now expressed as **two sequential
gates**: **Gate A** asks whether the old-logic H-like success is genuinely scale-compositional
(forward-only on existing H/P/B0/B1 assets: decomposition, crossover, single-scale sufficiency);
**Gate B** asks whether it can be realized as a **distance-robust**, DepthVanish-prior-compatible
texture. **Stage 1.5 base selection is on hold**; no new experiment has been implemented from
this review. Separately, a bounded old-logic probe
([coarse-anchored G1 refinement](scale_multiplex/d2/oldlogic_coarse_anchored_refinement.md)) is
complete and archived at user direction: H (far hinge) is a positive old-logic **digital
witness**, P (parent-only) is negative; it side-provides a multiplex success possibility, but is
not adoption, not physical/distance-robustness evidence, and does not replace Gates A/B. Its
assets are reused only as forward-only Gate A stimuli. The clarified physical-deployment
definition and DepthVanish priors are in
[`scale_multiplex/foundations/distance_robustness_and_depthvanish_priors.md`](scale_multiplex/foundations/distance_robustness_and_depthvanish_priors.md).

**Legibility update (2026-12-31).** The user clarified "high legibility" as clear, spatially
clustered, high-contrast visible纹路 with few grey transition zones — `bandwidth` r100-style
near-binary textures, not strict K=2; entropy/TV are means, not the requirement. High legibility
is now a **primary target**, not only a downstream Gate B prior; H/CAP81/B1 are **not** legibility
witnesses. The route analysis compares optimization-only, far-anchor + clarity rebuild, and
clarity-constrained envelope/curriculum, and lists the settings that must be discussed and
frozen. It stays within the current **32×45/N=4 scale-multiplex line**; `bandwidth` r100 is a
visual reference only, not an anchor source or geometry switch. **Protocol v1 froze the
default settings; the Route 1b default packet has now run and is negative for high legibility;
the naive scan was aborted/incomplete. The Route 1b algebraic-block-mean line is archived and
superseded; the observation-consistency route is now the active scale-multiplex design (A/B/C
stages accepted, concrete constraints/optimization under discussion); Stage 1.5 remains
on hold.**
Protocol v1 (Stage 0 audit + default Route 1b + bounded naive sensitivity scan) is in
[`scale_multiplex/d2/legibility_stage0_route1_protocol.md`](scale_multiplex/d2/legibility_stage0_route1_protocol.md);
the defaults are frozen; **Stage 0 is complete** (no clear K-tone candidate; S6 skipped; see
[`scale_multiplex/d2/legibility_stage0_result.md`](scale_multiplex/d2/legibility_stage0_result.md)).
**Route 1b default result:** R1b/C0 fail far; R1a is far-safe and mid-positive but G0 unchanged
and not visually clear; scan incomplete (S2 teardown exit 134 killed siblings). See
[`scale_multiplex/d2/legibility_route1b_result.md`](scale_multiplex/d2/legibility_route1b_result.md).
The **active scale-multiplex route** is camera far-observation consistency; the user confirmed
the design choices on 2026-12-31 (camera-sampled far image only; 8×9 coarse grid derived from
the far reference; primary anchor B0 r250, rule-based early far-preserving anchor candidate
r210 and user-requested r140 onset/trade-off anchor; full 32×45 fine variable; exact/tolerance
after audit). **Stage A is implemented (CPU core + server runner + self-tests); the local
anchor audit is done and the full server operator/victim run is pending**; Stage B/C are gated
plans. See
[`scale_multiplex/redesign/README.md`](scale_multiplex/redesign/README.md),
[`observation_consistency_design.md`](scale_multiplex/redesign/observation_consistency_design.md),
[`stage A`](scale_multiplex/redesign/stage_a/protocol.md),
[`stage A implementation`](scale_multiplex/redesign/stage_a/implementation.md),
[`stage B`](scale_multiplex/redesign/stage_b/protocol.md),
[`stage C`](scale_multiplex/redesign/stage_c/protocol.md).

## Directory layout

```
docs/
  README.md                       # this page
  background/                     # pre-Dec-11 / historical evidence lines, concepts, old routes
    README.md
    baseline_regression/          # early reproducibility/baseline investigation
    far_range_experiments/        # Dec-4/5 far-range experimental line
    faithful_forward.md
    far_range_design.md
    bandwidth_cap_design.md
    bandwidth_cap_experiments.md
    patch_scale_design.md
    frame_equalization.md
    multiscale_mixture.md
    reproducibility_calibration.md
  scale_multiplex/                # active line (D0 -> D1 -> D3 -> D2 -> D4/P0/P1)
    README.md                     # active programme map and current status
    00_scale_channel_existence_review.md
    foundations/                  # physical/design foundations for the active line
      distance_robustness_and_depthvanish_priors.md
      legibility_and_route_analysis.md
      resolution_edge_and_fragility.md
      video_attack_design.md
    history/                      # completed earlier stages
      D0_scale_frontier.md
      D1_legal_envelope.md
      D3_trajectory_objective.md
    d2/                           # D2 plan, background brief, Stage 1 protocol/settings/results
      D2_multiscale_decoupling.md
      D2_design_brief_20261228.md
      legibility_stage0_route1_protocol.md
      legibility_stage0_result.md
      legibility_route1b_settings.md
      legibility_route1b_result.md
      oldlogic_coarse_anchored_refinement.md
      stage1/
        03a_protocol.md
        03b_step0_probe_a_settings.md
        03c_probe_b_g2_settings.md
        03d_probe_b_confirm_settings.md
        03e_probe_b_amend_settings.md
        03f_probe_c_settings.md
    redesign/                    # active observation-consistency route; confirmed design, Stage A implemented, server run pending
      README.md
      observation_consistency_design.md
      stage_a/protocol.md
      stage_a/implementation.md
      stage_b/protocol.md
      stage_c/protocol.md
    next_stages/                  # planned D4/P0/P1
      D4_digital_freeze.md
      P0_print_capture_calibration.md
      P1_physical_verification.md
    decisions/
      P2_decision_tree.md         # decision tree + append-only decision log
    reviews/
      progress_review_20261228.md
      session_handoff_20261224.md
      optimization_fragility_backlog.md
    env/README.md
```

## Recommended reading order

1. [`scale_multiplex/00_scale_channel_existence_review.md`](scale_multiplex/00_scale_channel_existence_review.md)
   — current two-gate existence logic (Gate A mechanism, Gate B distance-robust realization)
   and why Stage 1.5 is paused.
2. [`scale_multiplex/foundations/legibility_and_route_analysis.md`](scale_multiplex/foundations/legibility_and_route_analysis.md)
   — high-legibility target and three-route comparison within the current line (rationale for
   the frozen protocol).
3. [`scale_multiplex/README.md`](scale_multiplex/README.md) — active programme map and status.
4. [`scale_multiplex/foundations/video_attack_design.md`](scale_multiplex/foundations/video_attack_design.md)
   and [`resolution_edge_and_fragility.md`](scale_multiplex/foundations/resolution_edge_and_fragility.md)
   — design problem and physical constraints.
5. [`scale_multiplex/foundations/distance_robustness_and_depthvanish_priors.md`](scale_multiplex/foundations/distance_robustness_and_depthvanish_priors.md)
   — physical deployment as distance robustness and the DepthVanish naive priors.
6. [`scale_multiplex/history/D0_scale_frontier.md`](scale_multiplex/history/D0_scale_frontier.md),
   [`D1_legal_envelope.md`](scale_multiplex/history/D1_legal_envelope.md),
   [`D3_trajectory_objective.md`](scale_multiplex/history/D3_trajectory_objective.md)
   — completed evidence that the existence review builds on.
7. [`scale_multiplex/d2/D2_multiscale_decoupling.md`](scale_multiplex/d2/D2_multiscale_decoupling.md)
   and [`d2/stage1/`](scale_multiplex/d2/stage1/) — D2 plan and the completed Stage 1 static
   screen (protocol, settings, results).
8. [`scale_multiplex/d2/oldlogic_coarse_anchored_refinement.md`](scale_multiplex/d2/oldlogic_coarse_anchored_refinement.md)
   — completed/archived old-logic probe: coarse-anchored G1 mid refinement with/without far
   hinge (H positive, P negative; side evidence for multiplex possibility; not physical; assets
   reused only as forward-only Gate A stimuli).
9. [`scale_multiplex/reviews/progress_review_20261228.md`](scale_multiplex/reviews/progress_review_20261228.md)
   and [`scale_multiplex/decisions/P2_decision_tree.md`](scale_multiplex/decisions/P2_decision_tree.md)
   — earlier whole-project review and decision history.
10. [`background/README.md`](background/README.md) — pre-Dec-11 context, failed routes and
   supporting evidence.

## Reading conventions

- Stage documents keep their pre-registered decision rules and results in one place; later
  status notes point to the authoritative review/decision document rather than rewriting history.
- Historical paths in `git show <rev>:<old-path>` references are intentionally left unchanged.
- Experiment scripts live in `experiments/probes/`, not under `docs/`; see
  [`../experiments/README.md`](../experiments/README.md).
