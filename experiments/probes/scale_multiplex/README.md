# Scale-multiplex experiment scripts

Scripts are grouped by the stage they belong to. Results stay under
`results/temporal/scale_multiplex/`; documentation is under `docs/scale_multiplex/`.

> **Current status (2026-12-30):** the completed D2 Stage 1 is a **static compatibility
> screen**; scale-multiplex existence has been re-expressed as two gates (Gate A mechanism,
> Gate B distance-robust realization) and **Stage 1.5 is on hold**. The two-gate protocol has
> **not** been frozen and no new implementation exists. A bounded **old-logic** probe has completed
> (`launch_d2_oldlogic.sh`, see
> [`docs/scale_multiplex/d2/oldlogic_coarse_anchored_refinement.md`](../../../docs/scale_multiplex/d2/oldlogic_coarse_anchored_refinement.md)).
> Formal report: H positive, P negative; archived at user direction, no immediate follow-up;
> single-base digital signal, not adoption and not physical/distance-robustness evidence.
> See
> [`../../../docs/scale_multiplex/00_scale_channel_existence_review.md`](../../../docs/scale_multiplex/00_scale_channel_existence_review.md).
>
> **Update (2026-12-31):** the high-legibility target was clarified and a three-route analysis
> (optimization-only, far-anchor + clarity rebuild, clarity-constrained envelope) was recorded.
> Protocol v1 freezes the default Stage 0 / Route 1b / naive-scan settings. **Stage 0 is
> complete** (no clear K-tone candidate; S6 skipped; see
> [`../../../docs/scale_multiplex/d2/legibility_stage0_result.md`](../../../docs/scale_multiplex/d2/legibility_stage0_result.md)).
> **Route 1b default packet has run and is negative; the naive scan was aborted/incomplete;
> the algebraic G0/G1 block-mean line is archived and superseded.**
> Result/postmortem: [`../../../docs/scale_multiplex/d2/legibility_route1b_result.md`](../../../docs/scale_multiplex/d2/legibility_route1b_result.md).
> **Active scale-multiplex route:** camera far-observation consistency, with user-confirmed
> design choices (camera-sampled far image constraint; derived 8×9 coarse grid at 15 m;
> B0 r250 + rule-based early far-preserving anchor candidate r210 + user-requested r140
> onset/trade-off anchor; full 32×45 fine variable; exact/tolerance after audit).
> **Stage A is implemented (CPU core + server runner + self-tests); the local anchor audit is
> done and the full server operator/victim run is pending**; Stage B/C are gated.
> Route index: [`../../../docs/scale_multiplex/redesign/README.md`](../../../docs/scale_multiplex/redesign/README.md);
> protocols: [`stage A`](../../../docs/scale_multiplex/redesign/stage_a/protocol.md),
> [`stage B`](../../../docs/scale_multiplex/redesign/stage_b/protocol.md),
> [`stage C`](../../../docs/scale_multiplex/redesign/stage_c/protocol.md),
> [implementation record](../../../docs/scale_multiplex/redesign/stage_a/implementation.md).
> Stage 0:
> `d2_scale_multiplex/d2_legibility_stage0.py`, launcher `launch_d2_stage0.sh`, CPU self-tests
> `d2_legibility_stage0_selftest.py`. Route 1b/scan: `d2_legibility_report.py`,
> `d2_legibility_selftest.py`, `launch_d2_legibility.sh`, plus the `g0g1` board/trainer branch.
> Exact per-arm settings: [`../../../docs/scale_multiplex/d2/legibility_route1b_settings.md`](../../../docs/scale_multiplex/d2/legibility_route1b_settings.md). See
> [`../../../docs/scale_multiplex/d2/legibility_stage0_route1_protocol.md`](../../../docs/scale_multiplex/d2/legibility_stage0_route1_protocol.md).

| stage folder | scripts / launchers | corresponding docs |
|---|---|---|
| `d0_scale_frontier/` | `scale_frontier.py`, `scale_frontier.SETUP.md` | `docs/scale_multiplex/history/D0_scale_frontier.md` |
| `d1_legal_envelope/` | `d1_robustness.py`, `d1_robustness.SETUP.md`, `launch_d1_2gpu.sh`, `launch_d1b_2gpu.sh` | `docs/scale_multiplex/history/D1_legal_envelope.md` |
| `d2_scale_multiplex/` | D2 v0.1 preflight/pilot: `d2_grid_selftest.py`, `d2_preflight.py`, `launch_d2_preflight.sh`, `launch_d2_lr_pilot.sh`; Stage 1 runner/self-tests/launcher: `d2_stage1_probe.py`, `d2_stage1_*_selftest.py`, `d2_stage1_probe_c_selftest.py`, `launch_d2_stage1.sh`; old-logic probe: `d2_oldlogic_selftest.py`, `d2_oldlogic_report.py`, `launch_d2_oldlogic.sh` | `docs/scale_multiplex/d2/D2_multiscale_decoupling.md`, `docs/scale_multiplex/d2/stage1/`, `docs/scale_multiplex/d2/oldlogic_coarse_anchored_refinement.md` |
| `d2_scale_multiplex/` (Stage 0 legibility) | `d2_legibility_stage0.py`, `d2_legibility_stage0_selftest.py`, `launch_d2_stage0.sh` | `docs/scale_multiplex/d2/legibility_stage0_route1_protocol.md` |
| `d2_scale_multiplex/` (Route 1b legibility) | `d2_legibility_report.py`, `d2_legibility_selftest.py`, `launch_d2_legibility.sh`; trainer `src/opt_video_case_d2.py` + `src/utils/d2_{legibility,clarity,hierarchy}.py` | `docs/scale_multiplex/d2/legibility_route1b_settings.md`, `docs/scale_multiplex/d2/legibility_stage0_route1_protocol.md` |
| `oc_route/` (Stage A observation-consistency audit) | `d2_oc_stage_a.py`, `d2_oc_stage_a_selftest.py`, `launch_d2_oc_stage_a.sh`; core `src/utils/d2_oc.py` | `docs/scale_multiplex/redesign/stage_a/protocol.md`, `docs/scale_multiplex/redesign/stage_a/implementation.md` |
| `d3_trajectory_objective/` | `d3_analyze.py`, `d3a_control_gate.py`, `d3b_analyze.py`; D3/D3a/D3b/reproducibility/strictness launchers | `docs/scale_multiplex/history/D3_trajectory_objective.md` |

## Notes

- All stage Python scripts compute the repository root as
  `Path(__file__).resolve().parents[4]`; `d3b_analyze.py` uses `SCRIPT_DIR.parents[3]`.
- Launchers use the default server repo `/data3/luqi/yxing/stereo_PhysicalAttack` (override
  with `REPO=...`) and relative `experiments/probes/scale_multiplex/...` paths from that root.
- Stage 1 results live at `results/temporal/scale_multiplex/D2/stage1/<step>/`; the current
  completed run is `probe_c/` (with `probe_b_g2/`, `probe_b_confirm/`, `probe_b_amend/`,
  `probe_a/`, `step0/`).
- The historical flat-folder paths before 2026-12-30 are retained in `git show <rev>:...`
  references in docs; use the table above for current paths.
- **Do not add new implementations from the existence review until its protocol is frozen.**
