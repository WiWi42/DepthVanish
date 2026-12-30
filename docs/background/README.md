# Background and historical evidence

This directory collects the material that predates or sits outside the active
scale-multiplex programme. It is background/evidence, not the current plan. The active line is
in [`../scale_multiplex/README.md`](../scale_multiplex/README.md); start with
[`../scale_multiplex/00_scale_channel_existence_review.md`](../scale_multiplex/00_scale_channel_existence_review.md)
for the current existence question.

## What is here

| path | contents |
|---|---|
| [`baseline_regression/`](baseline_regression/README.md) | early baseline reproducibility investigation and environment notes (Dec 2026; references historical runs) |
| [`far_range_experiments/`](far_range_experiments/README.md) | Dec-4/5 far-range experimental line: diagnostics, texture/optimization notes, Batch 2 transfer matrix, reframing and roadmap; the direct antecedent of D0/D1 |
| [`far_range_design.md`](far_range_design.md) | earlier far-range goal/design record |
| [`faithful_forward.md`](faithful_forward.md) | why point sampling overstates far effect; area-integration/PSF geometry record |
| [`bandwidth_cap_design.md`](bandwidth_cap_design.md), [`bandwidth_cap_experiments.md`](bandwidth_cap_experiments.md) | texel-pitch cap experiments and design reasoning; Batch 0/1 |
| [`patch_scale_design.md`](patch_scale_design.md) | the `u_px` / tile-width / distance-window invariant and printability reasoning |
| [`frame_equalization.md`](frame_equalization.md) | per-frame gradient norm imbalance and frame equalisation rationale |
| [`multiscale_mixture.md`](multiscale_mixture.md) | the earlier weighted/learned per-pixel multiscale mixture route (failed; see the D2 design brief for its outcome) |
| [`reproducibility_calibration.md`](reproducibility_calibration.md) | historical run-to-run decorrelation and the sampling rule |

## How to read it

- These notes are retained because the active existence review reuses their physical facts and
  failure history, especially D0's envelope/detail results and the earlier multiscale failure.
- Where a historical note says "current" or gives a status, read it as the state at its own date;
  the active status is always in `docs/scale_multiplex/README.md` and
  `docs/scale_multiplex/00_scale_channel_existence_review.md`.
- `far_range_experiments/` and `baseline_regression/` are complete earlier lines, not part of
  the active scale-multiplex stage sequence.
