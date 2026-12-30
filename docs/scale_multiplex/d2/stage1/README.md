# D2 Stage 1 — protocol, settings and results

This folder contains the completed **Stage 1 static compatibility screen** on the fixed r250
base. It is retained as the historical protocol/settings/result record.

> **Current status (2026-12-30):** Stage 1 is a **static compatibility screen**, not a settled
> existence verdict for scale multiplex. The existence question has been reopened and
> **Stage 1.5 base selection is on hold**. Read
> [`../../00_scale_channel_existence_review.md`](../../00_scale_channel_existence_review.md)
> before using these results for any next-step decision.

## Reading order

| document | contents |
|---|---|
| [`03a_protocol.md`](03a_protocol.md) | approved Stage 1 protocol; questions, probe suite, decision logic, pre-registration record, execution notes |
| [`03b_step0_probe_a_settings.md`](03b_step0_probe_a_settings.md) | Step 0 reference/parity settings and Probe A (known-effective G1/G1+G2 graft) |
| [`03c_probe_b_g2_settings.md`](03c_probe_b_g2_settings.md) | focused G2-only (1-px) scale probe settings and result |
| [`03d_probe_b_confirm_settings.md`](03d_probe_b_confirm_settings.md) | fresh victim-seed (5–9) confirmation of the Probe B near-positive and controls |
| [`03e_probe_b_amend_settings.md`](03e_probe_b_amend_settings.md) | Probe B-amend: G0-grain 1-px microtexture organization and negative result |
| [`03f_probe_c_settings.md`](03f_probe_c_settings.md) | Probe C: inherited/free/flat-coarse/free-random attribution, actual-far tolerance, result and pre-review reading |

## Result at a glance

- `TECHNICAL: PASS`; Step 0 parity/bridge gates passed; seeds `(0,1,2,3,4)`.
- Probe A: static G1/G1+G2 grafts of EQDP/FULL1 leaked far; no window.
- Probe B/confirmation: FULL1 G2-only s=.50 is a reproducible near-positive (far-clean, mid
  mean +.027/+.029, failing-frame max +.073/+.074 < .10); no old `positive_raw`.
- Probe B-amend: no G0-grain organization reaches `far_preserved_window`; bridges reproduce
  Probe B exactly.
- Probe C: inherited and actual-far-constrained FULL1 G2 s=.50 reach `far_preserved_window=1`
  on r250; FREE/FLAT/RANDOM fail; FARCONS HSTRIPE recovers the far guard but misses the full
  window; old `positive_raw=0`; overall c03 remains .8966 = B0.
- **Interpretation (2026-12-30):** these are static-screen results on one late far-saturated
  base; they do not test scale-channel separability/composition or whole-trajectory utility.
  See the existence review linked above.

## Scripts and results

- Scripts: [`../../../../experiments/probes/scale_multiplex/d2_scale_multiplex/`](../../../../experiments/probes/scale_multiplex/d2_scale_multiplex/)
- Results: `results/temporal/scale_multiplex/D2/stage1/<step>/` (git-ignored)
- Launcher: `scripts` above include `launch_d2_stage1.sh`; current completed step is `probe_c`.
- **No new implementation from the existence review exists yet.**
