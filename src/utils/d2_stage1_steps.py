# -*- encoding: utf-8 -*-
"""Frozen per-step configuration for D2 Stage 1 forward-only runs.

Centralised so the runner and local self-tests share one source of truth for:

* which victim-seed list each step uses (base seeds 0..4 vs. confirmation seeds 5..9);
* the pre-registered Probe B confirmation condition subset;
* the settings document that governs each step.

The original Step 0 / Probe A / Probe B steps keep EVAL_SEEDS=(0,1,2,3,4).  The confirmation
step uses the previously unused seeds (5,6,7,8,9) with common random numbers within the run.
"""

from __future__ import annotations


BASE_EVAL_SEEDS = (0, 1, 2, 3, 4)
CONFIRM_EVAL_SEEDS = (5, 6, 7, 8, 9)

STEP_EVAL_SEEDS = {
    "step0": BASE_EVAL_SEEDS,
    "probe_a": BASE_EVAL_SEEDS,
    "probe_b_g2": BASE_EVAL_SEEDS,
    "probe_b_confirm": CONFIRM_EVAL_SEEDS,
}

# Pre-registered confirmation subset.  The boards are produced by the same Probe B builder, so
# only the victim evaluation seeds change.  EQDP is not included: its G2 s=.25 condition was
# far-clean on average but had only +.0144 mid mean gain, and its higher scales leaked far.
PROBE_B_CONFIRM_LABELS = (
    "B0_zero",
    "FULL1__g2_graft_s0.25",
    "FULL1__g2_graft_s0.50",
    "FULL1__g2_graft_s1.00",
    "FULL1__g2_random_s0.25",
    "FULL1__g2_random_s0.50",
    "FULL1__g2_random_s1.00",
    "CHECKER__g2_s1.00",
    "HSTRIPE__g2_s0.50",
    "HSTRIPE__g2_s1.00",
)

# Primary confirmation readout: the two FULL1 G2-only source-graft scales that were near-positive
# in Probe B.  Structured conditions are secondary diagnostics, not replacement candidates.
PROBE_B_CONFIRM_PRIMARY_LABELS = (
    "FULL1__g2_graft_s0.50",
    "FULL1__g2_graft_s1.00",
)

SETTINGS_DOC = {
    "step0": "docs/scale_multiplex/03b_D2_stage1_settings.md",
    "probe_a": "docs/scale_multiplex/03b_D2_stage1_settings.md",
    "probe_b_g2": "docs/scale_multiplex/03c_D2_stage1_probe_b_g2_settings.md",
    "probe_b_confirm": "docs/scale_multiplex/03d_D2_stage1_probe_b_confirm_settings.md",
}
