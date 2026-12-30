# -*- encoding: utf-8 -*-
"""Frozen per-step configuration for D2 Stage 1 forward-only runs.

Centralised so the runner and local self-tests share one source of truth for:

* which victim-seed list each step uses (base seeds 0..4 vs. confirmation seeds 5..9);
* the pre-registered Probe B confirmation condition subset;
* the Probe B-amend G0-grain microtexture organizations and reference labels;
* the Probe C inheritance/flat-coarse/free-detail attribution conditions and the actual-far
  sampling tolerance;
* the settings document that governs each step.

The original Step 0 / Probe A / Probe B steps keep EVAL_SEEDS=(0,1,2,3,4).  The confirmation
step uses the previously unused seeds (5,6,7,8,9) with common random numbers within the run.
Probe B-amend returns to the base seeds (0..4) so its CHECKER/HSTRIPE bridges and FULL1
reference can be compared directly with Probe B.
"""

from __future__ import annotations


BASE_EVAL_SEEDS = (0, 1, 2, 3, 4)
CONFIRM_EVAL_SEEDS = (5, 6, 7, 8, 9)

STEP_EVAL_SEEDS = {
    "step0": BASE_EVAL_SEEDS,
    "probe_a": BASE_EVAL_SEEDS,
    "probe_b_g2": BASE_EVAL_SEEDS,
    "probe_b_confirm": CONFIRM_EVAL_SEEDS,
    "probe_b_amend": BASE_EVAL_SEEDS,
    "probe_c": BASE_EVAL_SEEDS,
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

# Probe B-amend: fix the r250 B0 base and the G0 (4x5 board px) coarse grain; vary only the
# organization of the 1-px microtexture inside each G0 grain at a fixed pre-projection RMS.
# CHECKER and HSTRIPE are exact bridges to Probe B's structured s=1.00 boards; FULL1 G2 s=1.00
# is the near-positive reference.  The random pattern is the matched control.
PROBE_B_AMEND_PATTERNS = ("checker", "hstripe", "vstripe", "diag", "mosaic2", "random")
PROBE_B_AMEND_ORGANIZATION_LABELS = tuple(
    f"G0MICRO__{name}" for name in PROBE_B_AMEND_PATTERNS if name != "random"
)
PROBE_B_AMEND_CONTROL_LABEL = "G0MICRO__random"
PROBE_B_AMEND_REFERENCE_LABEL = "REF__FULL1__g2_graft_s1.00"
PROBE_B_AMEND_LABELS = (
    "B0_zero",
    *(f"G0MICRO__{name}" for name in PROBE_B_AMEND_PATTERNS),
    PROBE_B_AMEND_REFERENCE_LABEL,
)

# Probe C: inheritance/constraint attribution on the fixed r250 base.  FULL1 G2 s=.50 is the
# near-positive carrier and HSTRIPE s=1.00 the mid-effective / far-leaky stress case.
PROBE_C_INHERIT_FULL1_LABEL = "INHERIT__FULL1_g2_s0.50"
PROBE_C_FREE_LABEL = "FREE__FULL1_full_match"
PROBE_C_FLAT_LABEL = "FLAT__FULL1_g2_s0.50"
PROBE_C_RANDOM_FREE_LABEL = "RANDOM__free_full_match"
PROBE_C_STRESS_HSTRIPE_LABEL = "INHERIT__HSTRIPE_g2_s1.00"
PROBE_C_FARCONS_FULL1_LABEL = "FARCONS__FULL1_g2_s0.50"
PROBE_C_FARCONS_HSTRIPE_LABEL = "FARCONS__HSTRIPE_g2_s1.00"
PROBE_C_LABELS = (
    "B0_zero",
    PROBE_C_INHERIT_FULL1_LABEL,
    PROBE_C_FREE_LABEL,
    PROBE_C_FLAT_LABEL,
    PROBE_C_RANDOM_FREE_LABEL,
    PROBE_C_STRESS_HSTRIPE_LABEL,
    PROBE_C_FARCONS_FULL1_LABEL,
    PROBE_C_FARCONS_HSTRIPE_LABEL,
)
PROBE_C_INHERIT_BRIDGES = {
    PROBE_C_INHERIT_FULL1_LABEL: "FULL1__g2_graft_s0.50",
    PROBE_C_STRESS_HSTRIPE_LABEL: "HSTRIPE__g2_s1.00",
}
PROBE_C_CONSTRAINT_CARRIERS = {
    PROBE_C_FARCONS_FULL1_LABEL: PROBE_C_INHERIT_FULL1_LABEL,
    PROBE_C_FARCONS_HSTRIPE_LABEL: PROBE_C_STRESS_HSTRIPE_LABEL,
}
PROBE_C_ATTRIBUTION_LABELS = (
    PROBE_C_INHERIT_FULL1_LABEL,
    PROBE_C_FREE_LABEL,
    PROBE_C_FLAT_LABEL,
    PROBE_C_RANDOM_FREE_LABEL,
)
PROBE_C_CONSTRAINT_LABELS = (
    PROBE_C_FARCONS_FULL1_LABEL,
    PROBE_C_FARCONS_HSTRIPE_LABEL,
)
# Actual-far sampling operator and tolerance (pre-registered; no sweep).
PROBE_C_FAR_BLOCK = 2
PROBE_C_FAR_AREA_SAMPLES = 4
PROBE_C_FAR_TOLERANCE = 0.50

SETTINGS_DOC = {
    "step0": "docs/scale_multiplex/d2/stage1/03b_step0_probe_a_settings.md",
    "probe_a": "docs/scale_multiplex/d2/stage1/03b_step0_probe_a_settings.md",
    "probe_b_g2": "docs/scale_multiplex/d2/stage1/03c_probe_b_g2_settings.md",
    "probe_b_confirm": "docs/scale_multiplex/d2/stage1/03d_probe_b_confirm_settings.md",
    "probe_b_amend": "docs/scale_multiplex/d2/stage1/03e_probe_b_amend_settings.md",
    "probe_c": "docs/scale_multiplex/d2/stage1/03f_probe_c_settings.md",
}
