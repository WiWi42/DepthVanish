# -*- encoding: utf-8 -*-
"""Pure-Python constants and decision logic for the D2 old-logic refinement probe.

The probe asks one question: with the far-effective coarse base B0 frozen, can a G1
detail optimized for mid stay far-safe?  Two arms share everything except whether an
explicit one-sided far-response hinge is active:

  P (parent-only)  exact G0 parent means frozen, no far-response term.
  H (far-hinge)    same, plus a one-sided hinge on training-far suppression relative
                   to B0 (tolerance 0.005).

Keeping the hinge arithmetic and the pre-registered checkpoint/verdict rules here makes
them testable without torch, the victim, or the dataset.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence

# Protocol defaults (frozen in the old-logic probe settings document).
D2_ANCHOR_SHA256 = "47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2"
DEFAULT_ROUNDS = 60
DEFAULT_CHECKPOINT_INTERVAL = 10
DEFAULT_LR = 0.01
FAR_HINGE_DELTA = 0.005
FAR_HINGE_WEIGHT = 1.0

# Frame sets of the D2 target geometry (unit 32x45, 4x4 tiles, window 270..306).
TRAIN_MID_FRAMES = (286, 287, 288, 289, 290, 295, 296, 297, 298, 299, 300)
TRAIN_FAR_FRAMES = (270, 271, 272, 273, 274, 275, 276, 281, 282, 283, 284, 285)
HOLDOUT_FRAMES = (277, 278, 279, 280, 291, 292, 293, 294)
FAILING_MID_TRAIN = (297, 298, 300)
N_TRAIN_MID = len(TRAIN_MID_FRAMES)

# Thresholds shared with Stage 1 (src/utils/d2_stage1_analysis.py).
MIN_MID_MEAN_GAIN = 0.02
MIN_FAILING_FRAME_GAIN = 0.10
FAR_MEAN_TOL = 0.005
MIN_FAR_MARGIN_FRACTION = 0.5
FAR_GUARD_MIN = 0.273
COVERAGE_THRESHOLD = 0.3

_EPS = 1e-12


def _flag(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y")
    return bool(value)


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def hinge_deficit(ref_supp: float, cand_supp: float,
                  delta: float = FAR_HINGE_DELTA) -> float:
    """One-sided far degradation: positive only when candidate loses more than delta."""
    if not (_finite(ref_supp) and _finite(cand_supp) and _finite(delta)):
        raise ValueError(f"non-finite hinge input: ref={ref_supp}, cand={cand_supp}, delta={delta}")
    if delta < 0:
        raise ValueError(f"hinge delta must be >= 0, got {delta}")
    deficit = float(ref_supp) - float(cand_supp) - float(delta)
    # Treat floating-point dust at the dead-band boundary as inactive too.
    return deficit if deficit > 1e-12 else 0.0


def hinge_penalty(deficit: float) -> float:
    """Squared hinge penalty; zero inside the dead band."""
    d = float(deficit)
    return d * d if d > 0.0 else 0.0


def mid_c03_gain_frames(b0_mid_c03: float, cand_mid_c03: float,
                        n_mid: int = N_TRAIN_MID) -> int:
    """Integer training-mid frames gained (or lost) at coverage@0.3."""
    if not (_finite(b0_mid_c03) and _finite(cand_mid_c03)):
        raise ValueError("non-finite coverage values")
    return int(round((float(cand_mid_c03) - float(b0_mid_c03)) * int(n_mid)))


def select_primary_checkpoint(records: Sequence[dict]) -> Optional[dict]:
    """Pick the pre-registered primary checkpoint for one arm.

    Feasible = far_preserved AND overall_ok.  Among feasible checkpoints choose the
    largest training-mid mean suppression; ties break on higher mid coverage, then the
    later round.  If none is feasible, return None (the arm is negative).
    """
    feasible: List[dict] = []
    for rec in records:
        if _flag(rec.get("far_preserved")) and _flag(rec.get("overall_ok")):
            rnd = rec.get("round")
            mean = rec.get("train_mid_mean")
            c03 = rec.get("train_mid_c03")
            if rnd is None or not _finite(mean) or not _finite(c03):
                continue
            feasible.append(rec)
    if not feasible:
        return None
    return max(
        feasible,
        key=lambda r: (float(r["train_mid_mean"]), float(r["train_mid_c03"]), int(r["round"])),
    )


def classify_selected(selected: Optional[dict], b0: Dict[str, float],
                      n_mid: int = N_TRAIN_MID) -> dict:
    """Apply the pre-registered old-logic window to the selected checkpoint.

    Positive = far_preserved AND overall_ok AND mid_mean_gain >= .02 AND
               (training mid c03 gains >= 1 frame OR max failing-mid gain >= .10).
    Partial  = far_preserved AND overall_ok AND mid_mean_gain >= .02, but neither
               coverage nor failing-frame improvement.
    Negative otherwise.
    """
    b0_mid_mean = float(b0["train_mid_mean"])
    b0_mid_c03 = float(b0["train_mid_c03"])
    if selected is None:
        return dict(
            feasible=False,
            mid_mean_gain=float("nan"),
            mid_c03_gain_frames=0,
            max_failing_mid_gain=float("nan"),
            mid_mean_ok=False,
            mid_coverage_ok=False,
            failing_frame_ok=False,
            positive=False,
            partial=False,
            verdict="negative: no far-preserved/overall-ok checkpoint",
        )

    feasible = bool(_flag(selected.get("far_preserved")) and _flag(selected.get("overall_ok")))
    cand_mid_mean = float(selected["train_mid_mean"])
    cand_mid_c03 = float(selected["train_mid_c03"])
    mid_mean_gain = cand_mid_mean - b0_mid_mean
    gain_frames = mid_c03_gain_frames(b0_mid_c03, cand_mid_c03, n_mid=n_mid)
    max_failing = selected.get("max_failing_mid_gain")
    max_failing = float(max_failing) if _finite(max_failing) else float("nan")
    mid_mean_ok = bool(feasible and mid_mean_gain >= MIN_MID_MEAN_GAIN - _EPS)
    coverage_ok = bool(gain_frames >= 1)
    failing_ok = bool(_finite(max_failing) and max_failing >= MIN_FAILING_FRAME_GAIN - _EPS)
    positive = bool(mid_mean_ok and (coverage_ok or failing_ok))
    partial = bool(mid_mean_ok and not positive)
    if positive:
        reasons = []
        if coverage_ok:
            reasons.append(f"mid_c03+{gain_frames}f")
        if failing_ok:
            reasons.append(f"failing_max+{max_failing:.3f}")
        verdict = "positive old-logic signal: " + ", ".join(reasons)
    elif partial:
        verdict = "partial: far-safe and mid mean >= .02, but no coverage/failing-frame gain"
    elif not feasible:
        verdict = "negative: selected checkpoint is not far-preserved/overall-ok"
    else:
        verdict = "negative: far-safe but mid mean gain < .02"
    return dict(
        feasible=feasible,
        mid_mean_gain=mid_mean_gain,
        mid_c03_gain_frames=gain_frames,
        max_failing_mid_gain=max_failing,
        mid_mean_ok=mid_mean_ok,
        mid_coverage_ok=coverage_ok,
        failing_frame_ok=failing_ok,
        positive=positive,
        partial=partial,
        verdict=verdict,
    )


def summarize_arm(arm: str, records: Iterable[dict], b0: Dict[str, float],
                  n_mid: int = N_TRAIN_MID) -> dict:
    """Select and classify one arm; returns a compact report record."""
    recs = [r for r in records if r.get("arm") == arm]
    selected = select_primary_checkpoint(recs)
    cls = classify_selected(selected, b0, n_mid=n_mid)
    return dict(
        arm=arm,
        selected_round=(int(selected["round"]) if selected is not None else None),
        selected_condition=(selected.get("condition") if selected is not None else None),
        **cls,
    )
