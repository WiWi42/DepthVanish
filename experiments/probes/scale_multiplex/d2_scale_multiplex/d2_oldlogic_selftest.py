#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""Pure-Python self-test for the D2 old-logic refinement probe.

Checks the frozen frame sets/constants, the one-sided far hinge arithmetic, the
pre-registered checkpoint selection rule, and the positive/partial/negative verdicts.

Run locally or on the server:
    PYTHONPATH=src python experiments/probes/scale_multiplex/d2_scale_multiplex/d2_oldlogic_selftest.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from utils import d2_oldlogic as O  # noqa: E402


def _rec(rnd, far_preserved, overall_ok, mid_mean, mid_c03, failing=0.0, condition=None):
    return dict(
        round=rnd,
        condition=condition or f"X_r{rnd:03d}",
        arm="H",
        far_preserved=int(bool(far_preserved)),
        overall_ok=int(bool(overall_ok)),
        train_mid_mean=float(mid_mean),
        train_mid_c03=float(mid_c03),
        max_failing_mid_gain=float(failing),
    )


def main() -> int:
    # --- frozen protocol constants ---
    assert O.DEFAULT_ROUNDS == 60 and O.DEFAULT_CHECKPOINT_INTERVAL == 10
    assert O.DEFAULT_LR == 0.01
    assert O.FAR_HINGE_DELTA == 0.005
    assert O.D2_ANCHOR_SHA256 == "47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2"
    assert O.N_TRAIN_MID == 11
    assert set(O.TRAIN_MID_FRAMES) == {286, 287, 288, 289, 290, 295, 296, 297, 298, 299, 300}
    assert set(O.TRAIN_FAR_FRAMES) == {270, 271, 272, 273, 274, 275, 276, 281, 282, 283, 284, 285}
    assert not (set(O.TRAIN_MID_FRAMES) & set(O.TRAIN_FAR_FRAMES))
    assert set(O.HOLDOUT_FRAMES) == {277, 278, 279, 280, 291, 292, 293, 294}
    assert set(O.FAILING_MID_TRAIN) == {297, 298, 300}
    print("constants/frame sets: PASS")

    # --- one-sided hinge arithmetic ---
    assert O.hinge_deficit(0.5000, 0.5000) == 0.0
    assert O.hinge_deficit(0.5000, 0.4950) == 0.0          # exact dead-band boundary
    assert abs(O.hinge_deficit(0.5000, 0.4949) - 0.0001) < 1e-12
    assert abs(O.hinge_deficit(0.5000, 0.4000) - 0.095) < 1e-12  # only the loss beyond delta
    assert O.hinge_deficit(0.5000, 0.6000) == 0.0          # far improvement is not penalized
    assert O.hinge_penalty(0.0) == 0.0
    assert abs(O.hinge_penalty(0.1) - 0.01) < 1e-15
    for bad in (float("nan"), float("inf")):
        try:
            O.hinge_deficit(bad, 0.5)
        except ValueError:
            pass
        else:
            raise AssertionError(f"non-finite ref {bad} should be rejected")
    try:
        O.hinge_deficit(0.5, 0.5, delta=-0.1)
    except ValueError:
        pass
    else:
        raise AssertionError("negative delta should be rejected")
    print("far hinge arithmetic: PASS")

    # --- mid coverage + checkpoint selection ---
    assert O.mid_c03_gain_frames(8 / 11, 9 / 11) == 1
    assert O.mid_c03_gain_frames(8 / 11, 8 / 11) == 0
    assert O.mid_c03_gain_frames(8 / 11, 7 / 11) == -1

    b0 = dict(train_mid_mean=0.3405, train_mid_c03=8 / 11)
    recs = [
        _rec(10, False, True, 0.400, 9 / 11, 0.12),     # infeasible: far not preserved
        _rec(20, True, True, 0.360, 8 / 11, 0.05),
        _rec(30, True, True, 0.390, 9 / 11, 0.11),
        _rec(40, True, False, 0.500, 10 / 11, 0.20),    # infeasible: overall not ok
        _rec(50, True, True, 0.390, 8 / 11, 0.10),      # tie on mean; lower c03 than r30
    ]
    sel = O.select_primary_checkpoint(recs)
    assert sel is not None and sel["round"] == 30, sel
    assert O.select_primary_checkpoint([r for r in recs if not r["far_preserved"]]) is None
    tie = [_rec(10, True, True, 0.390, 9 / 11), _rec(20, True, True, 0.390, 9 / 11)]
    assert O.select_primary_checkpoint(tie)["round"] == 20
    print("checkpoint selection: PASS")

    # --- verdicts ---
    pos_cov = O.classify_selected(sel, b0)
    assert pos_cov["positive"] and not pos_cov["partial"]
    assert pos_cov["mid_c03_gain_frames"] == 1
    print("verdict positive (coverage):", pos_cov["verdict"])

    fail_only = O.classify_selected(_rec(20, True, True, 0.365, 8 / 11, 0.10), b0)
    assert fail_only["positive"] and fail_only["failing_frame_ok"]
    assert fail_only["mid_c03_gain_frames"] == 0
    print("verdict positive (failing frame):", fail_only["verdict"])

    partial = O.classify_selected(_rec(20, True, True, 0.365, 8 / 11, 0.09), b0)
    assert partial["partial"] and not partial["positive"]
    print("verdict partial:", partial["verdict"])

    weak = O.classify_selected(_rec(20, True, True, 0.350, 9 / 11, 0.11), b0)
    assert not weak["positive"] and not weak["partial"]
    print("verdict negative (mid mean < .02):", weak["verdict"])

    infeasible = O.classify_selected(_rec(20, False, True, 0.500, 10 / 11, 0.20), b0)
    assert not infeasible["positive"] and not infeasible["partial"]
    print("verdict negative (far not preserved):", infeasible["verdict"])

    none = O.classify_selected(None, b0)
    assert not none["positive"] and not none["partial"] and not none["feasible"]
    print("verdict negative (no feasible checkpoint):", none["verdict"])

    # summarize_arm filters by arm and picks the right record
    recs2 = [dict(sel, arm="H"), _rec(20, True, True, 0.99, 10 / 11, 0.2)]
    recs2[1]["arm"] = "P"
    arm_h = O.summarize_arm("H", recs2, b0)
    arm_p = O.summarize_arm("P", recs2, b0)
    assert arm_h["selected_round"] == 30
    assert arm_p["selected_round"] == 20
    print("summarize_arm: PASS")

    print("\nD2 old-logic self-test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
