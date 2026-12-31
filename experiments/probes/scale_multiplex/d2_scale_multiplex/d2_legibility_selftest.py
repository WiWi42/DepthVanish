#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""Self-tests for the D2 Route 1b legibility protocol.

Pure-Python checks (always): arm profiles/effective clarity budgets, S6 skip, condition
counts, visual-gate parsing, attack-primary vs visual-gated selection, positive/partial/
pending/negative verdicts.

Optional Torch checks (when torch is installed, e.g. on the server): g0g1 board round-0
equality, exact G0/G1 readback, joint clamp, gradient flow to G0/G1, B0 clarity
calibration (R1b default, S10 energy probe, R1a frozen-G0) and exact probe reset.

Run locally or on the server:
    PYTHONPATH=src python experiments/probes/scale_multiplex/d2_scale_multiplex/d2_legibility_selftest.py
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
for _p in (ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

from utils import d2_grid as G  # noqa: E402
from utils import d2_legibility as L  # noqa: E402


def _rec(cond, arm, rnd, *, far_preserved=1, overall_ok=1, mid_mean=0.40,
         mid_c03=9 / 11, failing=0.11, round_override=None):
    return dict(
        condition=cond, arm=arm, round=int(rnd if round_override is None else round_override),
        far_preserved=int(far_preserved), overall_ok=int(overall_ok),
        train_mid_mean=float(mid_mean), train_mid_c03=float(mid_c03),
        max_failing_mid_gain=float(failing),
    )


def test_profiles() -> None:
    assert L.DEFAULT_ARMS == ("R1b", "R1a", "C0")
    assert L.SCAN_ARMS == ("S1", "S2", "S3", "S4", "S5", "S7", "S8", "S9", "S10")
    assert L.SKIPPED_ARMS == ("S6",)
    assert L.ARM_PROFILES["S6"]["skipped"] is True

    p = L.get_profile("R1b")
    assert p["stage"] == "g0g1" and p["rounds"] == 60 and p["lr"] == 0.01
    assert p["shares"] == {"tv0": 0.60, "ent0": 0.05, "tv1": 0.35, "energy1": 0.0}
    assert p["active_terms"] == ("tv0", "ent0", "tv1")
    assert abs(p["effective_clarity_share"] - 0.04) < 1e-15

    # R1a: G1-only clarity inherits the default B1 TV component (35% of 4% = 1.4%).
    p = L.get_profile("R1a")
    assert p["stage"] == "g1"
    assert p["shares"] == {"tv0": 0.0, "ent0": 0.0, "tv1": 0.35, "energy1": 0.0}
    assert p["active_terms"] == ("tv1",)
    assert abs(p["effective_clarity_share"] - 0.014) < 1e-15

    p = L.get_profile("C0")
    assert p["stage"] == "g0g1" and p["clarity_off"] and p["active_terms"] == ()
    assert p["effective_clarity_share"] == 0.0

    assert abs(L.get_profile("S1")["effective_clarity_share"] - 0.02) < 1e-15
    assert abs(L.get_profile("S2")["effective_clarity_share"] - 0.08) < 1e-15
    s3 = L.get_profile("S3")
    assert s3["shares"]["ent0"] == 0.0 and abs(s3["shares"]["tv0"] - 0.65) < 1e-15
    assert s3["active_terms"] == ("tv0", "tv1")
    s4 = L.get_profile("S4")
    assert abs(s4["shares"]["ent0"] - 0.15) < 1e-15 and abs(s4["shares"]["tv0"] - 0.50) < 1e-15
    s5 = L.get_profile("S5")
    assert s5["active_terms"] == ("tv0", "ent0")
    assert abs(s5["effective_clarity_share"] - 0.026) < 1e-15
    assert L.get_profile("S7")["rounds"] == 120
    assert L.get_profile("S8")["lr"] == 0.005
    assert L.get_profile("S9")["lr"] == 0.02
    s10 = L.get_profile("S10")
    assert abs(s10["shares"]["energy1"] - 0.15) < 1e-15
    assert s10["active_terms"] == ("tv0", "ent0", "tv1", "energy1")
    assert abs(s10["effective_clarity_share"] - 0.04) < 1e-15
    print("PASS arm profiles / effective clarity budgets / S6 skipped")


def test_settings_validation() -> None:
    p = L.get_profile("R1b")
    L.validate_effective_settings(
        "R1b", stage="g0g1", rounds=60, lr=0.01, clarity_total=0.04,
        shares=p["shares"], n_checkpoint=10, far_hinge=1, far_hinge_delta=0.005)
    L.validate_effective_settings(
        "R1b", stage="g0g1", rounds=2, lr=0.01, clarity_total=0.04,
        shares=p["shares"], n_checkpoint=1, far_hinge=1, far_hinge_delta=0.005,
        smoke=True)
    for bad_smoke in (
        dict(arm="R1a", stage="g1", rounds=2, lr=0.01, clarity_total=0.04,
             shares=L.get_profile("R1a")["shares"], n_checkpoint=1, far_hinge=1,
             far_hinge_delta=0.005),
        dict(arm="R1b", stage="g0g1", rounds=3, lr=0.01, clarity_total=0.04,
             shares=p["shares"], n_checkpoint=1, far_hinge=1, far_hinge_delta=0.005),
        dict(arm="R1b", stage="g0g1", rounds=2, lr=0.01, clarity_total=0.04,
             shares=p["shares"], n_checkpoint=10, far_hinge=1, far_hinge_delta=0.005),
    ):
        try:
            L.validate_effective_settings(**bad_smoke, smoke=True)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected smoke rejection for {bad_smoke}")
    for kwargs, needle in (
        (dict(stage="g1"), "stage"),
        (dict(lr=0.005), "lr"),
        (dict(clarity_total=0.02), "clarity_total"),
        (dict(shares={**p["shares"], "tv0": 0.59}), "tv0"),
        (dict(far_hinge=0), "d2_far_hinge"),
        (dict(far_hinge_delta=0.01), "far_hinge_delta"),
        (dict(n_checkpoint=5), "n_checkpoint"),
    ):
        base = dict(stage="g0g1", rounds=60, lr=0.01, clarity_total=0.04,
                    shares=dict(p["shares"]), n_checkpoint=10, far_hinge=1, far_hinge_delta=0.005)
        base.update(kwargs)
        try:
            L.validate_effective_settings("R1b", **base)
        except ValueError as exc:
            assert needle in str(exc), (needle, str(exc))
        else:
            raise AssertionError(f"expected settings rejection for {kwargs}")
    try:
        L.validate_effective_settings("S6", stage="g0g1", rounds=60, lr=0.01, clarity_total=0.04,
                                      shares=L.get_profile("S6")["shares"], n_checkpoint=10,
                                      far_hinge=1, far_hinge_delta=0.005)
    except ValueError as exc:
        assert "skipped" in str(exc)
    else:
        raise AssertionError("S6 must be rejected")
    print("PASS settings validation / S6 skip guard")


def test_conditions_and_profiles() -> None:
    rows = L.settings_rows()
    assert [r["arm"] for r in rows] == list(L.ALL_ARMS)
    assert [r["arm"] for r in rows if r["skipped"]] == ["S6"]
    assert L.expected_condition_order(L.DEFAULT_ARMS)[:4] == list(L.CONTROL_ORDER)
    default = L.expected_condition_order(L.DEFAULT_ARMS)
    assert len(default) == 4 + 3 * 6
    scan = L.expected_condition_order(("R1b",) + L.SCAN_ARMS)
    assert len(scan) == 4 + 6 + 5 * 6 + 12 + 6 + 6 + 6
    assert "R1b_r060" in default and "R1a_r060" in default and "C0_r060" in default
    assert "S7_r120" in scan and "S6_r060" not in scan
    print(f"PASS conditions: default={len(default)}, scan={len(scan)}")


def test_selection_and_verdicts() -> None:
    b0 = dict(train_mid_mean=0.3405, train_mid_c03=8 / 11)
    recs = [
        _rec("R1b_r010", "R1b", 10, mid_mean=0.39, mid_c03=9 / 11, failing=0.08),
        _rec("R1b_r020", "R1b", 20, mid_mean=0.45, mid_c03=10 / 11, failing=0.12),
        _rec("R1b_r030", "R1b", 30, mid_mean=0.50, mid_c03=10 / 11, failing=0.20,
             far_preserved=0),
    ]
    # No visual review yet: attack primary exists, legibility selection is pending.
    s = L.classify_arm("R1b", recs, b0, visual_map={})
    assert s["attack_primary_round"] == 20 and s["attack_primary_positive"] == 1
    assert s["selected_round"] is None and s["positive"] == 0
    assert s["legibility_state"] == "pending_visual"
    assert s["pending_visual_checkpoints"] == ["R1b_r010", "R1b_r020"]

    # Accept r020: feasible + positive mid gain -> positive legibility result.
    s = L.classify_arm("R1b", recs, b0, visual_map={"R1b_r020": True})
    assert s["selected_round"] == 20 and s["positive"] == 1 and s["partial"] == 0
    assert "positive legibility" in s["verdict"]

    # Accept r010 only: mid gain +.0495 and no c03/failing gain -> partial.
    r010 = _rec("R1b_r010", "R1b", 10, mid_mean=0.39, mid_c03=8 / 11, failing=0.08)
    s = L.classify_arm("R1b", [r010], b0, visual_map={"R1b_r010": True})
    assert s["selected_round"] == 10 and s["positive"] == 0 and s["partial"] == 1

    # Accept a checkpoint with mid gain < .02 -> negative.
    rweak = _rec("R1b_r010", "R1b", 10, mid_mean=0.35, mid_c03=8 / 11, failing=0.02)
    s = L.classify_arm("R1b", [rweak], b0, visual_map={"R1b_r010": True})
    assert s["selected_round"] == 10 and s["positive"] == 0 and s["partial"] == 0
    assert s["legibility_state"] == "negative_mid"

    # Reject all feasible checkpoints -> no visual pass.
    s = L.classify_arm("R1b", recs, b0, visual_map={"R1b_r010": False, "R1b_r020": False})
    assert s["selected_round"] is None and s["legibility_state"] == "negative_no_visual_pass"

    # No feasible checkpoint at all -> negative_no_feasible.
    infeasible = [_rec("R1b_r010", "R1b", 10, far_preserved=0, mid_mean=0.55)]
    s = L.classify_arm("R1b", infeasible, b0, visual_map={"R1b_r010": True})
    assert s["attack_primary_round"] is None and s["legibility_state"] == "negative_no_feasible"

    # Ties on training mid mean go to the later round (protocol rule).
    tie = [
        _rec("R1b_r010", "R1b", 10, mid_mean=0.45, mid_c03=10 / 11),
        _rec("R1b_r020", "R1b", 20, mid_mean=0.45, mid_c03=9 / 11),
    ]
    s = L.classify_arm("R1b", tie, b0, visual_map={"R1b_r010": True, "R1b_r020": True})
    assert s["selected_round"] == 20

    # Per-condition visual gate and failing-frame alternative.
    c = L.classify_condition(
        _rec("R1b_r020", "R1b", 20, mid_mean=0.365, mid_c03=8 / 11, failing=0.10),
        b0, {"R1b_r020": True})
    assert c["legibility_positive"] == 1 and c["legibility_feasible"] == 1
    assert L.classify_condition(_rec("R1b_r020", "R1b", 20), b0, {})["visual_status"] == "pending"
    print("PASS attack-primary vs visual-gated selection / verdicts")


def test_visual_helpers() -> None:
    assert L.normalize_visual(True) is True and L.normalize_visual("accepted") is True
    assert L.normalize_visual(False) is False and L.normalize_visual("reject") is False
    assert L.normalize_visual(None) is None and L.normalize_visual("maybe") is None
    t = L.visual_review_template(["R1b_r010", "R1b_r020"])
    assert t == {"R1b_r010": None, "R1b_r020": None}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "vr.json"
        p.write_text('{"conditions": {"R1b_r010": true, "R1b_r020": false}}\n', encoding="utf-8")
        vm = L.load_visual_review(p, conditions=["R1b_r010", "R1b_r020"])
        assert vm == {"R1b_r010": True, "R1b_r020": False}
    print("PASS visual review parsing/template")


# --------------------------------------------------------------------------- optional torch
def test_torch_board_and_clarity() -> bool:
    try:
        import torch
    except Exception:
        print("SKIP torch board/clarity tests (torch not installed)")
        return False
    from utils.d2_hierarchy import D2HierarchyBoard
    from utils import d2_clarity as C

    # Deterministic synthetic B0 on the G0 grid (no dataset/checkpoint dependency).
    rng = np.random.default_rng(20261231)
    g0_np = np.clip(rng.normal(scale=0.18, size=(1, G.G0_H, G.G0_W)), -0.45, 0.45)
    anchor_np = G.unit_from_b0(g0_np).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        anchor_path = Path(td) / "anchor.npy"
        np.save(anchor_path, anchor_np.astype(np.float32))

        board = D2HierarchyBoard(
            unit_size=(32, 45), board_size=(128, 181), colored=False, device="cpu",
            stage="g0g1", anchor_path=str(anchor_path))
        assert len(board.parameters()) == 2
        with torch.no_grad():
            err0 = float((board.assemble_unit() - board.anchor_unit).abs().max().item())
        assert err0 < 1e-6, err0
        a0 = board.audit()
        assert a0["C1_B1_minus_G0"] < 1e-6 and a0["C2_B2_minus_B1"] < 1e-6
        assert a0["G0_minus_B0"] < 1e-6
        params = list(board.parameters())

        # Default R1b calibration: all three active terms calibrated at B0, exact reset.
        cal = C.calibrate_lambdas(
            board, params, total_share=0.04,
            shares={"tv0": 0.60, "ent0": 0.05, "tv1": 0.35, "energy1": 0.0},
            mid_grad_norm=1.0, probe_std=0.01, probe_seed=0)
        for t in ("tv0", "ent0", "tv1"):
            assert cal["lambdas"][t] > 0.0 and np.isfinite(cal["lambdas"][t])
            target = 0.04 * cal["shares"][t]
            assert abs(cal["lambdas"][t] * cal["calibration_grad_norm"][t] - target) < 1e-9
        assert cal["lambdas"]["energy1"] == 0.0
        with torch.no_grad():
            err_reset = float((board.assemble_unit() - board.anchor_unit).abs().max().item())
        assert err_reset < 1e-6, err_reset
        applied = C.apply_clarity_grads(board, params, cal["lambdas"])
        assert applied["clarity_grad_norm"] > 0.0
        assert applied["clarity_component_sum"] >= applied["clarity_grad_norm"] - 1e-9

        # S10: energy1 has zero gradient at B0 -> deterministic probe, then exact reset.
        cal10 = C.calibrate_lambdas(
            board, params, total_share=0.04,
            shares={"tv0": 0.55, "ent0": 0.05, "tv1": 0.25, "energy1": 0.15},
            mid_grad_norm=1.0, probe_std=0.01, probe_seed=0)
        assert cal10["probe_used"]["energy1"] is True
        assert cal10["probe_used"]["tv1"] is False
        assert cal10["lambdas"]["energy1"] > 0.0
        assert abs(cal10["probe_grad_norm"]["energy1"] - cal10["calibration_grad_norm"]["energy1"]) < 1e-12
        with torch.no_grad():
            err_reset10 = float((board.assemble_unit() - board.anchor_unit).abs().max().item())
        assert err_reset10 < 1e-6, err_reset10

        # Trainable G0 + G1: both receive gradient from the assembled unit.
        with torch.no_grad():
            board.g0.copy_(board.B0)
            board.raw.zero_()
        for p in params:
            p.grad = None
        torch.manual_seed(7)
        pattern = torch.randn_like(board.assemble_unit())
        ((board.assemble_unit() * pattern).mean()).backward()
        assert board.g0.grad is not None and float(board.g0.grad.abs().max().item()) > 0.0
        assert board.raw.grad is not None and float(board.raw.grad.abs().max().item()) > 0.0
        for p in params:
            p.grad = None

        # Joint clamp: perturb G0 and G1, project, expect exact readback + tone box.
        gen = torch.Generator().manual_seed(11)
        with torch.no_grad():
            board.g0.copy_((board.B0 + 0.08 * torch.randn(board.g0.shape, generator=gen)).clamp(-0.6, 0.6))
            board.raw.copy_(0.10 * torch.randn(board.raw.shape, generator=gen))
        board.clamp_units(0.5)
        a = board.audit()
        assert a["C1_B1_minus_G0"] < 1e-5 and a["C2_B2_minus_B1"] < 1e-5
        assert a["G0_min"] >= -0.5 - 1e-5 and a["G0_max"] <= 0.5 + 1e-5
        assert a["unit_min"] >= -0.5 - 1e-5 and a["unit_max"] <= 0.5 + 1e-5

        # R1a: frozen-G0 stage g1; only B1 TV is active and G0 stays exactly B0.
        b1 = D2HierarchyBoard(
            unit_size=(32, 45), board_size=(128, 181), colored=False, device="cpu",
            stage="g1", anchor_path=str(anchor_path))
        p1 = list(b1.parameters())
        cal1 = C.calibrate_lambdas(
            b1, p1, total_share=0.04,
            shares={"tv0": 0.0, "ent0": 0.0, "tv1": 0.35, "energy1": 0.0},
            mid_grad_norm=1.0, probe_std=0.01, probe_seed=0)
        assert cal1["lambdas"]["tv0"] == 0.0 and cal1["lambdas"]["ent0"] == 0.0
        assert cal1["lambdas"]["tv1"] > 0.0
        with torch.no_grad():
            err1 = float((b1.assemble_unit() - b1.anchor_unit).abs().max().item())
        assert err1 < 1e-6, err1
        a1 = b1.audit()
        assert a1["G0_minus_B0"] < 1e-6 and a1["C1_B1_minus_B0"] < 1e-6
        print("PASS torch g0g1 board / readback / clamp / gradients / R1b/S10/R1a calibration")
    return True


def main() -> int:
    test_profiles()
    test_settings_validation()
    test_conditions_and_profiles()
    test_selection_and_verdicts()
    test_visual_helpers()
    test_torch_board_and_clarity()
    print("\nD2 Route 1b legibility self-test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
