#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""CPU self-tests for the Stage A observation-consistency core (no torch/dataset).

Run from the repository root with a NumPy-capable Python:
    python experiments/probes/scale_multiplex/oc_route/d2_oc_stage_a_selftest.py

Covers:
* deterministic target panel;
* native far-pixel row construction + metadata (and backward compatibility);
* rank/nullspace audit at the Gram-eigenvalue threshold;
* tolerance and exact projections with box handling;
* per-frame/view/coarse-cell residual batch;
* far-preservation and tolerance-freeze rule logic.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments"), str(Path(__file__).resolve().parent)]

from utils import d2_oc as OC  # noqa: E402
from utils.d2_stage1_sampling import board_homography_observation_rows  # noqa: E402
import d2_oc_stage_a as A  # noqa: E402


def _unit(seed=0, scale=0.3):
    rng = np.random.default_rng(seed)
    return rng.uniform(-scale, scale, size=OC.UNIT_HW)


def test_targets() -> None:
    t = OC.make_targets()
    assert tuple(t.keys()) == OC.TARGET_LABELS
    for k, v in t.items():
        assert v.shape == OC.UNIT_HW, (k, v.shape)
        assert abs(float(v.min()) + 0.4) < 1e-12 and abs(float(v.max()) - 0.4) < 1e-12, k
    # deterministic
    t2 = OC.make_targets()
    for k in t:
        assert np.array_equal(t[k], t2[k]), k
    # coarse negative control uses wider bars
    v1 = t["VSTRIPE-2"]
    assert np.all(v1[0, 0:2] == 0.4) and np.all(v1[0, 2:4] == -0.4)
    print("PASS targets: 6 deterministic +/-0.40 panels")


def test_operator_rows_and_meta() -> None:
    H = np.array([[0.25, 0.0, 10.0], [0.0, 0.25, 5.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rows = board_homography_observation_rows(H, (60, 100), block=1, area_samples=4)
    rows_m, meta = board_homography_observation_rows(
        H, (60, 100), block=1, area_samples=4, return_meta=True)
    assert rows.shape == rows_m.shape and rows.shape[1] == OC.N_UNIT
    assert rows.shape[0] > 0
    assert np.allclose(rows.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(rows, rows_m)
    assert len(meta) == rows.shape[0]
    for m in meta:
        assert 0 <= int(m["unit_coarse_row"]) < 8
        assert 0 <= int(m["unit_coarse_col"]) < 9
        assert 0.0 <= float(m["mean_board_u"]) <= 180.0
        assert 0.0 <= float(m["mean_board_v"]) <= 128.0
    # block=2 is the archived Probe C path and must be unchanged.
    rows2 = board_homography_observation_rows(H, (60, 100), block=2, area_samples=4)
    assert rows2.shape[0] > 0 and rows2.shape[1] == OC.N_UNIT
    assert np.allclose(rows2.sum(axis=1), 1.0, atol=1e-12)
    print(f"PASS operator rows: block=1 rows={rows.shape[0]} rowsum=1; metadata coarse cells valid")


def test_rank_audit() -> None:
    rng = np.random.default_rng(1)
    A_mat = rng.normal(size=(40, OC.N_UNIT))
    gram = A_mat.T @ A_mat
    a = OC.rank_audit(gram, 40)
    assert a["rank"] == 40, a["rank"]
    assert a["nullity"] == OC.N_UNIT - 40
    assert a["nullspace"].shape == (OC.N_UNIT, OC.N_UNIT - 40)
    az = A_mat @ a["nullspace"]
    assert float(np.max(np.abs(az))) < 1e-7, float(np.max(np.abs(az)))
    assert a["subspaces"]["g0_8x9"]["dim"] == 72
    assert a["subspaces"]["g1_16x18"]["dim"] == 288
    # full-rank case
    full = rng.normal(size=(1600, OC.N_UNIT))
    gfull = full.T @ full
    af = OC.rank_audit(gfull, 1600)
    assert af["rank"] == OC.N_UNIT and af["nullity"] == 0
    print(f"PASS rank audit: synthetic rank={a['rank']}/nullity={a['nullity']}; full-rank nullity=0")


def test_projection() -> None:
    rng = np.random.default_rng(2)
    A_mat = rng.normal(size=(400, OC.N_UNIT))
    gram = A_mat.T @ A_mat
    anchor = _unit(3, 0.25)
    proj = OC.FarProjector(gram, 400, anchor)
    target = OC.make_targets()["VSTRIPE-2"]
    assert proj.residual_rho(target) > 0.2
    prev_ret = -1.0
    for rho in (0.01, 0.05, 0.20):
        rec = proj.project_tolerance(target, rho)
        assert rec["converged"] and rec["feasible"], (rho, rec["converged"], rec["feasible"])
        assert rec["residual_rho"] <= rho * (1 + 1e-6), (rho, rec["residual_rho"])
        assert rec["box_violation"] <= 1e-8, rec["box_violation"]
        assert rec["detail_rms"] >= 0.05
        assert rec["retention"] >= prev_ret - 1e-9, (rho, rec["retention"], prev_ret)
        prev_ret = rec["retention"]
        # Exact verification through a dense matrix multiplication (not just Gram).
        assert np.linalg.norm(A_mat @ (rec["unit"] - anchor).ravel()) / np.linalg.norm(A_mat @ anchor.ravel()) <= rho * (1 + 1e-6)
    # Target already inside the tolerance/box set: no movement.
    feasible_target = anchor.copy()
    rec0 = proj.project_tolerance(feasible_target, 0.05)
    assert rec0["iterations"] == 0 and np.allclose(rec0["unit"], anchor)
    # Exact projection with a non-trivial nullspace (rank 40, nullity 1400).
    A40 = rng.normal(size=(40, OC.N_UNIT))
    g40 = A40.T @ A40
    p40 = OC.FarProjector(g40, 40, anchor)
    assert p40.nullity == OC.N_UNIT - 40
    rec = p40.project_exact_box(target)
    assert rec["converged"] and rec["feasible"], (rec["converged"], rec["feasible"])
    assert rec["residual_rho"] <= 1e-6, rec["residual_rho"]
    assert rec["box_violation"] <= 1e-8
    # Full-rank operator: exact projection collapses to the anchor.
    A_full = rng.normal(size=(1600, OC.N_UNIT))
    g_full = A_full.T @ A_full
    pf = OC.FarProjector(g_full, 1600, anchor)
    assert pf.nullity == 0
    rec = pf.project_exact_box(target)
    assert np.allclose(rec["unit"], anchor) and rec["detail_rms"] < 1e-12
    print("PASS projection: tolerance alternating/box, exact nullspace, full-rank collapse")


def test_batch() -> None:
    Hs = [
        np.array([[0.25, 0.0, 10.0], [0.0, 0.25, 5.0], [0.0, 0.0, 1.0]]),
        np.array([[0.22, 0.01, 12.0], [-0.01, 0.24, 4.0], [0.0, 0.0, 1.0]]),
    ]
    entries = [dict(frame=f, view=v, H=Hs[i % 2])
               for i, (f, v) in enumerate([(270, "left"), (270, "right"), (271, "left"), (271, "right")])]
    anchors = {"A0": _unit(4), "A1": _unit(5)}
    targets = OC.make_targets()
    diffs = {"d0": targets["VSTRIPE-2"] - anchors["A0"],
             "d1": targets["VSTRIPE-4"] - anchors["A1"]}
    batch = OC.far_observation_batch(entries, (60, 100), anchors, diffs, frames=(270, 271))
    assert batch["rows"] > 0
    for k in anchors:
        assert batch["anchors"][k]["rows"] == batch["rows"]
        assert np.isfinite(batch["anchors"][k]["rms"])
    for k in diffs:
        d = batch["diffs"][k]
        assert d["residual_norm"] > 0 and np.isfinite(d["residual_rms"])
        cm = np.asarray(d["coarse_rms"])
        assert cm.shape == OC.COARSE_HW
        assert int(np.sum(np.asarray(d["coarse_rows"]))) == batch["rows"]
        assert np.isfinite(d["worst_frame_rms"]) and d["worst_frame"] in (270, 271)
        assert d["worst_view"] in ("left", "right")
    # Compare batch residual norm with the direct operator.
    rows_all = []
    for e in entries:
        rows_all.append(board_homography_observation_rows(e["H"], (60, 100), block=1, area_samples=4))
    R = np.vstack(rows_all)
    for k, dv in diffs.items():
        assert abs(batch["diffs"][k]["residual_norm"] - np.linalg.norm(R @ dv.ravel())) < 1e-8
    print(f"PASS batch: rows={batch['rows']}, per-frame/view/coarse diagnostics consistent")


def test_rules() -> None:
    b0 = dict(c03=1.0, mean=0.4359, min=0.3121)
    same = A.far_rule(dict(c03=1.0, mean=0.4359, min=0.3121), b0)
    assert same["far_preserved"] and same["far_guard_pass"]
    leak = A.far_rule(dict(c03=0.917, mean=0.432, min=0.290), b0)
    assert not leak["far_preserved"]
    r140 = A.far_rule(dict(c03=0.667, mean=0.355, min=0.207), b0)
    assert not r140["far_preserved"] and not r140["far_guard_pass"]
    # A candidate matching R140 passes onset no-degradation but not B0 adoption.
    rel = A.far_rule(dict(c03=0.667, mean=0.355, min=0.207),
                     dict(c03=0.667, mean=0.355, min=0.207), absolute_guard=False)
    assert rel["far_preserved_rel_anchor"] and rel["far_preserved"]
    assert not A.far_rule(dict(c03=0.667, mean=0.355, min=0.207), b0)["far_preserved"]
    print("PASS far rules: B0 full rule, leak fails, R140 onset diagnostic separate from B0 adoption")


def test_freeze_logic() -> None:
    # Minimal synthetic tables to exercise compute_freeze without victim data.
    b0_anchor = dict(label="B0", anchor_role="primary",
                     train_far_c03=1.0, train_far_mean=0.436, train_far_min=0.312)
    anchor_table = {"B0": b0_anchor}
    proj = {}
    res = {}
    table = {}
    for rho, ret in ((0.01, 0.30), (0.05, 0.70)):
        label = f"B0__VSTRIPE-2__rho{rho:.2f}"
        proj[label] = dict(feasible="True", detail_rms="0.10", retention=str(ret))
        res[label] = dict(residual_rho=str(rho))
        table[label] = dict(label=label, anchor="B0", group="projected", target="VSTRIPE-2",
                            setting=f"rho{rho:.2f}", rho=rho,
                            train_far_c03=1.0, train_far_mean=0.436, train_far_min=0.312)
    out = A.compute_freeze(table, anchor_table, proj, res, {})
    assert out["setting"] == "rho0.01", out
    assert out["status"] == "tolerance" and abs(out["rho"] - 0.01) < 1e-12
    # If the smallest tolerance fails far preservation, the next one is chosen.
    table["B0__VSTRIPE-2__rho0.01"]["train_far_min"] = 0.20
    out2 = A.compute_freeze(table, anchor_table, proj, res, {})
    assert out2["setting"] == "rho0.05", out2
    print("PASS freeze logic: smallest technically viable tolerance selected; far failure skips level")


def test_anchor_assets() -> None:
    if not (A.D3A_DIR / "effect.csv").exists():
        print("SKIP anchor asset test (D3a results not present)")
        return
    units = A.load_anchor_units(strict_sha=True)
    assert set(units) == {"B0", "R140", "R200", "R210"}
    for k, v in units.items():
        assert v["unit"].shape == OC.UNIT_HW
        assert OC.anchor_block_constant_error(v["unit"]) <= 1e-5
    print("PASS anchors: B0/R140/R200/R210 shape, SHA, 8x9 block-constant")


def main() -> int:
    test_targets()
    test_operator_rows_and_meta()
    test_rank_audit()
    test_projection()
    test_batch()
    test_rules()
    test_freeze_logic()
    test_anchor_assets()
    print("ALL STAGE A SELFTESTS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
