#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""Local CPU self-tests for Stage 0 helpers (no torch/cv2 required)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
for _p in (ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import d2_legibility_stage0 as S  # noqa: E402
from utils import d2_grid as G  # noqa: E402


def test_kmeans_1d() -> None:
    x = np.array([-0.5] * 10 + [0.0] * 5 + [0.5] * 10)
    c, lab = S._kmeans_1d(x, 2)
    assert c.shape == (2,) and lab.shape == x.shape
    assert np.all(np.diff(c) >= 0)
    assert c.min() >= -0.5 - 1e-9 and c.max() <= 0.5 + 1e-9
    q, c3, lab3 = S._quantize_cells(x.reshape(5, 5), 3)
    assert q.shape == (5, 5) and c3.shape == (3,)
    assert q.min() >= -0.5 - 1e-9 and q.max() <= 0.5 + 1e-9
    print("PASS kmeans/quantize")


def test_clarity_metrics() -> None:
    blocks = np.full((16, 18), -0.5, dtype=np.float64)
    blocks[:, 9:] = 0.5
    mc = S._clarity_metrics(blocks)
    assert mc["same_adj"] > 0.85, mc
    assert mc["midtone_frac"] == 0.0, mc
    assert mc["extreme_frac"] == 1.0, mc
    gray = np.linspace(-0.5, 0.5, 16 * 18).reshape(16, 18)
    mg = S._clarity_metrics(gray)
    assert mg["midtone_frac"] > mc["midtone_frac"]
    assert mg["extreme_frac"] < mc["extreme_frac"]
    print("PASS clarity metrics")


def test_full_energy() -> None:
    rng = np.random.default_rng(0)
    g0 = rng.uniform(-0.5, 0.5, size=(8, 9))
    b0 = G.unit_from_b0(g0)
    m = S._full_clarity_metrics(b0)
    assert abs(m["g0_energy_share"] - 1.0) < 1e-9
    assert abs(m["g1_energy_share"]) < 1e-9
    b1 = G.coarsen2(b0) + 0.1 * rng.normal(size=(16, 18))
    b1 = G.lift2(b1)
    m2 = S._full_clarity_metrics(b1)
    assert 0.0 <= m2["g1_energy_share"] <= 1.0
    print("PASS G0/G1 energy")


def test_contact_sheet() -> None:
    rng = np.random.default_rng(1)
    unit = G.unit_from_b0(rng.uniform(-0.5, 0.5, size=(8, 9)))
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "x.png"
        board = Path(td) / "b.png"
        clarity = dict(g0=S._clarity_metrics(G.b0_from_unit(unit)),
                       b1=S._clarity_metrics(G.coarsen2(unit)),
                       full=S._full_clarity_metrics(unit))
        S._contact_sheet("synthetic", unit, out, board, clarity)
        assert out.exists() and out.stat().st_size > 1000
        assert board.exists() and board.stat().st_size > 100
    print("PASS contact sheet")


def test_asset_conditions_if_present() -> None:
    anchor = ROOT / "results/temporal/scale_multiplex/D2/oldlogic/report/units/B0_zero.npy"
    h_run = ROOT / "results/temporal/scale_multiplex/D2/oldlogic/oldlogic_H_hinge"
    p_run = ROOT / "results/temporal/scale_multiplex/D2/oldlogic/oldlogic_P_parent"
    if not (anchor.exists() and h_run.is_dir() and p_run.is_dir()):
        print("SKIP asset conditions (local archived assets not present)")
        return
    import argparse
    args = argparse.Namespace(
        anchor=str(anchor), anchor_sha256="", h_run=str(h_run), p_run=str(p_run),
        h_r040=40, h_r060=60, p_r060=60,
    )
    conds, meta = S._build_conditions(args)
    assert [c["label"] for c in conds] == list(S.CONDITION_ORDER)
    S._check_condition_tiles(conds, meta)
    bad_meta = {k: dict(v) for k, v in meta.items() if k != "_inputs"}
    bad_meta[conds[0]["label"]]["tiles"] = [4, 5]
    try:
        S._check_condition_tiles(conds, bad_meta)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected tiles mismatch to raise")
    for c in conds:
        assert c["unit"].shape == S.UNIT_HW
        assert float(c["unit"].min()) >= -0.5 - 1e-6
        assert float(c["unit"].max()) <= 0.5 + 1e-6
    b0 = next(c["unit"] for c in conds if c["label"] == "B0_zero")
    g0 = G.b0_from_unit(b0)
    assert np.max(np.abs(b0 - G.unit_from_b0(g0))) < 1e-6
    print("PASS current-line asset conditions")


def main() -> int:
    test_kmeans_1d()
    test_clarity_metrics()
    test_full_energy()
    test_contact_sheet()
    test_asset_conditions_if_present()
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
