#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""Pure-NumPy self-test for the D2 G0/G1/G2 grid and readback operators.

Run locally or on the server:
    PYTHONPATH=src python experiments/probes/scale_multiplex/d2_scale_multiplex/d2_grid_selftest.py

No torch/model/data is needed; this is the mathematical half of Step 0.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from utils import d2_grid as G  # noqa: E402


def main() -> int:
    layout = G.get_layout()
    G.check_layout(layout)
    summary = layout.summary()

    print("D2 grid layout")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    metrics = G.selftest_arrays()
    print("\nD2 algebraic self-test")
    for k, v in metrics.items():
        print(f"  {k}: {v:.6e}")

    # Additional random batch / projection tests.
    rng = np.random.default_rng(20261228)
    b0 = rng.normal(scale=0.10, size=(2, 8, 9))
    w1 = G.project_w1(rng.normal(size=(2, 16, 18)), layout)
    b1 = G.lift1(b0, layout) + w1
    w2 = G.project_w2(rng.normal(size=(2, 32, 45)), layout)
    b2 = G.lift2(b1, layout) + w2

    errs = {
        "batch_C1_w1": float(np.max(np.abs(G.coarsen1(w1, layout)))),
        "batch_C2_w2": float(np.max(np.abs(G.coarsen2(w2, layout)))),
        "batch_C1_B1_B0": float(np.max(np.abs(G.coarsen1(b1, layout) - b0))),
        "batch_C2_B2_B1": float(np.max(np.abs(G.coarsen2(b2, layout) - b1))),
        "batch_C1C2_B2_B0": float(np.max(np.abs(G.coarsen1(G.coarsen2(b2, layout), layout) - b0))),
    }
    for k, v in errs.items():
        print(f"  {k}: {v:.6e}")
        if v > 1e-10:
            raise AssertionError(f"{k} failed: {v}")

    block = G.unit_from_b0(rng.normal(size=(1, 8, 9)), layout)
    if G.anchor_block_constant_error(block, layout) > 1e-10:
        raise AssertionError("block-constant anchor was not reconstructed exactly")
    if G.anchor_block_constant_error(rng.normal(size=(1, 32, 45)), layout) < 1e-3:
        raise AssertionError("random non-block-constant anchor was not detected")

    assert summary["dof_g1"] == 216
    assert summary["dof_g2_relative_g1"] == 1152
    assert summary["dof_total_beyond_g0"] == 1368

    # Exact per-parent projection: box + weighted-mean constraints, including saturation.
    ch1, wt1, _ = G.child_groups("g1", layout)
    b0_sat = np.zeros((1, 8, 9), dtype=np.float64)
    b0_sat.flat[:5] = [-0.5, 0.5, 0.49, -0.49, 0.0]
    raw = rng.normal(scale=0.2, size=(1, 16, 18))
    b1 = G.lift1(b0_sat, layout) + G.project_w1(raw, layout)
    x = b1.reshape(1, -1)[:, ch1.reshape(-1)].reshape(1, 72, 4)
    proj = G.project_parents_values(x, b0_sat.reshape(1, -1), wt1, eps=0.5)
    proj_min, proj_max = float(proj.min()), float(proj.max())
    mean_err = float(np.max(np.abs((proj * wt1).sum(-1) - b0_sat.reshape(1, -1))))
    print(f"  projection_min/max: {proj_min:.6f} / {proj_max:.6f}  mean_err: {mean_err:.3e}")
    if proj_min < -0.5 - 1e-9 or proj_max > 0.5 + 1e-9 or mean_err > 1e-8:
        raise AssertionError(f"parent projection failed: min={proj_min}, max={proj_max}, mean_err={mean_err}")

    print("\nD2 grid self-test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
