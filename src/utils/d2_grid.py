# -*- encoding: utf-8 -*-
"""D2 scale-inherited refinement: fixed integer grid layout and pooling/lifting maps.

This module is intentionally torch-free: it only builds and checks the grid geometry and
dense linear maps for the three D2 levels (G0 8x9, G1 16x18, G2 32x45).  The torch board
wrapper in ``utils.d2_hierarchy`` converts these maps to tensors on the selected device.

Layout (unit 32x45 board px, baseline leaf 8x9, cell 4x5 board px):

* G0: 8x9 cells, each 4 rows x 5 cols.
* G1: 16x18 cells.  Each G0 cell splits into 2x2 children:
    - rows 4 -> 2 + 2
    - cols 5 -> 2 + 3 (fixed left-to-right order)
  so G1 cells are 2x2 or 2x3 board px, with areas 4/6 px^2.
* G2: 32x45 unit pixels.  Each G1 cell splits into its 1x1 pixels: 2x2 or 2x3 children.

Operators:
  C1: G1 -> G0  (area-weighted mean over the four G1 children of each G0 cell)
  U1: G0 -> G1  (piecewise-constant lift)
  C2: G2 -> G1  (mean over the pixels of each G1 cell)
  U2: G1 -> G2  (piecewise-constant lift)
  C1 U1 = I, C2 U2 = I.

The integer partition is deliberate: a uniform 16x18 raster would need 2.5-px wide columns
inside the baseline's 5-px coarse cells.  Splitting 5 into 2+3 keeps every child aligned to
the 32x45 pixel grid and makes the coarse readback exact in float arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

UNIT_H, UNIT_W = 32, 45
G0_H, G0_W = 8, 9
G1_H, G1_W = 16, 18
G2_H, G2_W = 32, 45
PARENT_AREA = 20.0  # 4x5 board px


@dataclass(frozen=True)
class D2GridLayout:
    """Immutable geometry + dense operators for the D2 hierarchy."""

    g1_parent: np.ndarray  # (16, 18) int64 -> flat G0 parent index [0, 72)
    g1_area: np.ndarray  # (16, 18) float64 -> child area in px^2 (4 or 6)
    g2_parent: np.ndarray  # (32, 45) int64 -> flat G1 parent index [0, 288)
    g2_count: np.ndarray  # (16, 18) int64 -> number of G2 pixels in each G1 cell
    C1: np.ndarray  # (72, 288) = shared-numerator weighted coarse-graining
    C2: np.ndarray  # (288, 1440) = mean over each G1 cell's pixels
    U1: np.ndarray  # (288, 72) = lift G0 -> G1
    U2: np.ndarray  # (1440, 288) = lift G1 -> G2

    def summary(self) -> Dict[str, object]:
        """Small serialisable manifest for preflight/audit logs."""
        return {
            "unit_hw": [UNIT_H, UNIT_W],
            "g0_hw": [G0_H, G0_W],
            "g1_hw": [G1_H, G1_W],
            "g2_hw": [G2_H, G2_W],
            "g0_cell_px": [4, 5],
            "g1_row_split_px": [2, 2],
            "g1_col_split_px": [2, 3],
            "g1_child_areas_px2": sorted(set(int(v) for v in self.g1_area.ravel())),
            "g2_pixels_per_g1_cell": sorted(set(int(v) for v in self.g2_count.ravel())),
            "g1_parent_count_per_g0": 4,
            "dof_g1": int(G1_H * G1_W - G0_H * G0_W),
            "dof_g2_relative_g1": int(G2_H * G2_W - G1_H * G1_W),
            "dof_total_beyond_g0": int(G2_H * G2_W - G0_H * G0_W),
        }


def _build_maps() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # G1 children: rows 4 -> 2+2; cols 5 -> 2+3.
    g1_parent = np.empty((G1_H, G1_W), dtype=np.int64)
    g1_area = np.empty((G1_H, G1_W), dtype=np.float64)
    for y in range(G1_H):
        for x in range(G1_W):
            g1_parent[y, x] = (y // 2) * G0_W + (x // 2)
            width = 2 if (x % 2 == 0) else 3
            g1_area[y, x] = 2.0 * width

    # G2 pixels -> G1 parent.
    g2_parent = np.empty((G2_H, G2_W), dtype=np.int64)
    for y in range(G2_H):
        for x in range(G2_W):
            coarse_col, off = divmod(x, 5)
            g1_col = 2 * coarse_col + (0 if off < 2 else 1)
            g2_parent[y, x] = (y // 2) * G1_W + g1_col

    g2_count = np.bincount(g2_parent.ravel(), minlength=G1_H * G1_W).reshape(G1_H, G1_W)
    assert g2_count.min() == 4 and g2_count.max() == 6, "unexpected G1 cell child count"

    # Dense operators.  Row/col convention: C @ vec_in -> vec_out.
    C1 = np.zeros((G0_H * G0_W, G1_H * G1_W), dtype=np.float64)
    C1[g1_parent.ravel(), np.arange(G1_H * G1_W)] = g1_area.ravel() / PARENT_AREA

    C2 = np.zeros((G1_H * G1_W, G2_H * G2_W), dtype=np.float64)
    C2[g2_parent.ravel(), np.arange(G2_H * G2_W)] = 1.0 / g2_count.ravel()[g2_parent.ravel()]

    U1 = np.zeros((G1_H * G1_W, G0_H * G0_W), dtype=np.float64)
    U1[np.arange(G1_H * G1_W), g1_parent.ravel()] = 1.0

    U2 = np.zeros((G2_H * G2_W, G1_H * G1_W), dtype=np.float64)
    U2[np.arange(G2_H * G2_W), g2_parent.ravel()] = 1.0

    return g1_parent, g1_area, g2_parent, g2_count, C1, C2, U1, U2


_LAYOUT: D2GridLayout | None = None


def get_layout() -> D2GridLayout:
    """Return the singleton D2 grid layout (maps are read-only by convention)."""
    global _LAYOUT
    if _LAYOUT is None:
        maps = _build_maps()
        _LAYOUT = D2GridLayout(*maps)
        check_layout(_LAYOUT)
    return _LAYOUT


def _apply_dense(mat: np.ndarray, x: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
    """Apply a dense (out, in) operator to the last two dims of x (..., in_h, in_w)."""
    x = np.asarray(x)
    lead = x.shape[:-2]
    flat = x.reshape(-1, mat.shape[1])
    out = flat @ mat.T
    return out.reshape(lead + out_hw)


def coarsen1(x: np.ndarray, layout: D2GridLayout | None = None) -> np.ndarray:
    """C1: G1 (...,16,18) -> G0 (...,8,9), area-weighted parent mean."""
    L = layout or get_layout()
    return _apply_dense(L.C1, x, (G0_H, G0_W))


def coarsen2(x: np.ndarray, layout: D2GridLayout | None = None) -> np.ndarray:
    """C2: G2 (...,32,45) -> G1 (...,16,18), mean over each G1 cell's pixels."""
    L = layout or get_layout()
    return _apply_dense(L.C2, x, (G1_H, G1_W))


def lift1(x: np.ndarray, layout: D2GridLayout | None = None) -> np.ndarray:
    """U1: G0 (...,8,9) -> G1 (...,16,18), piecewise-constant lift."""
    L = layout or get_layout()
    return _apply_dense(L.U1, x, (G1_H, G1_W))


def lift2(x: np.ndarray, layout: D2GridLayout | None = None) -> np.ndarray:
    """U2: G1 (...,16,18) -> G2 (...,32,45), piecewise-constant lift."""
    L = layout or get_layout()
    return _apply_dense(L.U2, x, (G2_H, G2_W))


def project_w1(w: np.ndarray, layout: D2GridLayout | None = None) -> np.ndarray:
    """Remove each G0 parent's area-weighted mean from a G1 detail field."""
    L = layout or get_layout()
    return np.asarray(w) - lift1(coarsen1(w, L), L)


def project_w2(w: np.ndarray, layout: D2GridLayout | None = None) -> np.ndarray:
    """Remove each G1 parent's pixel mean from a G2 detail field."""
    L = layout or get_layout()
    return np.asarray(w) - lift2(coarsen2(w, L), L)


def b0_from_unit(unit: np.ndarray, layout: D2GridLayout | None = None) -> np.ndarray:
    """Extract the G0 coarse parent values from a full 32x45 unit."""
    L = layout or get_layout()
    return coarsen1(coarsen2(unit, L), L)


def unit_from_b0(b0: np.ndarray, layout: D2GridLayout | None = None) -> np.ndarray:
    """Lift G0 parent values to a full 32x45 piecewise-constant unit."""
    L = layout or get_layout()
    return lift2(lift1(b0, L), L)


def anchor_block_constant_error(unit: np.ndarray, layout: D2GridLayout | None = None) -> float:
    """Max |unit - U2 U1 C1 C2 unit|; zero iff the anchor is constant on G0 cells."""
    L = layout or get_layout()
    return float(np.max(np.abs(np.asarray(unit) - unit_from_b0(b0_from_unit(unit, L), L))))


def check_layout(layout: D2GridLayout | None = None, *, atol: float = 1e-10) -> None:
    """Assert the core identities/invariants; raises AssertionError with diagnostics."""
    L = layout or get_layout()
    assert L.C1.shape == (72, 288), L.C1.shape
    assert L.C2.shape == (288, 1440), L.C2.shape
    assert L.U1.shape == (288, 72), L.U1.shape
    assert L.U2.shape == (1440, 288), L.U2.shape

    # Each G0 parent has exactly 4 children and total area 20.
    for p in range(G0_H * G0_W):
        idx = np.flatnonzero(L.g1_parent.ravel() == p)
        assert len(idx) == 4, (p, len(idx))
        area = L.g1_area.ravel()[idx]
        assert abs(area.sum() - PARENT_AREA) < atol, (p, area)
        assert L.C1[p].sum() == 1.0

    # Every G1 parent has 4 or 6 pixels; every C2 row sums to one.
    for p in range(G1_H * G1_W):
        n = int(L.g2_count.ravel()[p])
        assert n in (4, 6), (p, n)
        assert L.g2_count.ravel()[p] == int(np.sum(L.g2_parent.ravel() == p))
        assert np.isclose(L.C2[p].sum(), 1.0, atol=atol)

    # Perfect reconstruction: C1 U1 = I_72 and C2 U2 = I_288.
    e1 = np.max(np.abs(L.C1 @ L.U1 - np.eye(G0_H * G0_W)))
    e2 = np.max(np.abs(L.C2 @ L.U2 - np.eye(G1_H * G1_W)))
    assert e1 < atol, f"C1 U1 error {e1}"
    assert e2 < atol, f"C2 U2 error {e2}"

    # Lifting preserves constant fields; coarse-graining is exact for blocks.
    e3 = np.max(np.abs(L.C1 @ L.U1 @ np.arange(G0_H * G0_W) - np.arange(G0_H * G0_W)))
    e4 = np.max(np.abs(L.C2 @ L.U2 @ np.arange(G1_H * G1_W) - np.arange(G1_H * G1_W)))
    assert e3 < atol and e4 < atol, (e3, e4)

    # Rank checks: dim W1 = 216, dim W2 = 1152.
    assert np.linalg.matrix_rank(L.C1) == G0_H * G0_W
    assert np.linalg.matrix_rank(L.C2) == G1_H * G1_W


def child_groups(level: str, layout: D2GridLayout | None = None):
    """Return padded child-index/weight/mask tables for per-parent projection.

    Returns ``(children, weights, mask)`` with shapes ``(P, K)``:
      * level='g1': P=72, K=4, G1 children per G0 parent, area/20 weights.
      * level='g2': P=288, K=6, pixels per G1 parent; the last two slots are padding
        (weight 0, mask False) for the 4-child cells.
    """
    L = layout or get_layout()
    if level == "g1":
        parent = L.g1_parent.reshape(-1)
        area = L.g1_area.reshape(-1)
        n_parent, k = G0_H * G0_W, 4
        weights_all = area / PARENT_AREA
    elif level == "g2":
        parent = L.g2_parent.reshape(-1)
        counts = L.g2_count.reshape(-1)
        n_parent, k = G1_H * G1_W, 6
        weights_all = 1.0 / counts[parent]
    else:
        raise ValueError(f"unknown level {level!r}")

    children = np.zeros((n_parent, k), dtype=np.int64)
    weights = np.zeros((n_parent, k), dtype=np.float64)
    mask = np.zeros((n_parent, k), dtype=bool)
    for p in range(n_parent):
        idx = np.flatnonzero(parent == p)
        assert len(idx) <= k, (level, p, len(idx))
        children[p, : len(idx)] = idx
        weights[p, : len(idx)] = weights_all[idx]
        mask[p, : len(idx)] = True
    return children, weights, mask


def project_parents_values(
    x: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    eps: float = 0.5,
    iters: int = 80,
) -> np.ndarray:
    """Euclidean projection of child values onto box AND weighted-mean constraints.

    For each parent, solves
        min 0.5 ||x - y||^2  s.t.  sum_k w_k x_k = target,  -eps <= x_k <= eps
    through bisection on the Lagrange multiplier:
        x_k(lam) = clip(y_k - lam * w_k, -eps, eps),
        sum_k w_k x_k(lam) = target.

    ``x``/``target`` may have arbitrary leading dims; ``weights`` has shape (P,K) and
    must sum to 1 over each parent.  Zero weights are padding and do not constrain the
    matching padded y values.  Returns x_proj with the same shape as x.
    """
    y = np.asarray(x, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    eps = float(eps)
    assert y.shape[-2:] == w.shape, (y.shape, w.shape)
    assert y.shape[:-1] == b.shape, (y.shape, b.shape)
    assert np.allclose(w.sum(axis=-1), 1.0, atol=1e-12), "weights must sum to 1 per parent"
    positive = w[w > 0]
    assert positive.size > 0
    w_min = float(positive.min())

    max_abs = np.max(np.abs(y), axis=-1)
    L = (max_abs + eps) / w_min + 1.0
    lo = -L
    hi = L
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        z = np.clip(y - mid[..., None] * w, -eps, eps)
        s = np.sum(z * w, axis=-1)
        above = s > b
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    mid = 0.5 * (lo + hi)
    return np.clip(y - mid[..., None] * w, -eps, eps)


def selftest_arrays() -> Dict[str, float]:
    """Run a deterministic numpy smoke test; return key residuals for logging/tests."""
    L = get_layout()
    rng = np.random.default_rng(20261228)

    b0 = rng.normal(scale=0.12, size=(G0_H, G0_W))
    b1 = lift1(b0, L) + project_w1(rng.normal(scale=0.05, size=(G1_H, G1_W)))
    b2 = lift2(b1, L) + project_w2(rng.normal(scale=0.10, size=(G2_H, G2_W)))

    return {
        "C1_b1_minus_b0": float(np.max(np.abs(coarsen1(b1, L) - b0))),
        "C2_b2_minus_b1": float(np.max(np.abs(coarsen2(b2, L) - b1))),
        "C1C2_b2_minus_b0": float(np.max(np.abs(coarsen1(coarsen2(b2, L), L) - b0))),
        "C1U1_eye_err": float(np.max(np.abs(L.C1 @ L.U1 - np.eye(G0_H * G0_W)))),
        "C2U2_eye_err": float(np.max(np.abs(L.C2 @ L.U2 - np.eye(G1_H * G1_W)))),
        "block_constant_err": float(np.max(np.abs(unit_from_b0(b0, L) - lift2(lift1(b0, L), L)))),
        "dof_g1": float(L.summary()["dof_g1"]),
        "dof_g2_relative_g1": float(L.summary()["dof_g2_relative_g1"]),
        "dof_total_beyond_g0": float(L.summary()["dof_total_beyond_g0"]),
    }


if __name__ == "__main__":  # manual smoke: python -m utils.d2_grid
    metrics = selftest_arrays()
    for k, v in metrics.items():
        print(f"{k}: {v:.3e}")
    print("D2 grid self-test OK")
