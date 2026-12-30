# -*- encoding: utf-8 -*-
"""Pure-NumPy board construction for D2 Stage 1 forward probes.

Stage 1 (``docs/scale_multiplex/d2/stage1/03a_protocol.md``) uses forward-only probes on
fixed boards.  This module builds those boards without touching the training code:

* the target anchor ``B0`` is a 32x45 G0 piecewise-constant unit (D3a r250);
* the D0 source boards ``EQDP`` / ``FULL1`` are 32x36 units repeated 5x across the 180-px
  usable board width, while ``B0`` is a 32x45 unit repeated 4x across it.  This geometry
  mismatch is resolved by a horizontal bilinear resampling of the source unit to the target
  45-px period (recorded in the Stage 1 settings document).  The original source board is
  also evaluated unchanged in Stage 1 Step 0;
* target fine detail is decomposed at the target G0 grid (4x5 board px) and split into a
  G1 piecewise-constant part and its G2 pixel residual, exactly matching the D2 hierarchy
  ``G0 -> G1 -> G2`` and the operators in :mod:`utils.d2_grid`;
* grafting preserves the target G0/G1 parent means exactly and projects child values into
  the tone box ``[-0.5, 0.5]`` with the same per-parent Euclidean projection that D2 uses.

No torch, no training, and no file I/O live here; the runner handles loading and scoring.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from . import d2_grid as G

# Target D2 geometry (unit 32x45, 4x4 tiles on the 128x181 patch) and the D0 source geometry
# (unit 32x36, 4x5 tiles on the same patch).  The 181st board column is DPABoard's zero pad.
TARGET_UNIT_HW: Tuple[int, int] = (G.UNIT_H, G.UNIT_W)
SOURCE_UNIT_HW: Tuple[int, int] = (32, 36)
BOARD_HW: Tuple[int, int] = (128, 181)
TARGET_TILES: Tuple[int, int] = (4, 4)
SOURCE_TILES: Tuple[int, int] = (4, 5)

# Default fixed seed for the matched-amplitude random control in Stage 1 Probe A.
RANDOM_CONTROL_SEED = 20261229


def _as_unit(unit: np.ndarray, shape: Tuple[int, int], label: str) -> np.ndarray:
    arr = np.asarray(unit, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape != shape:
        raise ValueError(f"{label}: expected shape {shape}, got {arr.shape}")
    return arr


def resize_bilinear(arr: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Resize a 2-D array with half-pixel-centre bilinear interpolation.

    The source and target are treated as images whose pixel centres are at integer indices.
    This is the usual ``cv2.INTER_LINEAR``/half-pixel convention, implemented with NumPy so
    the Stage 1 board construction can be unit-tested without OpenCV or torch.  Only vertical
    and horizontal scaling of the 32x36 source unit to 32x45 are used here (the height stays
    32, but both axes use the same formula).
    """
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"resize_bilinear expects 2-D input, got {a.shape}")
    h, w = a.shape
    th, tw = int(target_hw[0]), int(target_hw[1])
    if th <= 0 or tw <= 0:
        raise ValueError(f"invalid target shape {target_hw}")

    y = (np.arange(th, dtype=np.float64) + 0.5) * h / th - 0.5
    x = (np.arange(tw, dtype=np.float64) + 0.5) * w / tw - 0.5
    y = np.clip(y, 0.0, h - 1.0)
    x = np.clip(x, 0.0, w - 1.0)
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (y - y0)[:, None]
    wx = (x - x0)[None, :]
    top = (1.0 - wx) * a[y0][:, x0] + wx * a[y0][:, x1]
    bot = (1.0 - wx) * a[y1][:, x0] + wx * a[y1][:, x1]
    return (1.0 - wy) * top + wy * bot


def source_to_target_unit(source_unit: np.ndarray) -> np.ndarray:
    """Map a 32x36 D0 source unit to the 32x45 D2 target tiling by horizontal resampling."""
    u = _as_unit(source_unit, SOURCE_UNIT_HW, "source_unit")
    return resize_bilinear(u, TARGET_UNIT_HW)


def target_g0(unit: np.ndarray) -> np.ndarray:
    """G0 (8x9) block means of a 32x45 target unit."""
    u = _as_unit(unit, TARGET_UNIT_HW, "target_unit")
    return G.b0_from_unit(u)


def target_g0_envelope(unit: np.ndarray) -> np.ndarray:
    """Piecewise-constant G0 envelope of a 32x45 target unit."""
    return G.unit_from_b0(target_g0(unit))


def decompose_target_detail(unit: np.ndarray) -> Dict[str, object]:
    """Split a 32x45 target unit into G0 envelope, G1 detail and G2 residual.

    The returned fields are in unit space:
      * ``g0`` (8x9) and ``envelope`` (32x45, G0 piecewise constant);
      * ``detail = unit - envelope`` (zero mean within every G0 cell);
      * ``w1_g1`` (16x18) = C2 detail: G1 means of the detail, zero-mean within every G0
        parent (because the detail's G0 mean is zero);
      * ``w1_pix = U2(w1_g1)`` (32x45): G1 piecewise-constant part of the detail;
      * ``w2_pix = detail - w1_pix`` (32x45): G2 residual, zero mean within every G1 cell.

    This is the target-grid decomposition used by Probe A.  It is not the D0 envelope
    (which used a 12x13 leaf grid on the 32x36 source unit); D0 envelope is evaluated
    separately as a reference in Step 0.
    """
    u = _as_unit(unit, TARGET_UNIT_HW, "target_unit")
    g0 = G.b0_from_unit(u)
    env = G.unit_from_b0(g0)
    detail = u - env

    # G1 detail is the projection of detail onto piecewise-constant G1 cells.  Since
    # detail has zero G0 mean, C1(C2 detail) is zero and no extra mean removal is needed.
    w1_g1 = G.coarsen2(detail)
    w1_pix = G.lift2(w1_g1)
    w2_pix = detail - w1_pix

    detail_var = float(np.var(detail))
    w1_var = float(np.var(w1_pix))
    w2_var = float(np.var(w2_pix))
    stats = {
        "unit_min": float(u.min()),
        "unit_max": float(u.max()),
        "unit_std": float(u.std()),
        "g0_std": float(g0.std()),
        "detail_min": float(detail.min()),
        "detail_max": float(detail.max()),
        "detail_std": float(detail.std()),
        "w1_g1_min": float(w1_g1.min()),
        "w1_g1_max": float(w1_g1.max()),
        "w1_pix_std": float(np.std(w1_pix)),
        "w2_pix_std": float(np.std(w2_pix)),
        "w1_var_fraction": (w1_var / detail_var) if detail_var > 0 else 0.0,
        "w2_var_fraction": (w2_var / detail_var) if detail_var > 0 else 0.0,
        "detail_g0_mean_max": float(np.max(np.abs(G.coarsen1(w1_g1)))),
        "w2_g1_mean_max": float(np.max(np.abs(G.coarsen2(w2_pix)))),
        "identity_max_abs": float(np.max(np.abs(w1_pix + w2_pix - detail))),
    }
    return {
        "unit": u,
        "g0": g0,
        "envelope": env,
        "detail": detail,
        "w1_g1": w1_g1,
        "w1_pix": w1_pix,
        "w2_pix": w2_pix,
        "stats": stats,
    }


def _project_g1(b0_g0: np.ndarray, w1_g1: np.ndarray, scale: float, eps: float,
                iters: int) -> np.ndarray:
    """Project ``B0 + scale*w1`` onto the box + exact G0 means at G1 resolution."""
    base = G.lift1(b0_g0)
    vals = base + float(scale) * w1_g1
    children, weights, _ = G.child_groups("g1")
    x = vals.reshape(-1)[children]                     # (72, 4)
    target = b0_g0.reshape(-1)                         # (72,)
    prox = G.project_parents_values(
        x.reshape(1, -1, 4),
        target.reshape(1, -1),
        weights,
        eps=eps,
        iters=iters,
    ).reshape(-1)
    out = np.empty(vals.size, dtype=np.float64)
    out[children.reshape(-1)] = prox
    return out.reshape(G.G1_H, G.G1_W)


def _project_g2(b1_g1: np.ndarray, w2_pix: np.ndarray, scale: float, eps: float,
                iters: int) -> np.ndarray:
    """Project ``U2(B1) + scale*w2`` onto the box + exact G1 means at pixel resolution."""
    base = G.lift2(b1_g1)
    vals = base + float(scale) * w2_pix
    children, weights, mask = G.child_groups("g2")
    x = vals.reshape(-1)[children]                     # (288, 6), padding ignored by weight 0
    target = b1_g1.reshape(-1)                         # (288,)
    prox = G.project_parents_values(
        x.reshape(1, -1, 6),
        target.reshape(1, -1),
        weights,
        eps=eps,
        iters=iters,
    )
    real_idx = children[mask].reshape(-1)
    real_vals = prox[0][mask].reshape(-1)
    out = np.empty(vals.size, dtype=np.float64)
    out[real_idx] = real_vals
    return out.reshape(G.G2_H, G.G2_W)


def graft_unit(
    b0_g0: np.ndarray,
    w1_g1: Optional[np.ndarray] = None,
    w2_pix: Optional[np.ndarray] = None,
    *,
    scale: float = 1.0,
    eps: float = 0.5,
    iters: int = 80,
) -> Dict[str, object]:
    """Build an inherited target unit from B0 and optional G1/G2 detail.

    ``b0_g0`` is the (8x9) G0 parent state.  Supplying ``w1_g1`` builds a G1 inherited
    board; supplying ``w2_pix`` as well builds the nested two-level (G1+G2) board.  The
    returned unit is in [-0.5, 0.5], preserves the G0 target values exactly, and for the
    two-level case preserves the projected G1 values exactly.  A single shared ``scale`` is
    applied to both detail levels before the per-level box+mean projection.
    """
    b0_g0 = np.asarray(b0_g0, dtype=np.float64)
    if b0_g0.shape != (G.G0_H, G.G0_W):
        raise ValueError(f"b0_g0 expects shape {(G.G0_H, G.G0_W)}, got {b0_g0.shape}")
    if w1_g1 is None and w2_pix is None:
        unit = G.unit_from_b0(b0_g0)
        return {
            "unit": unit,
            "stage": "g0",
            "b1_g1": None,
            "audit": {
                "g0_readback_err": float(np.max(np.abs(target_g0(unit) - b0_g0))),
                "g1_readback_err": 0.0,
                "unit_min": float(unit.min()),
                "unit_max": float(unit.max()),
                "detail_std": 0.0,
            },
            "pre_projection": {},
        }

    base_g1 = G.lift1(b0_g0)
    if w1_g1 is None:
        w1_g1 = np.zeros_like(base_g1)
    w1_g1 = _as_unit_2d(w1_g1, (G.G1_H, G.G1_W), "w1_g1")
    pre_g1 = base_g1 + float(scale) * w1_g1
    b1_g1 = _project_g1(b0_g0, w1_g1, scale, eps, iters)
    b1_pix = G.lift2(b1_g1)

    if w2_pix is None:
        unit = b1_pix
        stage = "g1"
    else:
        w2_pix = _as_unit_2d(w2_pix, (G.G2_H, G.G2_W), "w2_pix")
        unit = _project_g2(b1_g1, w2_pix, scale, eps, iters)
        stage = "g2"

    b0_read = target_g0(unit)
    b1_read = G.coarsen2(unit)
    env = G.unit_from_b0(b0_g0)
    detail = unit - env
    audit = {
        "g0_readback_err": float(np.max(np.abs(b0_read - b0_g0))),
        "g1_readback_err": float(np.max(np.abs(b1_read - b1_g1))),
        "unit_min": float(unit.min()),
        "unit_max": float(unit.max()),
        "detail_std": float(detail.std()),
        "detail_min": float(detail.min()),
        "detail_max": float(detail.max()),
        "g1_detail_std": float((b1_pix - G.lift2(G.lift1(b0_g0))).std()),
        "g2_detail_std": float((unit - b1_pix).std()) if stage == "g2" else 0.0,
    }
    pre = {
        "g1_detail_std_before_projection": float((pre_g1 - base_g1).std()),
        "g1_min_before_projection": float(pre_g1.min()),
        "g1_max_before_projection": float(pre_g1.max()),
    }
    return {
        "unit": unit,
        "stage": stage,
        "b1_g1": b1_g1 if stage in ("g1", "g2") else None,
        "audit": audit,
        "pre_projection": pre,
    }


def _as_unit_2d(arr: np.ndarray, shape: Tuple[int, int], label: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.shape != shape:
        raise ValueError(f"{label}: expected shape {shape}, got {a.shape}")
    return a


def random_matched_detail(
    w1_std: float,
    w2_std: float,
    seed: int = RANDOM_CONTROL_SEED,
) -> Dict[str, object]:
    """Zero-mean random G1/G2 detail with matched pixel-space RMS amplitudes.

    The G1 field has zero weighted mean per G0 parent; the G2 field has zero mean per G1
    parent.  ``w1_std`` is the target RMS of the lifted G1 detail in pixel space (matching
    ``w1_pix`` from :func:`decompose_target_detail`); ``w2_std`` is the target RMS of the G2
    residual in pixel space.  The same fixed seed is used for every source/scale control;
    the amplitude matching is what makes it a specificity control.
    """
    rng = np.random.default_rng(int(seed))

    r1 = G.project_w1(rng.normal(size=(G.G1_H, G.G1_W)))
    r1_pix = G.lift2(r1)
    r1_std = float(np.std(r1_pix))
    if w1_std > 0 and r1_std > 0:
        r1 = r1 * (float(w1_std) / r1_std)
    else:
        r1 = np.zeros_like(r1)
    w1_pix = G.lift2(r1)

    r2 = G.project_w2(rng.normal(size=(G.G2_H, G.G2_W)))
    r2_std = float(np.std(r2))
    if w2_std > 0 and r2_std > 0:
        r2 = r2 * (float(w2_std) / r2_std)
    else:
        r2 = np.zeros_like(r2)

    return {
        "w1_g1": r1,
        "w1_pix": w1_pix,
        "w2_pix": r2,
        "stats": {
            "seed": int(seed),
            "target_w1_pix_std": float(w1_std),
            "target_w2_pix_std": float(w2_std),
            "actual_w1_pix_std": float(np.std(w1_pix)),
            "actual_w2_pix_std": float(np.std(r2)),
            "w1_g0_mean_max": float(np.max(np.abs(G.coarsen1(r1)))),
            "w2_g1_mean_max": float(np.max(np.abs(G.coarsen2(r2)))),
        },
    }


def g2_structured_pattern(kind: str) -> np.ndarray:
    """Unit-RMS, zero-mean-per-G1 structured G2 pixel pattern.

    ``kind`` is ``"checkerboard"`` (alternating in both axes) or ``"horizontal_stripe"``
    (alternating by row).  Both patterns have zero mean inside every 2x2 / 2x3 G1 cell by
    construction; the explicit projection removes any floating-point residual before the RMS
    normalisation.  The pattern is then scaled by the caller to its target detail RMS.
    """
    y, x = np.indices((G.G2_H, G.G2_W))
    if kind == "checkerboard":
        p = np.where((x + y) % 2 == 0, 1.0, -1.0)
    elif kind == "horizontal_stripe":
        p = np.where(y % 2 == 0, 1.0, -1.0)
    else:
        raise ValueError(f"unknown structured G2 pattern: {kind!r}")
    p = p.astype(np.float64)
    p = p - G.lift2(G.coarsen2(p))
    rms = float(np.sqrt(np.mean(p * p)))
    if rms <= 0:
        raise ValueError(f"degenerate structured G2 pattern: {kind!r}")
    return p / rms


G0_MICROTEXTURE_KINDS = ("checker", "hstripe", "vstripe", "diag", "mosaic2", "random")


def g0_microtexture_pattern(kind: str) -> np.ndarray:
    """Unit-RMS, zero-mean-per-G0 microtexture pattern on the 32x45 target grid.

    The patterns are full-grid organizations (not per-block phase-reset tiles) with fixed
    formulas, then projected to zero mean inside every G0 (4x5) grain and normalised to unit
    RMS.  They are intended to be decomposed at G1/G2 and grafted with exact G0 readback:

    * ``checker``  : 1-px checkerboard; preserves G1 exactly (like Probe B CHECKER).
    * ``hstripe``  : 1-px horizontal stripes; preserves G1 exactly (like Probe B HSTRIPE).
    * ``vstripe``  : 1-px vertical stripes; small G1 component after G0 projection.
    * ``diag``     : diagonal bands of period 4; moderate G1 component.
    * ``mosaic2``  : 2x2 block checker; larger G1 component.
    * ``random``   : fixed-seed matched random microtexture; control with the largest G1
                     component.

    For ``checker`` and ``hstripe`` the formula matches :func:`g2_structured_pattern`, so
    scaling by the Probe B structured RMS reproduces the Probe B CHECKER/HSTRIPE s=1.00
    boards; the runner uses this as an exact bridge.
    """
    if kind not in G0_MICROTEXTURE_KINDS:
        raise ValueError(f"unknown G0 microtexture pattern: {kind!r}")
    y, x = np.indices((G.G2_H, G.G2_W))
    if kind == "checker":
        p = np.where((x + y) % 2 == 0, 1.0, -1.0)
    elif kind == "hstripe":
        p = np.where(y % 2 == 0, 1.0, -1.0)
    elif kind == "vstripe":
        p = np.where(x % 2 == 0, 1.0, -1.0)
    elif kind == "diag":
        p = np.where((x + y) % 4 < 2, 1.0, -1.0)
    elif kind == "mosaic2":
        p = np.where(((x // 2) + (y // 2)) % 2 == 0, 1.0, -1.0)
    else:  # random
        p = np.random.default_rng(RANDOM_CONTROL_SEED).normal(size=(G.G2_H, G.G2_W))
    p = p.astype(np.float64)
    p = p - target_g0_envelope(p)
    rms = float(np.sqrt(np.mean(p * p)))
    if rms <= 0:
        raise ValueError(f"degenerate G0 microtexture pattern: {kind!r}")
    return p / rms


def unit_array_stats(unit: np.ndarray) -> Dict[str, float]:
    """Small summary used by runners and tests for any 32x45 target unit."""
    u = _as_unit(unit, TARGET_UNIT_HW, "target_unit")
    g0 = G.b0_from_unit(u)
    detail = u - G.unit_from_b0(g0)
    return {
        "min": float(u.min()),
        "max": float(u.max()),
        "std": float(u.std()),
        "g0_block_constant_err": float(G.anchor_block_constant_error(u)),
        "detail_std": float(detail.std()),
    }


# --------------------------------------------------------------------------- Probe C controls
def parent_mean_deviations(unit: np.ndarray, anchor: np.ndarray) -> Dict[str, float]:
    """Max absolute G0/G1 parent-mean deviation of ``unit`` from the B0 anchor state."""
    u = _as_unit(unit, TARGET_UNIT_HW, "unit")
    a = _as_unit(anchor, TARGET_UNIT_HW, "anchor")
    b0_g0 = target_g0(a)
    return {
        "g0_mean_deviation_from_b0_max": float(np.max(np.abs(target_g0(u) - b0_g0))),
        "g1_mean_deviation_from_b0_max": float(
            np.max(np.abs(G.coarsen2(u) - G.lift1(b0_g0)))
        ),
    }


def random_free_detail(seed: int = RANDOM_CONTROL_SEED) -> np.ndarray:
    """Full-grid i.i.d. Gaussian detail with zero global mean and unit RMS.

    Unlike :func:`random_matched_detail`, this control is not projected to zero mean on any
    G0/G1 parent, so it has the same free parent-mean degrees of freedom as the unconstrained
    source-detail control in Probe C.  It is deterministic for the fixed Stage 1 seed.
    """
    rng = np.random.default_rng(int(seed))
    r = rng.normal(size=TARGET_UNIT_HW).astype(np.float64)
    r = r - float(r.mean())
    std = float(r.std())
    if std <= 0:
        raise ValueError("degenerate random free detail")
    return r / std


def scaled_clipped_unit(
    anchor: np.ndarray,
    detail: np.ndarray,
    target_detail_std: float,
    *,
    max_scale: float = 8.0,
) -> Dict[str, object]:
    """Add ``scale*detail`` to B0 with tone clipping only (no parent-mean projection).

    The scale is solved so that the **post-clipping** pixel detail RMS
    ``std(clip(B0 + scale*detail) - B0)`` equals ``target_detail_std``.  This is the
    free/unconstrained construction used by Probe C: parent means are deliberately not
    preserved and clipping is the only tone constraint.
    """
    a = _as_unit(anchor, TARGET_UNIT_HW, "anchor")
    d = _as_unit(detail, TARGET_UNIT_HW, "detail")
    target = float(target_detail_std)
    if not np.isfinite(target) or target < 0:
        raise ValueError(f"invalid target_detail_std: {target_detail_std}")

    def build(scale: float) -> Tuple[np.ndarray, np.ndarray]:
        raw = a + float(scale) * d
        board = np.clip(raw, -0.5, 0.5)
        return raw, board

    if target == 0.0:
        scale = 0.0
        raw, board = build(scale)
    else:
        hi = 1.0
        while True:
            _, hist = build(hi)
            if float((hist - a).std()) >= target:
                break
            if hi >= max_scale:
                raise ValueError(
                    f"could not reach target detail std {target:.6f} within scale {max_scale}"
                )
            hi *= 2.0
        lo = 0.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            _, mid_board = build(mid)
            if float((mid_board - a).std()) < target:
                lo = mid
            else:
                hi = mid
        scale = 0.5 * (lo + hi)
        raw, board = build(scale)

    clipped = (raw < -0.5) | (raw > 0.5)
    return {
        "unit": board,
        "scale": float(scale),
        "target_detail_std": target,
        "pre_projection_detail_std": float(scale * d.std()),
        "actual_detail_std": float((board - a).std()),
        "clip_fraction": float(clipped.mean()),
        "raw_min": float(raw.min()),
        "raw_max": float(raw.max()),
        "mean_shift": float(board.mean() - a.mean()),
        **parent_mean_deviations(board, a),
    }


def flat_coarse_unit(
    anchor: np.ndarray,
    inherited_unit: np.ndarray,
    *,
    const: Optional[float] = None,
) -> Dict[str, object]:
    """Flat-coarse-envelope control: constant envelope + the inherited board's detail.

    The constant defaults to the B0 unit mean, so the flat control keeps B0's global tone while
    removing all G0 coarse structure.  The detail is the exact inherited detail
    (``inherited_unit - B0``); tone clipping is applied only where needed (a handful of pixels
    sit just outside the tone range at the B0 mean).
    """
    a = _as_unit(anchor, TARGET_UNIT_HW, "anchor")
    inh = _as_unit(inherited_unit, TARGET_UNIT_HW, "inherited_unit")
    detail = inh - a
    c = float(a.mean()) if const is None else float(const)
    raw = c + detail
    board = np.clip(raw, -0.5, 0.5)
    clipped = (raw < -0.5) | (raw > 0.5)
    return {
        "unit": board,
        "flat_envelope_const": c,
        "clip_fraction": float(clipped.mean()),
        "raw_min": float(raw.min()),
        "raw_max": float(raw.max()),
        "detail_identity_max_abs_diff": float(np.max(np.abs((board - c) - detail))),
        "mean_shift": float(board.mean() - a.mean()),
        **parent_mean_deviations(board, a),
    }
