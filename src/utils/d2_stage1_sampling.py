# -*- encoding: utf-8 -*-
"""Actual-far sampling observation operator for D2 Stage 1 Probe C.

Probe C asks whether a stronger, sampling-aware constraint than the C1/C2 block-mean
inheritance can keep the actual far response while retaining mid response.  This module
implements the geometric observation operator used for that constraint:

* given a board-to-frame homography for a far frame and view, map the *destination* pixel
  footprints back to board coordinates using the same area-sampling convention as the
  faithful renderer (``area_samples=4`` midpoint quadrature);
* group fully board-covered destination pixels into aligned ``block x block`` blocks;
* fold the 4x4 tiled board back to the 32x45 unit and build one row per block, so that
  ``row @ unit_detail`` is the average rendered detail contribution of that far block.

The resulting linear operator A is used with a pre-registered **far-detail RMS tolerance**:
find the minimum-change detail ``d'`` in the exact G1/G0 parent-mean nullspace such that
``||A d'|| <= tolerance * ||A d||``.  This is a closed-form ridge projection; no training, no
victim gradients, and no optimizer step.

The module is pure NumPy so the geometry, operator construction and projection can be tested on
the local machine without torch or the dataset.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import d2_grid as G

# Target unit and board geometry fixed by the Stage 1 protocol.
UNIT_HW: Tuple[int, int] = (G.G2_H, G.G2_W)       # 32 x 45
BOARD_HW: Tuple[int, int] = (128, 181)            # 181st column is DPABoard zero pad
USABLE_BOARD_HW: Tuple[int, int] = (128, 180)     # 4 x 4 tiles of the 32x45 unit

DEFAULT_BLOCK = 2
DEFAULT_AREA_SAMPLES = 4


def _validate_homography(H: np.ndarray) -> np.ndarray:
    h = np.asarray(H, dtype=np.float64)
    if h.shape != (3, 3):
        raise ValueError(f"homography must be 3x3, got {h.shape}")
    if not np.all(np.isfinite(h)):
        raise ValueError("homography contains NaN/Inf")
    det = float(np.linalg.det(h))
    if not np.isfinite(det) or abs(det) < 1e-18:
        raise ValueError(f"singular homography (det={det:.3e})")
    return h


def _project_patch_corners(H: np.ndarray, patch_hw: Tuple[int, int]) -> np.ndarray:
    ph, pw = int(patch_hw[0]), int(patch_hw[1])
    corners = np.array([[0.0, 0.0], [pw, 0.0], [pw, ph], [0.0, ph]], dtype=np.float64)
    hom = np.concatenate([corners, np.ones((4, 1), dtype=np.float64)], axis=1)
    mapped = hom @ H.T
    if np.any(mapped[:, 2] <= 1e-12):
        raise ValueError("patch corner maps behind the camera under homography")
    return mapped[:, :2] / mapped[:, 2:3]


def board_homography_observation_rows(
    H: np.ndarray,
    image_hw: Tuple[int, int],
    *,
    block: int = DEFAULT_BLOCK,
    area_samples: int = DEFAULT_AREA_SAMPLES,
    patch_hw: Tuple[int, int] = BOARD_HW,
    usable_board_hw: Tuple[int, int] = USABLE_BOARD_HW,
    unit_hw: Tuple[int, int] = UNIT_HW,
    return_meta: bool = False,
):
    """Return one row per fully board-covered ``block x block`` far image block.

    ``H`` maps patch/board coordinates (renderer convention) to frame pixel coordinates.
    Destination pixels are at integer image indices (as in ``render_patch_torch``), with
    ``area_samples x area_samples`` midpoint sub-samples spread over each pixel footprint.
    A block is included only if every sub-sample maps inside the usable (non-padded) board
    interior, so border alpha and occlusion handling are deliberately outside this operator.

    Each returned row sums to one and maps a 32x45 unit detail to that block's average
    rendered detail contribution (in board-value units).

    When ``return_meta=True``, also return one diagnostic mapping per row:
    ``mean_board_u``/``mean_board_v`` (area-weighted footprint centre in board px) and
    ``unit_coarse_row``/``unit_coarse_col`` (mode over sub-samples of the folded 8x9
    coarse cell containing the samples).  Metadata are for reporting only; changing it has
    no effect on the operator rows.
    """
    H = _validate_homography(H)
    if block < 1 or area_samples < 1:
        raise ValueError("block and area_samples must be positive")
    if tuple(unit_hw) != UNIT_HW:
        raise ValueError(f"unit_hw must be {UNIT_HW}, got {unit_hw}")
    if tuple(usable_board_hw) != USABLE_BOARD_HW:
        raise ValueError(f"usable_board_hw must be {USABLE_BOARD_HW}, got {usable_board_hw}")

    img_h, img_w = int(image_hw[0]), int(image_hw[1])
    if img_h <= 0 or img_w <= 0:
        raise ValueError(f"invalid image_hw {image_hw}")
    Hinv = np.linalg.inv(H)

    corners_frame = _project_patch_corners(H, patch_hw)
    x_lo = max(0, int(math.floor(float(corners_frame[:, 0].min()))))
    x_hi = min(img_w - 1, int(math.ceil(float(corners_frame[:, 0].max()))))
    y_lo = max(0, int(math.floor(float(corners_frame[:, 1].min()))))
    y_hi = min(img_h - 1, int(math.ceil(float(corners_frame[:, 1].max()))))
    if x_lo > x_hi or y_lo > y_hi:
        empty = np.empty((0, UNIT_HW[0] * UNIT_HW[1]), dtype=np.float64)
        return (empty, []) if return_meta else empty

    # Blocks are aligned to the absolute image grid, so a block never straddles the image edge.
    x0_start = int(math.ceil(x_lo / block) * block)
    y0_start = int(math.ceil(y_lo / block) * block)
    if x0_start + block - 1 > x_hi or y0_start + block - 1 > y_hi:
        empty = np.empty((0, UNIT_HW[0] * UNIT_HW[1]), dtype=np.float64)
        return (empty, []) if return_meta else empty

    k = int(area_samples)
    offs = (np.arange(k, dtype=np.float64) + 0.5) / float(k) - 0.5
    off_x, off_y = np.meshgrid(offs, offs, indexing="xy")
    off_x = off_x.ravel()
    off_y = off_y.ravel()
    n_sub = k * k

    usable_h, usable_w = USABLE_BOARD_HW
    uh, uw = UNIT_HW
    rows: List[np.ndarray] = []
    meta: List[Dict[str, object]] = []
    eps = 1e-9

    for y0 in range(y0_start, y_hi - block + 2, block):
        for x0 in range(x0_start, x_hi - block + 2, block):
            px = np.arange(x0, x0 + block, dtype=np.float64)
            py = np.arange(y0, y0 + block, dtype=np.float64)
            gx, gy = np.meshgrid(px, py, indexing="xy")
            sx = gx.ravel()[:, None] + off_x[None, :]
            sy = gy.ravel()[:, None] + off_y[None, :]
            ones = np.ones_like(sx)
            coords = np.stack([sx, sy, ones], axis=-1)  # (n_pix, n_sub, 3)
            mapped = coords @ Hinv.T
            z = mapped[..., 2]
            if np.any(~np.isfinite(z)) or np.any(z <= 1e-12):
                continue
            u = mapped[..., 0] / z
            v = mapped[..., 1] / z
            if (u.min() < -eps or u.max() > (usable_w - 1) + eps
                    or v.min() < -eps or v.max() > (usable_h - 1) + eps):
                continue
            u = np.clip(u, 0.0, usable_w - 1.0)
            v = np.clip(v, 0.0, usable_h - 1.0)
            u0 = np.floor(u).astype(np.int64)
            v0 = np.floor(v).astype(np.int64)
            fu = u - u0
            fv = v - v0
            u1 = np.minimum(u0 + 1, usable_w - 1)
            v1 = np.minimum(v0 + 1, usable_h - 1)

            # Fold board pixels through the 4x4 tiling back to the unit grid.
            uy0 = v0 % uh
            uy1 = v1 % uh
            ux0 = u0 % uw
            ux1 = u1 % uw
            i00 = uy0 * uw + ux0
            i01 = uy0 * uw + ux1
            i10 = uy1 * uw + ux0
            i11 = uy1 * uw + ux1
            w00 = (1.0 - fv) * (1.0 - fu)
            w01 = (1.0 - fv) * fu
            w10 = fv * (1.0 - fu)
            w11 = fv * fu
            idx = np.stack([i00, i01, i10, i11], axis=-1).ravel()
            wts = np.stack([w00, w01, w10, w11], axis=-1).ravel()
            row = np.bincount(idx, weights=wts, minlength=uh * uw).astype(np.float64)
            row /= float(block * block * n_sub)
            rows.append(row)
            if return_meta:
                # Sub-sample centre and majority folded coarse cell.  Coarse cells are
                # derived 4x5 design-px cells (8 rows x 9 cols per unit).
                u_unit = np.mod(u, float(uw))
                v_unit = np.mod(v, float(uh))
                c_row = np.minimum((v_unit / 4.0).astype(np.int64), 7)
                c_col = np.minimum((u_unit / 5.0).astype(np.int64), 8)
                cell_ids = (c_row * 9 + c_col).ravel()
                counts = np.bincount(cell_ids, minlength=72)
                cell = int(np.argmax(counts))
                meta.append(dict(
                    mean_board_u=float(u.mean()),
                    mean_board_v=float(v.mean()),
                    unit_coarse_row=int(cell // 9),
                    unit_coarse_col=int(cell % 9),
                ))

    if not rows:
        empty = np.empty((0, UNIT_HW[0] * UNIT_HW[1]), dtype=np.float64)
        return (empty, []) if return_meta else empty
    stacked = np.vstack(rows)
    return (stacked, meta) if return_meta else stacked


def accumulate_far_observation_gram(
    entries: Iterable[Mapping[str, object]],
    image_hw: Tuple[int, int],
    *,
    block: int = DEFAULT_BLOCK,
    area_samples: int = DEFAULT_AREA_SAMPLES,
) -> Dict[str, object]:
    """Accumulate the Gram matrix ``A^T A`` of the far observation operator.

    ``entries`` is an iterable of mappings with ``frame``, ``view`` and ``H`` keys.  Keeping
    only the Gram avoids materialising all far-image block rows at once; the unit-space
    operator has 32*45 = 1440 columns.
    """
    n_cols = UNIT_HW[0] * UNIT_HW[1]
    gram = np.zeros((n_cols, n_cols), dtype=np.float64)
    n_rows = 0
    view_rows: Dict[str, int] = {}
    frames_set = set()
    entries_meta: List[dict] = []
    for entry in entries:
        frame = int(entry["frame"])
        view = str(entry["view"])
        H = np.asarray(entry["H"], dtype=np.float64)
        rows = board_homography_observation_rows(
            H, image_hw, block=block, area_samples=area_samples
        )
        if rows.shape[0] == 0:
            continue
        gram += rows.T @ rows
        n_rows += int(rows.shape[0])
        view_rows[view] = view_rows.get(view, 0) + int(rows.shape[0])
        frames_set.add(frame)
        entries_meta.append(dict(frame=frame, view=view, n_blocks=int(rows.shape[0])))
    if n_rows == 0:
        raise ValueError("far observation operator has no valid blocks")
    gram = 0.5 * (gram + gram.T)
    return {
        "gram": gram,
        "n_rows": int(n_rows),
        "n_blocks": int(n_rows),
        "block": int(block),
        "area_samples": int(area_samples),
        "image_hw": [int(image_hw[0]), int(image_hw[1])],
        "frames": sorted(frames_set),
        "n_frames": len(frames_set),
        "n_views": len(view_rows),
        "view_rows": view_rows,
        "entries": entries_meta,
    }


@lru_cache(maxsize=1)
def parent_nullspace_basis() -> np.ndarray:
    """Orthonormal basis (1440 x 1152) of the exact zero-G1-mean detail subspace.

    The basis is the nullspace of ``C2`` (zero mean on every G1 cell).  Because ``C1 C2``
    is implied by ``C2``, every vector in this subspace also has exact zero G0 means.
    """
    L = G.get_layout()
    _u, s, vt = np.linalg.svd(L.C2, full_matrices=True)
    rank = int(np.sum(s > 1e-10))
    q = vt[rank:].T
    assert q.shape == (UNIT_HW[0] * UNIT_HW[1], UNIT_HW[0] * UNIT_HW[1] - rank), q.shape
    assert np.max(np.abs(L.C2 @ q)) < 1e-10
    assert np.max(np.abs(q.T @ q - np.eye(q.shape[1]))) < 1e-10
    return q


class FarToleranceProjector:
    """Closed-form minimum-change detail projection under a far-observation tolerance.

    The projection works in the exact G1/G0 parent-mean nullspace and solves

        min_d' ||d' - d||^2  s.t.  ||A d'|| <= target_ratio * ||A d||

    through the equivalent ridge family ``d'(lambda) = Q (I + lambda Q^T G Q)^-1 Q^T d``,
    choosing ``lambda`` by bisection so the far-detail RMS ratio equals ``target_ratio``.
    No re-scaling is applied afterwards: the constrained board's detail amplitude is lower
    than the unconstrained board's, and that retention is reported.
    """

    def __init__(
        self,
        gram: np.ndarray,
        *,
        row_count: int,
        target_far_rms_ratio: float,
        metadata: Optional[Mapping[str, object]] = None,
    ):
        g = np.asarray(gram, dtype=np.float64)
        n = UNIT_HW[0] * UNIT_HW[1]
        if g.shape != (n, n):
            raise ValueError(f"gram must be {n}x{n}, got {g.shape}")
        if not np.all(np.isfinite(g)):
            raise ValueError("gram contains NaN/Inf")
        if int(row_count) <= 0:
            raise ValueError("row_count must be positive")
        r = float(target_far_rms_ratio)
        if not np.isfinite(r) or not (0.0 < r < 1.0):
            raise ValueError(f"target_far_rms_ratio must lie in (0,1), got {target_far_rms_ratio}")
        self.gram = 0.5 * (g + g.T)
        self.row_count = int(row_count)
        self.target_far_rms_ratio = r
        self.metadata = dict(metadata or {})
        self.q = parent_nullspace_basis()
        gr = self.q.T @ self.gram @ self.q
        gr = 0.5 * (gr + gr.T)
        w, v = np.linalg.eigh(gr)
        w = np.maximum(w, 0.0)
        self.eigenvalues = w
        self.eigenvectors = v
        wmax = float(w.max()) if w.size else 0.0
        self.effective_rank = int(np.sum(w > max(wmax * 1e-10, 1e-18)))

    def far_rms(self, detail: np.ndarray) -> float:
        d = np.asarray(detail, dtype=np.float64).reshape(-1)
        return float(math.sqrt(max(float(d @ self.gram @ d), 0.0) / float(self.row_count)))

    def far_rms_ratio(self, original_detail: np.ndarray, candidate_detail: np.ndarray) -> float:
        num = self.far_rms(candidate_detail)
        den = self.far_rms(original_detail)
        if den <= 1e-15:
            return float("nan")
        return float(num / den)

    def project(self, detail: np.ndarray) -> Tuple[np.ndarray, Dict[str, object]]:
        d = np.asarray(detail, dtype=np.float64)
        if d.shape != UNIT_HW:
            raise ValueError(f"detail must have shape {UNIT_HW}, got {d.shape}")
        if not np.all(np.isfinite(d)):
            raise ValueError("detail contains NaN/Inf")
        c2 = G.get_layout().C2
        parent_err = float(np.max(np.abs(c2 @ d.reshape(-1))))
        if parent_err > 1e-7:
            raise ValueError(
                f"projector expects zero-mean-per-G1 detail (max |C2 d|={parent_err:.3e})"
            )

        q = self.q
        c = q.T @ d.reshape(-1)
        cc = self.eigenvectors.T @ c
        w = self.eigenvalues
        e0 = float(np.sum(cc * cc * w))
        target_energy_ratio = self.target_far_rms_ratio ** 2

        if e0 <= 1e-24:
            d_new = d.copy()
            lam = 0.0
            achieved = 1.0
            e_ratio = 1.0
        else:
            def energy_ratio(lam: float) -> float:
                return float(np.sum(cc * cc * w / ((1.0 + lam * w) ** 2)) / e0)

            if target_energy_ratio >= 1.0:
                lam = 0.0
            else:
                lo = 0.0
                hi = 1.0
                while energy_ratio(hi) > target_energy_ratio:
                    hi *= 10.0
                    if hi > 1e18:
                        raise RuntimeError("failed to bracket far-tolerance lambda")
                for _ in range(100):
                    mid = 0.5 * (lo + hi)
                    if energy_ratio(mid) > target_energy_ratio:
                        lo = mid
                    else:
                        hi = mid
                lam = 0.5 * (lo + hi)
            scale = 1.0 / (1.0 + lam * w)
            th = cc * scale
            d_new = (q @ (self.eigenvectors @ th)).reshape(UNIT_HW)
            e_ratio = float(np.sum(th * th * w) / e0)
            achieved = float(math.sqrt(max(e_ratio, 0.0)))

        # Re-zero parent means defensively (the subspace basis already guarantees this).
        d_new = d_new - G.lift2(G.coarsen2(d_new))
        e_orig = float(d.reshape(-1) @ self.gram @ d.reshape(-1))
        e_new = float(d_new.reshape(-1) @ self.gram @ d_new.reshape(-1))
        far_ratio_energy = float(math.sqrt(max(e_new, 0.0) / max(e_orig, 1e-30)))
        det_norm = float(np.linalg.norm(d.reshape(-1)))
        new_norm = float(np.linalg.norm(d_new.reshape(-1)))
        cosine = float(
            np.sum(d * d_new) / max(det_norm * new_norm, 1e-30)
        )
        stats: Dict[str, object] = {
            "far_tol_target_ratio": float(self.target_far_rms_ratio),
            "far_tol_lambda": float(lam),
            "far_tol_achieved_ratio": float(achieved),
            "far_tol_energy_ratio": float(e_ratio),
            "far_tol_post_rms_ratio": float(far_ratio_energy),
            "far_tol_post_energy_ratio": float(far_ratio_energy ** 2),
            "detail_rms_original": float(_rms(d)),
            "detail_rms_constrained": float(_rms(d_new)),
            "detail_retention": float(new_norm / max(det_norm, 1e-30)),
            "detail_cosine": float(cosine),
            "far_operator_rows": int(self.row_count),
            "far_operator_effective_rank": int(self.effective_rank),
            "parent_nullspace_dim": int(q.shape[1]),
            "parent_mean_max_abs": float(parent_err),
        }
        for key in ("frames", "n_frames", "n_views", "block", "area_samples", "view_rows"):
            if key in self.metadata:
                stats[f"far_operator_{key}"] = self.metadata[key]
        return d_new, stats


def _rms(a: np.ndarray) -> float:
    """RMS of an array."""
    x = np.asarray(a, dtype=np.float64)
    return float(math.sqrt(float(np.mean(x * x))))
