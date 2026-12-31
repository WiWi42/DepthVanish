# -*- encoding: utf-8 -*-
"""Observation-consistency utilities for the scale-multiplex Stage A/B route.

This module is pure NumPy (no torch, no dataset).  It implements:

* loading/validating anchors and structured target panels;
* rank/nullspace audits of the native far-camera-pixel observation operator;
* the tolerance/box projection used to build far-consistent candidate boards;
* batch far-observation / far-residual statistics, including per-frame, per-view and
  per-derived-coarse-cell (8x9) diagnostics.

Protocol: docs/scale_multiplex/redesign/stage_a/protocol.md
Design:   docs/scale_multiplex/redesign/observation_consistency_design.md

Geometry fixed for the current line: unit 32x45 design px, N=4 tiling, board 128x181
(usable 128x180), area_samples=4, native far camera pixels (block=1), derived 8x9 coarse
grid (4 rows x 5 cols design px per cell).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from utils import d2_grid as G
from utils.d2_stage1_sampling import (
    accumulate_far_observation_gram,
    board_homography_observation_rows,
)

# --------------------------------------------------------------------------- fixed geometry
UNIT_HW = (32, 45)
BOARD_HW = (128, 181)
USABLE_BOARD_HW = (128, 180)
TILES = (4, 4)
UNIT_W_PX = 45
AREA_SAMPLES = 4
N_UNIT = UNIT_HW[0] * UNIT_HW[1]
COARSE_HW = (8, 9)
COARSE_CELL_HW = (4, 5)

# Stage A pre-registered settings (docs/scale_multiplex/redesign/stage_a/protocol.md).
OBSERVATION_BLOCK = 1
TOLERANCE_LEVELS: Tuple[float, ...] = (0.01, 0.02, 0.05, 0.10, 0.20)
TARGET_CONTRAST = 0.40
TARGET_LABELS: Tuple[str, ...] = (
    "VSTRIPE-1", "VSTRIPE-2", "VSTRIPE-4", "CHECKER-2", "RANDOM-2", "RANDOM-PX",
)
DETAIL_RMS_FLOOR = 0.05
DETAIL_RETENTION_FLOOR = 0.25
TARGET_RNG_SEED = 20261231


# --------------------------------------------------------------------------- small helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(arr, dtype=np.float32)).tobytes()).hexdigest()


def load_unit(path: Path, expected_hw: Tuple[int, int] = UNIT_HW) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"unit missing: {p}")
    a = np.load(p).astype(np.float64)
    a = np.squeeze(a)
    if a.ndim == 3:
        a = a.mean(axis=0)
    if a.shape != tuple(expected_hw):
        raise ValueError(f"unit shape {a.shape}, expected {expected_hw}: {p}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"unit contains non-finite values: {p}")
    return a


def box_violation(u: np.ndarray) -> float:
    x = np.asarray(u, dtype=np.float64)
    return float(max(np.max(x - 0.5, initial=0.0), np.max(-0.5 - x, initial=0.0)))


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(math.sqrt(float(np.mean(x * x)))) if x.size else 0.0


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-18 or nb <= 1e-18:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def anchor_block_constant_error(unit: np.ndarray) -> float:
    return float(G.anchor_block_constant_error(np.asarray(unit, dtype=np.float64)))


# --------------------------------------------------------------------------- targets
def make_targets() -> Dict[str, np.ndarray]:
    """Deterministic high-contrast two-tone targets (+/-0.40) on the full 32x45 unit."""
    h, w = UNIT_HW
    a = float(TARGET_CONTRAST)
    rr = np.arange(h)[:, None]
    cc = np.arange(w)[None, :]
    targets: Dict[str, np.ndarray] = {}

    for width in (1, 2, 4):
        sign = np.where(((cc // width) % 2) == 0, a, -a)
        targets[f"VSTRIPE-{width}"] = np.broadcast_to(sign, (h, w)).astype(np.float64).copy()

    checker = np.where((((rr // 2) + (cc // 2)) % 2) == 0, a, -a)
    targets["CHECKER-2"] = np.broadcast_to(checker, (h, w)).astype(np.float64).copy()

    rng = np.random.default_rng(TARGET_RNG_SEED)
    blocks = rng.choice(np.array([a, -a], dtype=np.float64), size=(h // 2, (w + 1) // 2))
    targets["RANDOM-2"] = blocks[rr // 2, cc // 2].astype(np.float64).copy()

    rng = np.random.default_rng(TARGET_RNG_SEED + 1)
    targets["RANDOM-PX"] = rng.choice(np.array([a, -a], dtype=np.float64), size=(h, w))

    out = {k: targets[k] for k in TARGET_LABELS}
    for k, v in out.items():
        assert v.shape == UNIT_HW and np.all(np.isfinite(v)), k
        assert float(np.min(v)) >= -0.5 and float(np.max(v)) <= 0.5, k
    return out


def target_detail_rms(targets: Mapping[str, np.ndarray], anchor: np.ndarray) -> Dict[str, float]:
    return {k: rms(v - anchor) for k, v in targets.items()}


# --------------------------------------------------------------------------- subspaces / rank
def subspace_lifts() -> Dict[str, np.ndarray]:
    """Dense lifts from the diagnostic 16x18 and 8x9 grids into the 32x45 unit."""
    L0 = np.stack([
        G.unit_from_b0(np.eye(G.G0_H * G.G0_W)[:, i].reshape(G.G0_H, G.G0_W)).ravel()
        for i in range(G.G0_H * G.G0_W)
    ], axis=1)
    L1 = np.stack([
        G.lift2(np.eye(G.G1_H * G.G1_W)[:, i].reshape(G.G1_H, G.G1_W)).ravel()
        for i in range(G.G1_H * G.G1_W)
    ], axis=1)
    assert L0.shape == (N_UNIT, 72) and L1.shape == (N_UNIT, 288)
    return {"g0_8x9": L0, "g1_16x18": L1}


def _eigh_psd(gram: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    g = np.asarray(gram, dtype=np.float64)
    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError(f"gram must be square, got {g.shape}")
    g = 0.5 * (g + g.T)
    w, v = np.linalg.eigh(g)
    w = np.clip(w, 0.0, None)
    order = np.argsort(w)[::-1]
    return w[order], v[:, order]


def _rank_summary(w: np.ndarray, rank_tol: float) -> Dict[str, object]:
    """Rank from Gram eigenvalues.

    ``rank_tol`` is a relative Gram-eigenvalue threshold (default 1e-10, the same convention
    as Stage 1 Probe C's effective rank).  Working on eigenvalues avoids the square-root
    noise floor that would inflate rank if a 1e-8 threshold were applied to singular values.
    Sensitivity ranks at Gram thresholds 1e-8/1e-10/1e-12 are also reported.
    """
    s = np.sqrt(np.maximum(w, 0.0))
    wmax = float(w[0]) if w.size else 0.0
    thresholds = (1e-8, 1e-10, 1e-12)
    rank_at = {f"{t:.0e}": int(np.sum(w > t * max(wmax, 1e-30))) for t in thresholds}
    rank = int(np.sum(w > float(rank_tol) * max(wmax, 1e-30)))
    nonzero_s = s[:rank]
    cond = float(nonzero_s[0] / nonzero_s[-1]) if rank > 0 and nonzero_s[-1] > 0 else float("inf")
    eff = int(np.sum(w > max(wmax * 1e-10, 1e-18)))
    return dict(
        rank=int(rank),
        nullity=int(N_UNIT - rank),
        condition_number=cond,
        rank_at_thresholds=rank_at,
        rank_tol_gram_relative=float(rank_tol),
        effective_rank_probe_c=int(eff),
        s_max=float(s[0]) if s.size else 0.0,
        s_min=float(s[-1]) if s.size else 0.0,
        s_first=[float(x) for x in s[:10]],
        s_last=[float(x) for x in s[-10:]],
        w_first=[float(x) for x in w[:10]],
        w_last=[float(x) for x in w[-10:]],
    )


def rank_audit(gram: np.ndarray, row_count: int, rank_tol: float = 1e-10) -> Dict[str, object]:
    """Full 32x45 operator rank/nullspace audit, plus restricted diagnostic subspaces."""
    if int(row_count) <= 0:
        raise ValueError("row_count must be positive")
    w, v = _eigh_psd(gram)
    summary = _rank_summary(w, rank_tol)
    rank = int(summary["rank"])
    z = v[:, rank:].copy()
    summary.update(dict(
        rows=int(row_count),
        cols=N_UNIT,
        rank_tol=float(rank_tol),
        nullspace=z,
        eigenvectors=v,
        eigenvalues=w,
        singular_values=np.sqrt(np.maximum(w, 0.0)),
    ))
    # Verify the nullspace numerically through the Gram matrix.
    if z.shape[1] > 0:
        az_norm = float(np.linalg.norm(np.sqrt(np.maximum(w, 0.0))[:, None] * (v.T @ z)))
    else:
        az_norm = 0.0
    summary["nullspace_gram_residual"] = az_norm

    lifts = subspace_lifts()
    subspaces: Dict[str, dict] = {}
    for name, L in lifts.items():
        gs = L.T @ np.asarray(gram, dtype=np.float64) @ L
        ws, _vs = _eigh_psd(gs)
        ss = np.sqrt(np.maximum(ws, 0.0))
        wmax_s = float(ws[0]) if ws.size else 0.0
        r = int(np.sum(ws > rank_tol * max(wmax_s, 1e-30)))
        nz = ss[:r]
        cond = float(nz[0] / nz[-1]) if r > 0 and nz[-1] > 0 else float("inf")
        subspaces[name] = dict(
            dim=int(L.shape[1]), rank=r, nullity=int(L.shape[1] - r),
            condition_number=cond,
            s_first=[float(x) for x in ss[:10]],
            s_last=[float(x) for x in ss[-10:]],
        )
    summary["subspaces"] = subspaces
    return summary


def rank_audit_json(gram: np.ndarray, row_count: int, rank_tol: float = 1e-10) -> Dict[str, object]:
    """JSON-safe rank audit (arrays removed)."""
    a = rank_audit(gram, row_count, rank_tol)
    out = {k: v for k, v in a.items() if k not in ("nullspace", "eigenvectors", "eigenvalues", "singular_values")}
    return out


# --------------------------------------------------------------------------- operator helpers
def build_far_gram(
    entries: Iterable[Mapping[str, object]],
    image_hw: Tuple[int, int],
    *,
    block: int = OBSERVATION_BLOCK,
    area_samples: int = AREA_SAMPLES,
) -> Dict[str, object]:
    """Accumulate the native far-pixel observation Gram (block=1 by default)."""
    return accumulate_far_observation_gram(entries, image_hw, block=block, area_samples=area_samples)


# --------------------------------------------------------------------------- projector
class FarProjector:
    """Minimum-change projection onto the far-observation tolerance set intersected with box.

    Tolerance is relative to the anchor far observation RMS:
        rho(u) = ||A(u-u0)||_2 / ||A u0||_2
    and the absolute residual bound is ``rho * ||A u0||_2`` (equivalently
    ``RMS_far <= rho * RMS(A u0)``).  Exact nullspace is available if ``nullity > 0``.
    """

    def __init__(
        self,
        gram: np.ndarray,
        row_count: int,
        anchor: np.ndarray,
        *,
        rank_tol: float = 1e-10,
    ):
        self.gram = 0.5 * (np.asarray(gram, dtype=np.float64) + np.asarray(gram, dtype=np.float64).T)
        self.rows = int(row_count)
        if self.rows <= 0:
            raise ValueError("row_count must be positive")
        self.anchor = np.asarray(anchor, dtype=np.float64).reshape(UNIT_HW)
        if box_violation(self.anchor) > 1e-5:
            raise ValueError(f"anchor outside tone box: violation={box_violation(self.anchor):.3e}")
        self.rank_tol = float(rank_tol)
        w, v = _eigh_psd(self.gram)
        self.w = w
        self.v = v
        self.s = np.sqrt(np.maximum(w, 0.0))
        wmax = float(w[0]) if w.size else 0.0
        self.rank = int(np.sum(w > self.rank_tol * max(wmax, 1e-30)))
        self.nullity = int(N_UNIT - self.rank)
        self.z = v[:, self.rank:].copy()
        self.anchor_obs_sq = float(self.anchor.ravel() @ self.gram @ self.anchor.ravel())
        self.anchor_obs_norm = float(math.sqrt(max(self.anchor_obs_sq, 0.0)))
        if self.anchor_obs_norm <= 1e-12:
            raise ValueError("anchor far observation is zero; relative tolerance is undefined")
        self.anchor_rms = self.anchor_obs_norm / math.sqrt(self.rows)

    # -- diagnostics --------------------------------------------------------
    def residual_norm(self, u: np.ndarray) -> float:
        d = np.asarray(u, dtype=np.float64).ravel() - self.anchor.ravel()
        return float(math.sqrt(max(float(d @ self.gram @ d), 0.0)))

    def residual_rho(self, u: np.ndarray) -> float:
        return self.residual_norm(u) / self.anchor_obs_norm

    def exact_residual(self, u: np.ndarray) -> float:
        return self.residual_norm(u)

    def _coeffs(self, v: np.ndarray) -> np.ndarray:
        return self.v.T @ (np.asarray(v, dtype=np.float64).ravel() - self.anchor.ravel())

    def _solve_ridge(self, a: np.ndarray, eps_sq: float) -> Tuple[np.ndarray, float, float]:
        """Return coefficients (a/(1+lambda*w)) hitting ||A d||^2 <= eps_sq."""
        w = self.w
        a = np.asarray(a, dtype=np.float64)
        base = float(np.sum(w * a * a))
        if base <= eps_sq * (1.0 + 1e-14):
            return a.copy(), 0.0, base

        def f(lam: float) -> float:
            return float(np.sum(w * a * a / ((1.0 + lam * w) ** 2))) - eps_sq

        lo = 0.0
        hi = 1.0
        while f(hi) > 0.0 and hi < 1e30:
            hi *= 2.0
        if f(hi) > 0.0:
            raise RuntimeError("ridge bisection failed to bracket tolerance")
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if f(mid) > 0.0:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-15 * max(1.0, hi):
                break
        lam = 0.5 * (lo + hi)
        out = a / (1.0 + lam * w)
        return out, float(lam), float(np.sum(w * out * out))

    # -- projections --------------------------------------------------------
    def project_ellipsoid(self, v: np.ndarray, rho: float) -> Tuple[np.ndarray, Dict[str, float]]:
        eps_sq = (float(rho) ** 2) * self.anchor_obs_sq
        a = self._coeffs(v)
        b, lam, achieved_sq = self._solve_ridge(a, eps_sq)
        u = self.anchor + (self.v @ b).reshape(UNIT_HW)
        return u, dict(lambda_=lam, achieved_sq=achieved_sq, eps_sq=eps_sq)

    def project_exact(self, v: np.ndarray) -> np.ndarray:
        d = np.asarray(v, dtype=np.float64).ravel() - self.anchor.ravel()
        if self.z.shape[1] == 0:
            return self.anchor.copy()
        return (self.anchor.ravel() + self.z @ (self.z.T @ d)).reshape(UNIT_HW)

    def project_tolerance(
        self,
        v: np.ndarray,
        rho: float,
        *,
        use_box: bool = True,
        max_iter: int = 400,
        tol: float = 1e-10,
    ) -> Dict[str, object]:
        """Feasible projection of target v onto {u: rho(u)<=rho} ∩ [-.5,.5]^1440.

        The ridge formula is the minimum-change projection when the box is inactive.  With an
        active box, alternating projections (clip -> tolerance ellipsoid) are used; the result
        is a feasible point, not necessarily the Euclidean-closest point.  A final shrink toward
        the anchor guarantees the tolerance if the alternating loop did not converge.
        """
        target = np.asarray(v, dtype=np.float64).reshape(UNIT_HW).copy()
        eps_sq = (float(rho) ** 2) * self.anchor_obs_sq
        eps_norm = math.sqrt(eps_sq)

        if not use_box:
            u, info = self.project_ellipsoid(target, rho)
            return self._proj_record(target, u, rho, iterations=1, lam=info["lambda_"],
                                     converged=True)

        # Immediate feasibility check (target already in both sets).
        if box_violation(target) <= 1e-12 and self.residual_norm(target) <= eps_norm * (1 + 1e-12):
            return self._proj_record(target, target, rho, iterations=0, lam=0.0, converged=True)

        x = target.copy()
        lam_last = 0.0
        for it in range(1, max_iter + 1):
            y = np.clip(x, -0.5, 0.5)
            x_new, info = self.project_ellipsoid(y, rho)
            lam_last = float(info["lambda_"])
            x = x_new
            if (box_violation(x) <= 1e-9
                    and self.residual_norm(x) <= eps_norm * (1 + 1e-8)):
                return self._proj_record(target, x, rho, iterations=it, lam=lam_last,
                                         converged=True)
        # Guaranteed feasible fallback: clip, then shrink the box-clipped detail toward the
        # anchor until the residual is inside the tolerance.  Both endpoints are in the box,
        # so the convex combination is in the box as well.
        u_box = np.clip(x, -0.5, 0.5)
        if self.residual_norm(u_box) > eps_norm:
            scale = eps_norm / self.residual_norm(u_box)
            u_box = np.clip(self.anchor + scale * (u_box - self.anchor), -0.5, 0.5)
        return self._proj_record(target, u_box, rho, iterations=max_iter, lam=lam_last,
                                 converged=False)

    def project_exact_box(
        self,
        v: np.ndarray,
        *,
        use_box: bool = True,
        max_iter: int = 3000,
        tol: float = 1e-9,
    ) -> Dict[str, object]:
        target = np.asarray(v, dtype=np.float64).reshape(UNIT_HW).copy()
        if not use_box:
            u = self.project_exact(target)
            return self._proj_record(target, u, 0.0, iterations=1, lam=0.0, converged=True,
                                     exact=True)
        if box_violation(target) <= 1e-12 and self.residual_norm(target) <= 1e-9 * self.anchor_obs_norm:
            return self._proj_record(target, target, 0.0, iterations=0, lam=0.0, converged=True,
                                     exact=True)
        # Alternating projections between the affine nullspace and the box.  Starting from the
        # clipped target is much faster than Dykstra here, and yields a box-exact point whose
        # exact-consistency residual converges to numerical zero (the feasible set is convex).
        x = np.clip(target, -0.5, 0.5)
        for it in range(1, max_iter + 1):
            x = self.project_exact(x)
            x = np.clip(x, -0.5, 0.5)
            if (box_violation(x) <= 1e-12
                    and self.residual_norm(x) <= 1e-6 * self.anchor_obs_norm):
                return self._proj_record(target, x, 0.0, iterations=it, lam=0.0,
                                         converged=True, exact=True)
        return self._proj_record(target, x, 0.0, iterations=max_iter, lam=0.0,
                                 converged=False, exact=True)

    def _proj_record(
        self,
        target: np.ndarray,
        u: np.ndarray,
        rho: float,
        *,
        iterations: int,
        lam: float,
        converged: bool,
        exact: bool = False,
    ) -> Dict[str, object]:
        d_target = target - self.anchor
        d_proj = u - self.anchor
        norm_t = float(np.linalg.norm(d_target))
        norm_p = float(np.linalg.norm(d_proj))
        res_norm = self.residual_norm(u)
        return dict(
            unit=u,
            setting=("exact" if exact else f"rho{rho:.2f}"),
            rho_target=(0.0 if exact else float(rho)),
            residual_norm=res_norm,
            residual_rms=res_norm / math.sqrt(self.rows),
            residual_rho=res_norm / self.anchor_obs_norm,
            box_violation=box_violation(u),
            box_clipped_fraction=float(np.mean(np.abs(u) >= 0.5 - 1e-9)),
            iterations=int(iterations),
            converged=bool(converged),
            lambda_last=float(lam),
            target_detail_rms=rms(d_target),
            detail_rms=rms(d_proj),
            retention=(norm_p / norm_t) if norm_t > 1e-15 else 0.0,
            cosine=cosine(d_target, d_proj),
            feasible=bool(
                box_violation(u) <= 1e-6
                and (res_norm <= 1e-6 * self.anchor_obs_norm if exact
                     else res_norm <= (float(rho) * self.anchor_obs_norm) * (1.0 + 1e-6))
            ),
        )


# --------------------------------------------------------------------------- batch statistics
def _empty_frame_dict(frames: Iterable[int]) -> Dict[int, float]:
    return {int(f): float("nan") for f in frames}


def far_observation_batch(
    entries: Sequence[Mapping[str, object]],
    image_hw: Tuple[int, int],
    anchor_units: Mapping[str, np.ndarray],
    diff_vectors: Mapping[str, np.ndarray],
    *,
    block: int = OBSERVATION_BLOCK,
    area_samples: int = AREA_SAMPLES,
    frames: Optional[Sequence[int]] = None,
    diff_anchor_norm: Optional[Mapping[str, float]] = None,
) -> Dict[str, object]:
    """Compute anchor observations and candidate residual statistics in one row pass.

    Returns per-anchor far-observation means/RMS and per-candidate residual RMS, worst
    frame/view, area-weighted max residual and 8x9 per-coarse-cell residual maps.  Anchor and
    diff labels must be unique across the two mappings (the runner uses distinct prefixes).
    """
    a_labels = list(anchor_units.keys())
    d_labels = list(diff_vectors.keys())
    if frames is None:
        frames = sorted({int(e["frame"]) for e in entries})
    frames = [int(f) for f in frames]
    a_mat = np.stack([np.asarray(anchor_units[k], dtype=np.float64).ravel() for k in a_labels], axis=0) if a_labels else np.zeros((0, N_UNIT))
    d_mat = np.stack([np.asarray(diff_vectors[k], dtype=np.float64).ravel() for k in d_labels], axis=0) if d_labels else np.zeros((0, N_UNIT))
    na, nd = len(a_labels), len(d_labels)
    view_names = sorted({str(e["view"]) for e in entries})

    # Anchors: total and per-frame/view sums/counts.
    a_sum = np.zeros(na)
    a_ss = np.zeros(na)
    a_count = 0
    a_frame_ss = {f: np.zeros(na) for f in frames}
    a_frame_n = {f: 0 for f in frames}
    a_view_ss = {v: np.zeros(na) for v in view_names}
    a_view_n = {v: 0 for v in view_names}
    a_coarse_sum = np.zeros((na, COARSE_HW[0], COARSE_HW[1]))
    a_coarse_n = np.zeros((COARSE_HW[0], COARSE_HW[1]))

    # Diffs: total, per-frame/view, per-coarse-cell.
    d_ss = np.zeros(nd)
    d_max = np.zeros(nd)
    d_frame_ss = {f: np.zeros(nd) for f in frames}
    d_frame_n = {f: 0 for f in frames}
    d_view_ss = {v: np.zeros(nd) for v in view_names}
    d_view_n = {v: 0 for v in view_names}
    d_coarse_ss = np.zeros((nd, COARSE_HW[0], COARSE_HW[1]))
    d_coarse_n = np.zeros((COARSE_HW[0], COARSE_HW[1]))

    total_rows = 0
    for entry in entries:
        H = np.asarray(entry["H"], dtype=np.float64)
        rows, meta = board_homography_observation_rows(
            H, image_hw, block=block, area_samples=area_samples, return_meta=True
        )
        n = int(rows.shape[0])
        if n == 0:
            continue
        total_rows += n
        frame = int(entry["frame"])
        view = str(entry["view"])
        if frame not in a_frame_ss:
            a_frame_ss[frame] = np.zeros(na)
            a_frame_n[frame] = 0
            d_frame_ss[frame] = np.zeros(nd)
            d_frame_n[frame] = 0
        if view not in a_view_ss:
            a_view_ss[view] = np.zeros(na)
            a_view_n[view] = 0
            d_view_ss[view] = np.zeros(nd)
            d_view_n[view] = 0
        cell_ids = np.asarray([int(m["unit_coarse_row"]) * 9 + int(m["unit_coarse_col"])
                               for m in meta], dtype=np.int64)

        if na:
            obs = rows @ a_mat.T  # (n, na)
            a_sum += obs.sum(axis=0)
            a_ss += (obs * obs).sum(axis=0)
            a_count += n
            a_frame_ss[frame] += (obs * obs).sum(axis=0)
            a_frame_n[frame] += n
            a_view_ss[view] += (obs * obs).sum(axis=0)
            a_view_n[view] += n
            for j in range(na):
                a_coarse_sum[j] += np.bincount(cell_ids, weights=obs[:, j], minlength=72).reshape(COARSE_HW)
            a_coarse_n += np.bincount(cell_ids, minlength=72).reshape(COARSE_HW)
        if nd:
            res = rows @ d_mat.T  # (n, nd)
            d_ss += (res * res).sum(axis=0)
            d_max = np.maximum(d_max, np.max(np.abs(res), axis=0))
            d_frame_ss[frame] += (res * res).sum(axis=0)
            d_frame_n[frame] += n
            d_view_ss[view] += (res * res).sum(axis=0)
            d_view_n[view] += n
            for j in range(nd):
                d_coarse_ss[j] += np.bincount(cell_ids, weights=res[:, j] ** 2, minlength=72).reshape(COARSE_HW)
            d_coarse_n += np.bincount(cell_ids, minlength=72).reshape(COARSE_HW)

    if total_rows == 0:
        raise RuntimeError("far observation operator has no valid rows")

    anchors_out: Dict[str, dict] = {}
    for j, label in enumerate(a_labels):
        frame_rms = {f: (math.sqrt(a_frame_ss[f][j] / a_frame_n[f]) if a_frame_n.get(f, 0) > 0 else float("nan")) for f in a_frame_ss}
        view_rms = {v: (math.sqrt(a_view_ss[v][j] / a_view_n[v]) if a_view_n.get(v, 0) > 0 else float("nan")) for v in a_view_ss}
        anchors_out[label] = dict(
            rows=total_rows,
            mean=float(a_sum[j] / a_count) if a_count else float("nan"),
            rms=math.sqrt(float(a_ss[j] / a_count)) if a_count else float("nan"),
            frame_rms=frame_rms,
            view_rms=view_rms,
            coarse_mean=(a_coarse_sum[j] / np.where(a_coarse_n > 0, a_coarse_n, np.nan)).tolist(),
        )

    diffs_out: Dict[str, dict] = {}
    for j, label in enumerate(d_labels):
        frame_rms = {f: (math.sqrt(d_frame_ss[f][j] / d_frame_n[f]) if d_frame_n.get(f, 0) > 0 else float("nan")) for f in d_frame_ss}
        view_rms = {v: (math.sqrt(d_view_ss[v][j] / d_view_n[v]) if d_view_n.get(v, 0) > 0 else float("nan")) for v in d_view_ss}
        coarse_rms = np.sqrt(np.divide(d_coarse_ss[j], d_coarse_n, out=np.full(COARSE_HW, np.nan), where=d_coarse_n > 0))
        valid_frames = [v for v in frame_rms.values() if np.isfinite(v)]
        valid_views = [v for v in view_rms.values() if np.isfinite(v)]
        residual_norm = math.sqrt(float(d_ss[j]))
        norm_ref = None if diff_anchor_norm is None else diff_anchor_norm.get(label)
        diffs_out[label] = dict(
            rows=total_rows,
            residual_norm=residual_norm,
            residual_rms=math.sqrt(float(d_ss[j] / total_rows)),
            residual_rho=(float(residual_norm / norm_ref) if norm_ref else float("nan")),
            max_abs=float(d_max[j]),
            frame_rms=frame_rms,
            view_rms=view_rms,
            worst_frame_rms=float(max(valid_frames)) if valid_frames else float("nan"),
            worst_frame=([f for f, v in frame_rms.items() if v == max(valid_frames)][0] if valid_frames else None),
            worst_view_rms=float(max(valid_views)) if valid_views else float("nan"),
            worst_view=([v for v, x in view_rms.items() if x == max(valid_views)][0] if valid_views else None),
            coarse_rms=coarse_rms,
            coarse_rms_mean=float(np.nanmean(coarse_rms)) if np.any(d_coarse_n > 0) else float("nan"),
            coarse_rms_max=float(np.nanmax(coarse_rms)) if np.any(d_coarse_n > 0) else float("nan"),
            coarse_rows=(d_coarse_n.astype(int).tolist()),
        )
    return dict(
        rows=total_rows,
        frames=frames,
        views=view_names,
        anchors=anchors_out,
        diffs=diffs_out,
    )
