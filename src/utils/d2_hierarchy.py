# -*- encoding: utf-8 -*-
"""D2 scale-inherited refinement board: anchored G0 -> G1 -> G2 hierarchy.

D2 v0.1 (docs/scale_multiplex/d2/D2_multiscale_decoupling.md) starts from a frozen,
far-effective anchor ``B0`` (D3a strict const/seed2024 r250) and adds zero-mean detail
inside nested integer partitions:

    B1 = U1 B0 + w1,   C1 B1 = B0      (G1 16x18)
    B2 = U2 B1 + w2,   C2 B2 = B1      (G2 32x45)

This module exposes a DPABoard-compatible object (``parameters``, ``assemble_unit``,
``assemble_opt_board``, ``preprocess``, ``clamp_units``) so the D2 trainer fork can reuse the
existing D3 renderer/equalisation/checkpoint machinery with only the board parameterisation
replaced.  The fixed geometry and dense maps live in ``utils.d2_grid``.

Implemented stages:
  * ``stage='g1'``   frozen G0 (B0) + trainable G1 zero-mean detail w1;
  * ``stage='g2'``   frozen accepted B1 + trainable G2 detail w2 (requires exact ``_b1.npy``);
  * ``stage='g0g1'`` trainable G0 8x9 (initialised at B0) + trainable G1 zero-mean detail w1.
    This is the Route 1b / C0 legibility parameterisation: B1 = U1(G0) + w1 with C1 B1 = G0,
    and unit = U2(B1).  No G2.

``g2`` requires the exact ``_b1.npy`` artifact saved by a g1 run; it is not a warm start from a
lossy image.  ``g0g1`` also saves ``_g0.npy`` so the trainable G0 state can be audited and
restored exactly.
"""

from __future__ import annotations

import hashlib
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .assemble import DPABoard
from .d2_grid import (
    G0_H,
    G0_W,
    G1_H,
    G1_W,
    G2_H,
    G2_W,
    UNIT_H,
    UNIT_W,
    child_groups,
    get_layout,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_unit_array(path: str, *, expected_hw: Tuple[int, int], label: str) -> np.ndarray:
    """Load an exact float32 unit/state array, normalising (H,W)/(C,H,W) layouts."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"{label} file not found: {path!r}")
    arr = np.load(path)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    elif arr.ndim == 3 and arr.shape[-1] in (1, 3):
        # tolerate HWC storage, normalise to CHW
        if arr.shape[0] not in (1, 3):
            arr = np.moveaxis(arr, -1, 0)
    if arr.ndim != 3 or arr.shape[1:] != tuple(expected_hw):
        raise ValueError(
            f"{label} has shape {arr.shape}; expected (C,{expected_hw[0]},{expected_hw[1]}) "
            f"or ({expected_hw[0]},{expected_hw[1]})"
        )
    if arr.shape[0] not in (1, 3):
        raise ValueError(f"{label} has unsupported channel count {arr.shape[0]}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN/Inf")
    return arr


class D2HierarchyBoard(DPABoard):
    """Anchored nested refinement board for D2-A (G1), D2-B (G2) and Route 1b (G0+G1).

    ``assemble_unit()`` always returns the full 32x45 unit the renderer expects:
      * stage g1:   U2 B1 (G1 texture lifted to pixels; G0 frozen at B0)
      * stage g2:   U2 B1 + w2 (full B2)
      * stage g0g1: U2 B1 with trainable G0 8x9 and trainable zero-mean G1 detail w1
    The G0 and G1 states are available via ``g0_state()`` and ``b1_state()`` for saving/auditing.
    """

    def __init__(
        self,
        unit_size: Tuple[int, int] = (UNIT_H, UNIT_W),
        board_size: Tuple[int, int] = (128, 181),
        colored: bool = False,
        device: str = "cpu",
        stage: str = "g1",
        anchor_path: Optional[str] = None,
        parent_path: Optional[str] = None,
        anchor_sha256: Optional[str] = None,
        readback_tol: float = 1e-5,
        tone_bound: float = 0.5,
    ):
        if tuple(unit_size) != (UNIT_H, UNIT_W):
            raise ValueError(f"D2 v0.1 expects unit_size {(UNIT_H, UNIT_W)}, got {unit_size}")
        if stage not in ("g1", "g2", "g0g1"):
            raise ValueError(f"stage must be 'g1', 'g2' or 'g0g1', got {stage!r}")
        if not anchor_path:
            raise ValueError("anchor_path is required (D3a round250 _unit.npy)")

        # Parent init supplies board/unit geometry, device, tiling helpers and preprocess.
        # Its dummy _unit is not part of D2's parameterisation; remove the reference so it
        # cannot be optimized or saved by accident.
        super().__init__(
            unit_size=unit_size,
            board_size=board_size,
            colored=colored,
            device=device,
            levels=None,
            mix_temp=1.0,
            init_noise=0.0,
            init_seed=0,
            learn_mix=True,
        )
        self._unit = None
        self.device = torch.device(device)
        self.stage = stage
        self.readback_tol = float(readback_tol)
        self.tone_bound = float(tone_bound)
        self.layout = get_layout()

        # Maps as tensors on the selected device.  These are fixed geometry, not parameters.
        self._g1_parent = torch.as_tensor(
            self.layout.g1_parent.reshape(-1), dtype=torch.long, device=self.device
        )
        self._g1_weight = torch.as_tensor(
            (self.layout.g1_area.reshape(-1) / 20.0), dtype=torch.float32, device=self.device
        )
        self._g2_parent = torch.as_tensor(
            self.layout.g2_parent.reshape(-1), dtype=torch.long, device=self.device
        )
        counts = self.layout.g2_count.reshape(-1).astype(np.float64)
        g2_weights = 1.0 / counts[self.layout.g2_parent.reshape(-1)]
        self._g2_weight = torch.as_tensor(g2_weights, dtype=torch.float32, device=self.device)

        # Per-parent child tables for the exact box + weighted-mean projection used by
        # clamp_units().  G1 has 4 children per parent; G2 has 4 or 6 pixels (padded to 6).
        g1_children, g1_child_weights, _ = child_groups("g1", self.layout)
        g2_children, g2_child_weights, g2_mask = child_groups("g2", self.layout)
        self._g1_children = torch.as_tensor(
            g1_children.reshape(-1), dtype=torch.long, device=self.device
        )
        self._g1_child_weights = torch.as_tensor(
            g1_child_weights, dtype=torch.float32, device=self.device
        )
        self._g2_children = torch.as_tensor(
            g2_children.reshape(-1), dtype=torch.long, device=self.device
        )
        self._g2_child_weights = torch.as_tensor(
            g2_child_weights, dtype=torch.float32, device=self.device
        )
        self._g2_mask = torch.as_tensor(g2_mask, dtype=torch.bool, device=self.device)
        self._g2_real_mask_flat = self._g2_mask.reshape(-1)
        self._g2_real_children = self._g2_children[self._g2_real_mask_flat]

        # Anchor + exact G0 parent state.
        self.anchor_path = os.path.abspath(anchor_path)
        self.anchor_sha256 = _sha256_file(self.anchor_path)
        if anchor_sha256 and anchor_sha256.lower() != self.anchor_sha256.lower():
            raise ValueError(
                f"anchor SHA-256 mismatch: expected {anchor_sha256}, got {self.anchor_sha256}"
            )
        anchor_np = load_unit_array(self.anchor_path, expected_hw=(UNIT_H, UNIT_W), label="anchor")
        anchor = torch.as_tensor(anchor_np, dtype=torch.float32, device=self.device)
        self.anchor_unit = anchor
        self.anchor_min = float(anchor.min().item())
        self.anchor_max = float(anchor.max().item())
        if self.anchor_min < -self.tone_bound - self.readback_tol or \
                self.anchor_max > self.tone_bound + self.readback_tol:
            raise ValueError(
                f"anchor lies outside [-{self.tone_bound:g}, {self.tone_bound:g}]: "
                f"min={self.anchor_min:.6f}, max={self.anchor_max:.6f}. "
                "D2 v0.1 requires a baseline artifact in the documented unit range; "
                "check the anchor path/source (do not silently clip an out-of-range anchor)."
            )
        self.B0 = self._c1(self._c2(anchor)).detach()
        self.B0_min = float(self.B0.min().item())
        self.B0_max = float(self.B0.max().item())
        if self.B0_min < -self.tone_bound - self.readback_tol or \
                self.B0_max > self.tone_bound + self.readback_tol:
            raise ValueError(
                f"G0 parent means outside [-{self.tone_bound:g}, {self.tone_bound:g}]: "
                f"min={self.B0_min:.6f}, max={self.B0_max:.6f}"
            )
        recon = self._u2(self._u1(self.B0))
        anchor_err = float(torch.max(torch.abs(anchor - recon)).item())
        if anchor_err > self.readback_tol:
            raise ValueError(
                "anchor is not piecewise constant on the G0 8x9 / 4x5-board-px grid: "
                f"max |anchor - U2 U1 C1 C2 anchor| = {anchor_err:.3e} > {self.readback_tol:g}. "
                "Do not start D2 with an incompatible anchor artifact."
            )
        self.anchor_reconstruction_error = anchor_err

        # Stage-specific parameterisation.  Zero detail => exact parent at round 0.
        self.g0 = None
        if stage == "g1":
            self.raw = torch.zeros(
                (anchor.shape[0], G1_H, G1_W),
                dtype=torch.float32,
                device=self.device,
                requires_grad=True,
            )
            self.B1_fixed = None
            self.parent_path = None
        elif stage == "g0g1":
            # Trainable G0 starts exactly at the frozen B0 parent means.  G1 stays a
            # zero-mean-per-G0 detail, so C1 B1 = G0 is an exact algebraic identity.
            self.g0 = self.B0.clone().detach().requires_grad_(True)
            self.raw = torch.zeros(
                (anchor.shape[0], G1_H, G1_W),
                dtype=torch.float32,
                device=self.device,
                requires_grad=True,
            )
            self.B1_fixed = None
            self.parent_path = None
        else:
            if not parent_path:
                raise ValueError("stage='g2' requires parent_path (accepted g1 _b1.npy)")
            self.parent_path = os.path.abspath(parent_path)
            b1_np = load_unit_array(self.parent_path, expected_hw=(G1_H, G1_W), label="G1 parent")
            b1 = torch.as_tensor(b1_np, dtype=torch.float32, device=self.device)
            parent_err = float(torch.max(torch.abs(self._c1(b1) - self.B0)).item())
            if parent_err > self.readback_tol:
                raise ValueError(
                    f"G1 parent does not read back to B0: max |C1 B1 - B0| = {parent_err:.3e} "
                    f"> {self.readback_tol:g}"
                )
            self.B1_fixed = b1.detach()
            self.parent_reconstruction_error = parent_err
            self.raw = torch.zeros(
                (anchor.shape[0], G2_H, G2_W),
                dtype=torch.float32,
                device=self.device,
                requires_grad=True,
            )

        self._clamp_iters = 0

    # ------------------------------------------------------------------ core linear maps
    def _c1(self, x: torch.Tensor) -> torch.Tensor:
        """C1: (C,16,18) -> (C,8,9), area-weighted mean of each parent's 4 children."""
        c = x.shape[0]
        out = x.new_zeros((c, G0_H * G0_W))
        src = x.reshape(c, -1) * self._g1_weight.to(dtype=x.dtype).unsqueeze(0)
        return out.scatter_add(1, self._g1_parent.unsqueeze(0).expand(c, -1), src).reshape(c, G0_H, G0_W)

    def _u1(self, x: torch.Tensor) -> torch.Tensor:
        """U1: (C,8,9) -> (C,16,18), replicate each G0 parent to its 4 children."""
        c = x.shape[0]
        flat = x.reshape(c, G0_H * G0_W)
        return torch.index_select(flat, 1, self._g1_parent).reshape(c, G1_H, G1_W)

    def _c2(self, x: torch.Tensor) -> torch.Tensor:
        """C2: (C,32,45) -> (C,16,18), mean over each G1 cell's 4 or 6 pixels."""
        c = x.shape[0]
        out = x.new_zeros((c, G1_H * G1_W))
        src = x.reshape(c, -1) * self._g2_weight.to(dtype=x.dtype).unsqueeze(0)
        return out.scatter_add(1, self._g2_parent.unsqueeze(0).expand(c, -1), src).reshape(c, G1_H, G1_W)

    def _u2(self, x: torch.Tensor) -> torch.Tensor:
        """U2: (C,16,18) -> (C,32,45), replicate each G1 cell to its 4 or 6 pixels."""
        c = x.shape[0]
        flat = x.reshape(c, G1_H * G1_W)
        return torch.index_select(flat, 1, self._g2_parent).reshape(c, G2_H, G2_W)

    # ------------------------------------------------------------------ detail projection
    def project_w1(self, w: torch.Tensor) -> torch.Tensor:
        """Project a G1 detail field to zero area-weighted mean in every G0 parent."""
        return w - self._u1(self._c1(w))

    def project_w2(self, w: torch.Tensor) -> torch.Tensor:
        """Project a G2 detail field to zero pixel mean in every G1 cell."""
        return w - self._u2(self._c2(w))

    # ------------------------------------------------------------------ state / assembly
    def _b1_g1(self) -> torch.Tensor:
        return self._u1(self.B0) + self.project_w1(self.raw)

    def b1_state(self) -> torch.Tensor:
        """Current G1 state, shape (C,16,18)."""
        if self.stage == "g1":
            return self._b1_g1()
        if self.stage == "g0g1":
            return self._u1(self.g0) + self.project_w1(self.raw)
        return self.B1_fixed

    def details(self) -> torch.Tensor:
        """Current projected detail field (w1 in g1, w2 in g2)."""
        if self.stage in ("g1", "g0g1"):
            return self.project_w1(self.raw)
        return self.project_w2(self.raw)

    def assemble_unit(self) -> torch.Tensor:
        """Full 32x45 rendered unit: U2 B1 in g1/g0g1, U2 B1 + w2 in g2."""
        if self.stage in ("g1", "g0g1"):
            return self._u2(self.b1_state())
        return self._u2(self.B1_fixed) + self.project_w2(self.raw)

    def parameters(self):
        """Optimizable leaves: G1 detail only, or [G0, G1 detail] for g0g1."""
        if self.stage == "g0g1":
            return [self.g0, self.raw]
        return [self.raw]

    def g0_state(self) -> torch.Tensor:
        """Current G0 state, shape (C,8,9).  Frozen B0 for g1/g2; trainable for g0g1."""
        if self.stage == "g0g1":
            return self.g0
        return self.B0

    def _project_children(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        weights: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        """Euclidean projection of (C,P,K) child values onto box + weighted-mean target.

        Vectorised bisection on the Lagrange multiplier, per (channel, parent):
            x_k(lam) = clip(y_k - lam * w_k, -eps, eps)
            sum_k w_k x_k(lam) = target
        Padding slots have w_k=0 and therefore do not affect the constraint.
        """
        w = weights.to(dtype=x.dtype, device=x.device).unsqueeze(0)  # (1,P,K)
        b = target.to(dtype=x.dtype, device=x.device)  # (C,P)
        positive = w[w > 0]
        w_min = float(positive.min().item())
        max_abs = x.abs().amax(dim=-1)  # (C,P)
        L = (max_abs + eps) / w_min + 1.0
        lo = -L
        hi = L
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            z = torch.clamp(x - mid.unsqueeze(-1) * w, -eps, eps)
            s = (z * w).sum(dim=-1)
            above = s > b
            lo = torch.where(above, mid, lo)
            hi = torch.where(above, hi, mid)
        mid = 0.5 * (lo + hi)
        return torch.clamp(x - mid.unsqueeze(-1) * w, -eps, eps)

    def clamp_units(self, eps: float = 0.5):
        """Project the rendered state into [-eps, eps] with exact parent readback.

        Per parent, solve the Euclidean projection onto the intersection of the tone box
        and the weighted-mean (G1) / pixel-mean (G2) constraint.  This handles saturated
        parents correctly (if a parent mean is +/-eps, the only feasible children are all
        +/-eps), unlike naive clamp+reproject fixed-point iteration.
        """
        eps = float(eps)
        with torch.no_grad():
            if self.stage == "g1":
                b1 = self._b1_g1().detach()
                c = b1.shape[0]
                flat = b1.reshape(c, -1)
                x = flat[:, self._g1_children].reshape(c, G0_H * G0_W, 4)
                proj = self._project_children(
                    x, self.B0.reshape(c, -1), self._g1_child_weights, eps
                )
                new_flat = flat.clone()
                new_flat[:, self._g1_children] = proj.reshape(c, -1)
                b1_new = new_flat.reshape(c, G1_H, G1_W)
                self.raw.data.copy_(self.project_w1(b1_new - self._u1(self.B0)))
            elif self.stage == "g0g1":
                # Clamp G0 to the tone box, then project each G0 parent's four G1 children
                # onto the box with weighted mean equal to that clamped G0.  This keeps
                # G0 in range and C1 B1 = G0 exactly (the child projection is feasible
                # whenever G0 itself is in range).
                g0 = self.g0.detach().clamp(-eps, eps)
                b1 = self._u1(g0) + self.project_w1(self.raw.detach())
                c = b1.shape[0]
                flat = b1.reshape(c, -1)
                x = flat[:, self._g1_children].reshape(c, G0_H * G0_W, 4)
                proj = self._project_children(
                    x, g0.reshape(c, -1), self._g1_child_weights, eps
                )
                new_flat = flat.clone()
                new_flat[:, self._g1_children] = proj.reshape(c, -1)
                b1_new = new_flat.reshape(c, G1_H, G1_W)
                self.g0.data.copy_(g0)
                self.raw.data.copy_(self.project_w1(b1_new - self._u1(g0)))
                self._clamp_iters = 80
            else:
                b2 = self.assemble_unit().detach()
                c = b2.shape[0]
                flat = b2.reshape(c, -1)
                x = flat[:, self._g2_children].reshape(c, G1_H * G1_W, 6)
                proj = self._project_children(
                    x, self.B1_fixed.reshape(c, -1), self._g2_child_weights, eps
                )
                new_flat = flat.clone()
                new_flat[:, self._g2_real_children] = proj.reshape(c, -1)[:, self._g2_real_mask_flat]
                b2_new = new_flat.reshape(c, G2_H, G2_W)
                self.raw.data.copy_(self.project_w2(b2_new - self._u2(self.B1_fixed)))
            self._clamp_iters = 80

    # ------------------------------------------------------------------ audit helpers
    def audit(self) -> Dict[str, float]:
        """Exact algebraic readback/tone audit for logs and preflight."""
        with torch.no_grad():
            g0 = self.g0_state().detach()
            b1 = self.b1_state().detach()
            b2 = self.assemble_unit().detach()
            c1_b1 = self._c1(b1)
            c2_b2 = self._c2(b2)
            c1c2_b2 = self._c1(c2_b2)
            out = {
                "anchor_recon_err": float(self.anchor_reconstruction_error),
                "anchor_min": self.anchor_min,
                "anchor_max": self.anchor_max,
                "B0_min": self.B0_min,
                "B0_max": self.B0_max,
                "C1_B1_minus_B0": float(torch.max(torch.abs(c1_b1 - self.B0)).item()),
                "C1_B1_minus_G0": float(torch.max(torch.abs(c1_b1 - g0)).item()),
                "C2_B2_minus_B1": float(torch.max(torch.abs(c2_b2 - b1)).item()),
                "C1C2_B2_minus_B0": float(torch.max(torch.abs(c1c2_b2 - self.B0)).item()),
                "C1C2_B2_minus_G0": float(torch.max(torch.abs(c1c2_b2 - g0)).item()),
                "G0_minus_B0": float(torch.max(torch.abs(g0 - self.B0)).item()),
                "G0_min": float(g0.min().item()),
                "G0_max": float(g0.max().item()),
                "unit_min": float(b2.min().item()),
                "unit_max": float(b2.max().item()),
            }
            if self.stage == "g2":
                out["parent_C1_err"] = float(self.parent_reconstruction_error)
            return out

    def info(self) -> Dict[str, object]:
        n_g0 = G0_H * G0_W
        n_g1 = G1_H * G1_W
        n_g2 = G2_H * G2_W
        return {
            "stage": self.stage,
            "anchor_path": self.anchor_path,
            "anchor_sha256": self.anchor_sha256,
            "anchor_min": self.anchor_min,
            "anchor_max": self.anchor_max,
            "B0_min": self.B0_min,
            "B0_max": self.B0_max,
            "parent_path": self.parent_path,
            "g0_shape": [G0_H, G0_W],
            "g1_shape": [G1_H, G1_W],
            "g2_shape": [G2_H, G2_W],
            "raw_shape": list(self.raw.shape),
            "trainable_g0": bool(self.stage == "g0g1"),
            "g0_init": "B0" if self.stage == "g0g1" else "frozen_B0",
            "dof_g1": n_g1 - n_g0,
            "dof_g2_relative_g1": n_g2 - n_g1,
            "dof_total_beyond_g0": n_g2 - n_g0,
            "clamp_iters_last": self._clamp_iters,
        }
