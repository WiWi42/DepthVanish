# -*- encoding: utf-8 -*-
"""D2 scale-inherited refinement board: anchored G0 -> G1 -> G2 hierarchy.

D2 v0.1 (docs/scale_multiplex/03_D2_multiscale_decoupling.md) starts from a frozen,
far-effective anchor ``B0`` (D3a strict const/seed2024 r250) and adds zero-mean detail
inside nested integer partitions:

    B1 = U1 B0 + w1,   C1 B1 = B0      (G1 16x18)
    B2 = U2 B1 + w2,   C2 B2 = B1      (G2 32x45)

This module exposes a DPABoard-compatible object (``parameters``, ``assemble_unit``,
``assemble_opt_board``, ``preprocess``, ``clamp_units``) so the D2 trainer fork can reuse the
existing D3 renderer/equalisation/checkpoint machinery with only the board parameterisation
replaced.  The fixed geometry and dense maps live in ``utils.d2_grid``.

Only ``stage='g1'`` (learn w1) and ``stage='g2'`` (learn w2 from an accepted B1) are
implemented.  ``g2`` requires the exact ``_b1.npy`` artifact saved by a g1 run; it is not a
warm start from a lossy image.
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
    """Anchored nested refinement board for D2-A (G1) and D2-B (G2).

    ``assemble_unit()`` always returns the full 32x45 unit the renderer expects:
      * stage g1: U2 B1 (G1 texture lifted to pixels; w2 absent)
      * stage g2: U2 B1 + w2 (full B2)
    The G1 state is available via ``b1_state()`` for saving/auditing.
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
    ):
        if tuple(unit_size) != (UNIT_H, UNIT_W):
            raise ValueError(f"D2 v0.1 expects unit_size {(UNIT_H, UNIT_W)}, got {unit_size}")
        if stage not in ("g1", "g2"):
            raise ValueError(f"stage must be 'g1' or 'g2', got {stage!r}")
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
        self.B0 = self._c1(self._c2(anchor)).detach()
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
        if stage == "g1":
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
        return self.B1_fixed

    def details(self) -> torch.Tensor:
        """Current projected detail field (w1 in g1, w2 in g2)."""
        if self.stage == "g1":
            return self.project_w1(self.raw)
        return self.project_w2(self.raw)

    def assemble_unit(self) -> torch.Tensor:
        """Full 32x45 rendered unit: U2 B1 in g1, U2 B1 + w2 in g2."""
        if self.stage == "g1":
            return self._u2(self.b1_state())
        return self._u2(self.B1_fixed) + self.project_w2(self.raw)

    def parameters(self):
        """Only the new detail field is optimizable; the anchor/parent is frozen."""
        return [self.raw]

    def clamp_units(self, eps: float = 0.5):
        """Clamp the rendered state to [-eps, eps] while preserving exact parent readback.

        Alternating projection between the box and the affine parent-mean constraint.  For
        ordinary D2 states the detail is small and clipping is inactive; the loop is still
        needed because optimizer steps are unconstrained before this call.  Feasibility is
        guaranteed whenever each parent mean lies in [-eps, eps] (the constant parent is a
        feasible point), which preflight checks for the anchor.
        """
        eps = float(eps)
        with torch.no_grad():
            iters = 0
            for iters in range(1, 51):
                if self.stage == "g1":
                    cur = self._b1_g1().detach()
                    clipped = cur.clamp(-eps, eps)
                    new = self._u1(self.B0) + self.project_w1(clipped - self._u1(self.B0))
                else:
                    cur = self.assemble_unit().detach()
                    clipped = cur.clamp(-eps, eps)
                    new = self._u2(self.B1_fixed) + self.project_w2(clipped - self._u2(self.B1_fixed))
                if float(torch.max(torch.abs(new - cur)).item()) < 1e-7:
                    break
            self._clamp_iters = iters
            if self.stage == "g1":
                new_w = self.project_w1(new - self._u1(self.B0))
                self.raw.data.copy_(new_w)
            else:
                new_w = self.project_w2(new - self._u2(self.B1_fixed))
                self.raw.data.copy_(new_w)

    # ------------------------------------------------------------------ audit helpers
    def audit(self) -> Dict[str, float]:
        """Exact algebraic readback/tone audit for logs and preflight."""
        with torch.no_grad():
            b1 = self.b1_state().detach()
            b2 = self.assemble_unit().detach()
            c1_b1 = self._c1(b1)
            c2_b2 = self._c2(b2)
            c1c2_b2 = self._c1(c2_b2)
            out = {
                "anchor_recon_err": float(self.anchor_reconstruction_error),
                "C1_B1_minus_B0": float(torch.max(torch.abs(c1_b1 - self.B0)).item()),
                "C2_B2_minus_B1": float(torch.max(torch.abs(c2_b2 - b1)).item()),
                "C1C2_B2_minus_B0": float(torch.max(torch.abs(c1c2_b2 - self.B0)).item()),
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
            "parent_path": self.parent_path,
            "g0_shape": [G0_H, G0_W],
            "g1_shape": [G1_H, G1_W],
            "g2_shape": [G2_H, G2_W],
            "raw_shape": list(self.raw.shape),
            "dof_g1": n_g1 - n_g0,
            "dof_g2_relative_g1": n_g2 - n_g1,
            "dof_total_beyond_g0": n_g2 - n_g0,
            "clamp_iters_last": self._clamp_iters,
        }
