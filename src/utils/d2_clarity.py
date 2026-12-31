# -*- encoding: utf-8 -*-
"""Cell-level clarity losses and gradient-share calibration for Route 1b.

Loss terms (frozen in docs/scale_multiplex/d2/legibility_route1b_settings.md):

  TV0     = mean |dx| + mean |dy| on G0 (8x9)
  H0      = mean binary entropy of tone p = G0 + 0.5
  TV1     = mean |dx| + mean |dy| on B1 (16x18), B1 = lift(G0) + w1
  E1      = mean(w1^2), w1 = B1 - lift(G0) (exact zero-mean-per-G0 G1 detail)

The protocol calibrates each active term's gradient norm at round 0 (the B0 init) to
``total_share * term_share * ||g_mid||``, where ``g_mid`` is the effective equalized
mid-data gradient in that arm's trainable-parameter space.  A G1 term whose gradient is
exactly zero at zero detail (E1 always; TV1 if its boundary terms cancel) is calibrated
with a deterministic projected Gaussian G1 probe of RMS 0.01, then reset to zero.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

TERM_ORDER: Tuple[str, ...] = ("tv0", "ent0", "tv1", "energy1")
_G1_TERMS = ("tv1", "energy1")


# --------------------------------------------------------------------------- loss forms
def tv_cell(x: torch.Tensor) -> torch.Tensor:
    """Mean absolute finite difference on a cell grid; sums horizontal and vertical means."""
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if x.dim() != 3:
        raise ValueError(f"tv_cell expects (C,H,W) or (H,W), got {tuple(x.shape)}")
    dx = x.new_zeros(())
    dy = x.new_zeros(())
    if x.shape[-1] > 1:
        dx = (x[:, :, 1:] - x[:, :, :-1]).abs().mean()
    if x.shape[-2] > 1:
        dy = (x[:, 1:, :] - x[:, :-1, :]).abs().mean()
    return dx + dy


def binary_entropy_tone(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Mean binary entropy of tone values p = x + 0.5, clipped away from 0/1."""
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if x.dim() != 3:
        raise ValueError(f"binary_entropy_tone expects (C,H,W) or (H,W), got {tuple(x.shape)}")
    p = torch.clamp(x + 0.5, float(eps), 1.0 - float(eps))
    return (-(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))).mean()


def g1_energy(detail: torch.Tensor) -> torch.Tensor:
    """Mean squared projected G1 detail (zero-mean per G0 parent)."""
    return (detail * detail).mean()


def clarity_terms(board) -> Dict[str, torch.Tensor]:
    """Differentiable clarity terms for a g1/g0g1 hierarchy board (no G2)."""
    stage = getattr(board, "stage", None)
    if stage == "g2":
        raise ValueError("Route 1b clarity terms are defined on G0/G1 only; stage g2 is excluded")
    g0 = board.g0_state()
    b1 = board.b1_state()
    detail = board.details()
    return {
        "tv0": tv_cell(g0),
        "ent0": binary_entropy_tone(g0),
        "tv1": tv_cell(b1),
        "energy1": g1_energy(detail),
    }


# --------------------------------------------------------------------------- gradient helpers
def _as_params(params: Iterable[torch.Tensor]) -> List[torch.Tensor]:
    ps = list(params)
    if not ps:
        raise ValueError("legibility clarity calibration requires at least one trainable parameter")
    return ps


def _param_grad(term: torch.Tensor, params: Sequence[torch.Tensor],
                retain_graph: bool = True) -> List[torch.Tensor]:
    if not term.requires_grad:
        # Terms built only from frozen tensors (e.g. G0 TV in the frozen-G0 R1a arm)
        # are constants: their parameter gradient is exactly zero.
        return [torch.zeros_like(p) for p in params]
    gs = torch.autograd.grad(
        term, list(params), retain_graph=retain_graph, allow_unused=True)
    out: List[torch.Tensor] = []
    for g, p in zip(gs, params):
        if g is None:
            out.append(torch.zeros_like(p))
        else:
            out.append(g.detach())
    return out


def _term_grads(terms: Mapping[str, torch.Tensor], params: Sequence[torch.Tensor],
                retain_graph: bool = True) -> Dict[str, List[torch.Tensor]]:
    return {name: _param_grad(terms[name], params, retain_graph=retain_graph)
            for name in TERM_ORDER}


def grad_norm(grads: Sequence[torch.Tensor]) -> float:
    total = 0.0
    for g in grads:
        total += float((g * g).sum().item())
    return math.sqrt(total)


def _term_values(terms: Mapping[str, torch.Tensor]) -> Dict[str, float]:
    return {name: float(terms[name].detach().item()) for name in TERM_ORDER}


def _make_probe_raw(board, probe_std: float, probe_seed: int) -> torch.Tensor:
    """Deterministic projected Gaussian G1 probe standardised to RMS ``probe_std``."""
    shape = tuple(board.raw.shape)
    gen = torch.Generator(device="cpu").manual_seed(int(probe_seed))
    z = torch.randn(shape, generator=gen, dtype=torch.float32).to(board.raw.device)
    w = board.project_w1(z)
    rms = float(w.pow(2).mean().sqrt().item())
    if not math.isfinite(rms) or rms <= 1e-12:
        raise RuntimeError("G1 probe has zero/non-finite RMS")
    w = w * (float(probe_std) / rms)
    return w.detach()


def make_probe_raw(board, probe_std: float = 0.01, probe_seed: int = 0) -> torch.Tensor:
    """Public wrapper for preflight/self-tests."""
    return _make_probe_raw(board, probe_std, probe_seed)


# --------------------------------------------------------------------------- calibration
def calibrate_lambdas(
    board,
    params: Iterable[torch.Tensor],
    *,
    total_share: float,
    shares: Mapping[str, float],
    mid_grad_norm: float,
    probe_std: float = 0.01,
    probe_seed: int = 0,
    zero_tol: float = 1e-10,
) -> dict:
    """Fix lambda_i at the round-0 state.

    Each active term i receives a gradient norm ``total_share * shares[i] * ||g_mid||``.
    Inactive terms get lambda 0.  A G1 term with zero gradient at the init state is
    measured with a deterministic projected Gaussian probe (RMS ``probe_std``) and the
    probe is then reset.  The current board state (G0 and raw detail) is restored exactly.
    """
    ps = _as_params(params)
    total_share = float(total_share)
    mid_grad_norm = float(mid_grad_norm)
    if not math.isfinite(mid_grad_norm) or mid_grad_norm <= 0.0:
        raise ValueError(f"mid_grad_norm must be positive and finite, got {mid_grad_norm}")
    if total_share < 0.0:
        raise ValueError(f"total_share must be >= 0, got {total_share}")
    share_map = {t: float(shares.get(t, 0.0)) for t in TERM_ORDER}
    active = [t for t in TERM_ORDER if share_map[t] > 1e-15]
    if any(share_map[t] < 0.0 for t in TERM_ORDER):
        raise ValueError("clarity shares must be non-negative")
    if total_share == 0.0 and active:
        raise ValueError("total_share=0 but non-zero clarity shares were supplied")

    raw_snapshot = board.raw.detach().clone()
    terms0 = clarity_terms(board)
    vals0 = _term_values(terms0)
    grads0 = _term_grads(terms0, ps, retain_graph=True)
    norms0 = {t: grad_norm(grads0[t]) for t in TERM_ORDER}

    probe_used = {t: False for t in TERM_ORDER}
    probe_norms: Dict[str, float] = {}
    chosen_norms = dict(norms0)
    # Only G1 terms (TV1/E1) depend on the G1 detail and can be excited by the probe.
    need_probe = [t for t in active if t in _G1_TERMS and norms0[t] <= float(zero_tol)]
    if need_probe:
        probe_raw = _make_probe_raw(board, probe_std, probe_seed)
        try:
            with torch.no_grad():
                board.raw.copy_(probe_raw)
            terms_p = clarity_terms(board)
            grads_p = _term_grads(terms_p, ps, retain_graph=True)
            for t in need_probe:
                probe_used[t] = True
                probe_norms[t] = grad_norm(grads_p[t])
                chosen_norms[t] = probe_norms[t]
            del terms_p, grads_p
        finally:
            with torch.no_grad():
                board.raw.copy_(raw_snapshot)

    lambdas: Dict[str, float] = {t: 0.0 for t in TERM_ORDER}
    target_norms: Dict[str, float] = {t: 0.0 for t in TERM_ORDER}
    for t in active:
        norm = float(chosen_norms[t])
        if not math.isfinite(norm) or norm <= float(zero_tol):
            raise RuntimeError(
                f"cannot calibrate clarity term {t}: gradient norm {norm:.3e} is zero "
                f"even after probe={t in need_probe}")
        target = total_share * share_map[t] * mid_grad_norm
        target_norms[t] = float(target)
        lambdas[t] = float(target / norm)

    active_share = float(sum(share_map[t] for t in active))
    effective_share = float(total_share * active_share)
    calib = dict(
        total_clarity_share=float(total_share),
        shares=share_map,
        active_terms=list(active),
        active_share=active_share,
        effective_clarity_share=effective_share,
        mid_grad_norm_at_init=float(mid_grad_norm),
        target_grad_norm=target_norms,
        term_grad_norm_at_init={t: float(norms0[t]) for t in TERM_ORDER},
        calibration_grad_norm={t: float(chosen_norms[t]) for t in TERM_ORDER},
        lambdas=lambdas,
        probe_used=probe_used,
        probe_terms=list(need_probe),
        probe_std=float(probe_std) if need_probe else None,
        probe_seed=int(probe_seed) if need_probe else None,
        probe_grad_norm={t: float(probe_norms[t]) for t in need_probe},
        term_values_at_init=vals0,
        zero_tolerance=float(zero_tol),
    )
    return calib


def apply_clarity_grads(
    board,
    params: Iterable[torch.Tensor],
    lambdas: Mapping[str, float],
) -> dict:
    """Compute per-term values/gradients at the current state and the combined clarity grad.

    Returns a dict with ``grads`` (list aligned with ``params``), per-term values, raw and
    scaled gradient norms, the sum of component norms (the calibrated budget) and the norm
    of the combined clarity gradient.
    """
    ps = _as_params(params)
    terms = clarity_terms(board)
    values = _term_values(terms)
    grads = _term_grads(terms, ps, retain_graph=True)
    raw_norms = {t: grad_norm(grads[t]) for t in TERM_ORDER}
    lam = {t: float(lambdas.get(t, 0.0)) for t in TERM_ORDER}
    scaled_norms = {t: float(lam[t] * raw_norms[t]) for t in TERM_ORDER}
    combined: List[torch.Tensor] = [torch.zeros_like(p) for p in ps]
    for t in TERM_ORDER:
        if lam[t] == 0.0:
            continue
        for i, g in enumerate(grads[t]):
            combined[i] = combined[i] + lam[t] * g
    return dict(
        grads=combined,
        terms_values=values,
        raw_grad_norms=raw_norms,
        scaled_grad_norms=scaled_norms,
        clarity_component_sum=float(sum(scaled_norms.values())),
        clarity_grad_norm=float(grad_norm(combined)),
        lambdas=lam,
    )


def probe_smoke(board, params: Iterable[torch.Tensor], probe_std: float = 0.01,
                probe_seed: int = 0) -> dict:
    """Small preflight helper: check a G1 probe excites TV1/E1 and zero state is restored."""
    ps = _as_params(params)
    raw_before = board.raw.detach().clone()
    terms0 = clarity_terms(board)
    g0_norms = {t: grad_norm(_param_grad(terms0[t], ps, retain_graph=True)) for t in TERM_ORDER}
    probe_raw = _make_probe_raw(board, probe_std, probe_seed)
    try:
        with torch.no_grad():
            board.raw.copy_(probe_raw)
        terms_p = clarity_terms(board)
        gp = {t: grad_norm(_param_grad(terms_p[t], ps, retain_graph=True)) for t in TERM_ORDER}
    finally:
        with torch.no_grad():
            board.raw.copy_(raw_before)
    restored = float((board.raw.detach() - raw_before).abs().max().item())
    return dict(
        zero_grad_norms=g0_norms, probe_grad_norms=gp,
        probe_raw_std=float(probe_raw.std().item()),
        probe_raw_rms=float(probe_raw.pow(2).mean().sqrt().item()),
        restored_max_abs=restored,
    )
