#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 0 preflight for D2 v0.1 / Route 1b: anchor, hierarchy, exact readback, projection, gradients.

This is the torch half of preflight.  It does NOT need the dataset or victim model; it checks
that the D2 board is mathematically consistent with the anchor and that autograd reaches the
new detail parameters.  ``--stage g0g1`` additionally checks the trainable-G0+G1 joint clamp,
exact C1 B1 = G0 readback and gradients to both G0 and G1.  The full renderer round-0 equality
and 2-round strict smoke are run by the trainer (``launch_d2_legibility.sh --smoke``).

Example (server):
    cd /data3/luqi/yxing/stereo_PhysicalAttack
    PYTHONPATH=src /data3/luqi/yxing/conda_env/dpa/bin/python \
      experiments/probes/scale_multiplex/d2_scale_multiplex/d2_preflight.py \
      --stage g0g1 \
      --anchor results/temporal/scale_multiplex/D3a_strict/d3as_const_s2024/round250/_unit.npy \
      --sha256 <optional-known-sha> \
      --out results/temporal/scale_multiplex/D2/preflight
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from utils import d2_grid as G  # noqa: E402
from utils.d2_hierarchy import D2HierarchyBoard  # noqa: E402


def _to_python(obj):
    if isinstance(obj, dict):
        return {k: _to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_python(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def run(args) -> dict:
    grid_summary = G.get_layout().summary()
    grid_selftest = G.selftest_arrays()

    board = D2HierarchyBoard(
        unit_size=(32, 45),
        board_size=(128, 181),
        colored=False,
        device=args.device,
        stage=args.stage,
        anchor_path=args.anchor,
        parent_path=args.parent,
        anchor_sha256=args.sha256 or None,
        readback_tol=args.readback_tol,
    )
    info = board.info()
    checks = {}
    readback_keys = (
        ("C1_B1_minus_G0", "C2_B2_minus_B1", "C1C2_B2_minus_G0")
        if args.stage == "g0g1" else
        ("C1_B1_minus_B0", "C2_B2_minus_B1", "C1C2_B2_minus_B0")
    )

    # 1. Zero-detail round-0 equality.
    with torch.no_grad():
        board.raw.zero_()
        if args.stage in ("g1", "g0g1"):
            expected0 = board.anchor_unit
        else:
            expected0 = board._u2(board.B1_fixed)
        got0 = board.assemble_unit()
        checks["round0_max_abs"] = float(torch.max(torch.abs(got0 - expected0)).item())
        checks["anchor_block_constant_err"] = float(board.anchor_reconstruction_error)
    assert checks["round0_max_abs"] <= args.readback_tol, checks

    # 2. Algebraic audit at zero detail.
    audit0 = board.audit()
    checks["anchor_bounds"] = [board.anchor_min, board.anchor_max]
    checks["B0_bounds"] = [board.B0_min, board.B0_max]
    for key in readback_keys:
        assert audit0[key] <= args.readback_tol, (key, audit0)
    if args.stage == "g0g1":
        assert audit0["G0_minus_B0"] <= args.readback_tol, audit0
    checks["audit_zero"] = audit0

    # 3. Random-detail readback + clamp/projection round-trip.
    gen = torch.Generator(device="cpu").manual_seed(20261228)
    with torch.no_grad():
        raw_shape = board.raw.shape
        sigma = 0.05 if args.stage == "g1" else 0.03
        board.raw.copy_(torch.randn(raw_shape, generator=gen, dtype=torch.float32) * sigma)
        if args.stage == "g0g1":
            # Perturb G0 inside the tone box so the joint G0/G1 clamp is exercised.
            g0_noise = torch.randn(board.g0.shape, generator=gen, dtype=torch.float32) * 0.08
            board.g0.copy_((board.B0 + g0_noise).clamp(-0.5, 0.5))
    audit_rand = board.audit()
    for key in readback_keys:
        assert audit_rand[key] <= args.readback_tol, (key, audit_rand)
    board.clamp_units(0.5)
    audit_clamped = board.audit()
    for key in readback_keys:
        assert audit_clamped[key] <= args.readback_tol, (key, audit_clamped)
    assert audit_clamped["unit_min"] >= -0.5 - 1e-4 and audit_clamped["unit_max"] <= 0.5 + 1e-4, audit_clamped
    assert audit_clamped["G0_min"] >= -0.5 - 1e-4 and audit_clamped["G0_max"] <= 0.5 + 1e-4, audit_clamped
    checks["audit_random_no_clamp"] = audit_rand
    checks["audit_random_clamped"] = audit_clamped
    checks["clamp_iters"] = int(board._clamp_iters)

    # 4. Gradient path reaches the new detail parameter from zero detail.
    with torch.no_grad():
        board.raw.zero_()
        if args.stage == "g0g1":
            board.g0.copy_(board.B0)
    for p in board.parameters():
        p.grad = None
    torch.manual_seed(20261228)
    pattern = torch.randn_like(board.assemble_unit())
    loss = (board.assemble_unit() * pattern).mean()
    loss.backward()
    grad = board.raw.grad
    assert grad is not None, "D2 detail parameter received no gradient"
    gmax = float(torch.max(torch.abs(grad)).item())
    assert np.isfinite(gmax) and gmax > 0.0, f"bad D2 gradient: finite={np.isfinite(gmax)}, max={gmax}"
    checks["grad_max_abs_nonzero"] = gmax
    if args.stage == "g0g1":
        assert board.g0.grad is not None, "trainable G0 received no gradient"
        g0max = float(torch.max(torch.abs(board.g0.grad)).item())
        assert np.isfinite(g0max) and g0max > 0.0, \
            f"bad G0 gradient: finite={np.isfinite(g0max)}, max={g0max}"
        checks["g0_grad_max_abs_nonzero"] = g0max

    # 5. Restore zero-detail state and re-audit.
    with torch.no_grad():
        board.raw.zero_()
        if args.stage == "g0g1":
            board.g0.copy_(board.B0)
    for p in board.parameters():
        p.grad = None
    audit_final = board.audit()
    checks["audit_final"] = audit_final
    if args.stage == "g0g1":
        assert audit_final["G0_minus_B0"] <= args.readback_tol, audit_final
        assert audit_final["C1_B1_minus_G0"] <= args.readback_tol, audit_final
        assert audit_final["C1C2_B2_minus_G0"] <= args.readback_tol, audit_final
    if args.stage == "g2":
        checks["parent_C1_err"] = float(board.parent_reconstruction_error)

    return {
        "ok": True,
        "stage": args.stage,
        "device": str(args.device),
        "torch": torch.__version__,
        "grid": grid_summary,
        "grid_selftest": grid_selftest,
        "board_info": info,
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("g1", "g2", "g0g1"), default="g1")
    parser.add_argument("--anchor", required=True, help="D3a r250 _unit.npy (exact float32)")
    parser.add_argument("--parent", default=None, help="accepted g1 _b1.npy (required for g2)")
    parser.add_argument("--sha256", default=None, help="optional expected anchor SHA-256")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--readback-tol", type=float, default=1e-5)
    parser.add_argument("--out", default=None, help="optional output directory for preflight.json/check.txt")
    args = parser.parse_args()

    try:
        result = run(args)
    except Exception as exc:  # keep a readable failure artifact for the server log
        print(f"D2 preflight: FAIL: {exc}", file=sys.stderr)
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        if args.out:
            try:
                out_dir = Path(args.out)
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "preflight_failure.txt").write_text(
                    f"D2 preflight: FAIL\n{exc}\n\n{tb}\n", encoding="utf-8"
                )
            except Exception:
                pass
        return 1

    text = json.dumps(_to_python(result), indent=2, sort_keys=True)
    print("D2 preflight: PASS")
    print(text)
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "preflight.json").write_text(text + "\n", encoding="utf-8")
        (out_dir / "check.txt").write_text(
            "D2 preflight: PASS\n"
            f"stage={result['stage']}\n"
            f"anchor={result['board_info']['anchor_path']}\n"
            f"anchor_sha256={result['board_info']['anchor_sha256']}\n"
            f"round0_max_abs={result['checks']['round0_max_abs']:.3e}\n"
            f"readback_zero={result['checks']['audit_zero']}\n"
            f"grad_max_abs_nonzero={result['checks']['grad_max_abs_nonzero']:.6e}\n"
            + text + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
