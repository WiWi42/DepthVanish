# -*- encoding: utf-8 -*-
"""Local pure-NumPy self-test for Stage 1 board construction.

Run from the repository root:

    PYTHONPATH=src python experiments/probes/scale_multiplex/d2_scale_multiplex/d2_stage1_selftest.py

It does not import torch, cv2 or the victim.  It checks the geometry adaptation, the target
G0/G1/G2 decomposition, exact inherited readback and tone bounds using real D0 source units
and a real D2-geometry anchor (D1b r250 is used locally as a stand-in; the server run uses
the actual D3a r250 anchor).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from utils import d2_grid as G  # noqa: E402
from utils import d2_stage1_boards as B  # noqa: E402


def load_unit(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        a = np.squeeze(np.load(path))
    else:
        a = np.asarray(Image.open(path).convert("L"), dtype=np.float64) / 255.0 - 0.5
    return np.asarray(a, dtype=np.float64)


def main() -> int:
    print("D2 Stage 1 board self-test")
    anchor_path = ROOT / "results/temporal/scale_multiplex/D1b/d1b_allframe/round250/_unit.npy"
    sources = {
        "FULL1": ROOT / "results/temporal/bandwidth/deeppruner_FULL_seed1/round300/_unit.npy",
        "EQDP": ROOT / "results/temporal/distance/deeppruner_vkitti2_scene18_clone_frame296_id5_EQUALIZED/round200/_unit.jpg",
    }
    anchor = load_unit(anchor_path)
    assert anchor.shape == B.TARGET_UNIT_HW, anchor.shape
    b0_g0 = B.target_g0(anchor)
    anchor_err = float(np.max(np.abs(anchor - G.unit_from_b0(b0_g0))))
    print(f"  anchor shape={anchor.shape} G0-block-constant error={anchor_err:.3e}")
    assert anchor_err < 1e-9

    # geometry adaptation
    const = np.full((32, 36), 0.123, dtype=np.float64)
    assert np.allclose(B.source_to_target_unit(const), 0.123, atol=1e-12)
    for name, path in sources.items():
        src = load_unit(path)
        assert src.shape == B.SOURCE_UNIT_HW, (name, src.shape)
        target = B.source_to_target_unit(src)
        assert target.shape == B.TARGET_UNIT_HW, target.shape
        dec = B.decompose_target_detail(target)
        st = dec["stats"]
        print(f"\n  source {name}: 32x36 -> 32x45")
        print(f"    target std={target.std():.4f} G0 std={st['g0_std']:.4f} "
              f"detail std={st['detail_std']:.4f}")
        print(f"    w1 std={st['w1_pix_std']:.4f} ({st['w1_var_fraction']:.3f} var) "
              f"w2 std={st['w2_pix_std']:.4f} ({st['w2_var_fraction']:.3f} var)")
        assert abs(st["w1_var_fraction"] + st["w2_var_fraction"] - 1.0) < 1e-9
        assert st["detail_g0_mean_max"] < 1e-10, st["detail_g0_mean_max"]
        assert st["w2_g1_mean_max"] < 1e-10, st["w2_g1_mean_max"]
        assert st["identity_max_abs"] < 1e-10, st["identity_max_abs"]

        for scale in (0.25, 0.5, 1.0):
            g1 = B.graft_unit(b0_g0, w1_g1=dec["w1_g1"], w2_pix=None, scale=scale)
            g2 = B.graft_unit(b0_g0, w1_g1=dec["w1_g1"], w2_pix=dec["w2_pix"], scale=scale)
            g2_only = B.graft_unit(b0_g0, w1_g1=None, w2_pix=dec["w2_pix"], scale=scale)
            for label, res in (("g1", g1), ("g2", g2), ("g2_only", g2_only)):
                a = res["audit"]
                u = res["unit"]
                assert u.shape == B.TARGET_UNIT_HW
                assert a["unit_min"] >= -0.5 - 1e-9 and a["unit_max"] <= 0.5 + 1e-9, (label, a)
                assert a["g0_readback_err"] < 1e-8, (name, scale, label, a)
                if label in ("g2", "g2_only"):
                    assert a["g1_readback_err"] < 1e-8, (name, scale, label, a)
                print(f"    scale={scale:.2f} {label}: bounds=[{a['unit_min']:+.3f},{a['unit_max']:+.3f}] "
                      f"detail_std={a['detail_std']:.4f} "
                      f"g0_err={a['g0_readback_err']:.2e} g1_err={a['g1_readback_err']:.2e}")

        # matched-amplitude random control: same variance targets, zero means, exact readback
        rnd = B.random_matched_detail(st["w1_pix_std"], st["w2_pix_std"])
        rs = rnd["stats"]
        assert rs["w1_g0_mean_max"] < 1e-10 and rs["w2_g1_mean_max"] < 1e-10, rs
        for scale in (0.25, 0.5, 1.0):
            res = B.graft_unit(b0_g0, w1_g1=rnd["w1_g1"], w2_pix=rnd["w2_pix"], scale=scale)
            a = res["audit"]
            assert a["g0_readback_err"] < 1e-8 and a["g1_readback_err"] < 1e-8, a
            assert a["unit_min"] >= -0.5 - 1e-9 and a["unit_max"] <= 0.5 + 1e-9, a
        print(f"    random matched control: w1/w2 std targets="
              f"{rs['target_w1_pix_std']:.4f}/{rs['target_w2_pix_std']:.4f} -> "
              f"actual={rs['actual_w1_pix_std']:.4f}/{rs['actual_w2_pix_std']:.4f}; readback OK")

    # G2-only structured patterns: zero mean per G1, unit RMS, exact readback when grafted.
    for kind in ("checkerboard", "horizontal_stripe"):
        p = B.g2_structured_pattern(kind)
        assert p.shape == B.TARGET_UNIT_HW
        assert abs(float(np.sqrt(np.mean(p * p))) - 1.0) < 1e-12
        assert float(np.max(np.abs(G.coarsen2(p)))) < 1e-12
        for scale in (0.25, 0.5, 1.0):
            target_std = scale * 0.1365
            res = B.graft_unit(b0_g0, w1_g1=None, w2_pix=p * target_std, scale=1.0)
            a = res["audit"]
            assert a["g0_readback_err"] < 1e-8 and a["g1_readback_err"] < 1e-8, (kind, scale, a)
            assert a["unit_min"] >= -0.5 - 1e-9 and a["unit_max"] <= 0.5 + 1e-9, (kind, scale, a)
        print(f"  structured G2 {kind}: zero-per-G1, unit RMS, readback OK")

    # Probe B-amend: G0-grain microtexture organizations.  Each pattern has zero mean per G0
    # grain and unit RMS; grafting preserves G0 exactly while allowing G1 to vary inside grain.
    for kind in B.G0_MICROTEXTURE_KINDS:
        p = B.g0_microtexture_pattern(kind)
        assert p.shape == B.TARGET_UNIT_HW
        assert abs(float(np.sqrt(np.mean(p * p))) - 1.0) < 1e-12, kind
        assert float(np.max(np.abs(B.target_g0(p)))) < 1e-10, kind
        w1 = G.coarsen2(p)
        w1_pix = G.lift2(w1)
        w2 = p - w1_pix
        res = B.graft_unit(b0_g0, w1_g1=w1, w2_pix=w2, scale=0.1365)
        a = res["audit"]
        g1dev = float(np.max(np.abs(G.coarsen2(res["unit"]) - G.lift1(b0_g0))))
        assert a["g0_readback_err"] < 1e-8, (kind, a)
        assert a["g1_readback_err"] < 1e-8, (kind, a)
        assert a["unit_min"] >= -0.5 - 1e-9 and a["unit_max"] <= 0.5 + 1e-9, (kind, a)
        print(f"  G0 microtexture {kind}: zero-per-G0, unit RMS, g1dev={g1dev:.4f}, "
              f"detail_std={a['detail_std']:.4f}, readback OK")

    print("\nD2 Stage 1 board self-test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
