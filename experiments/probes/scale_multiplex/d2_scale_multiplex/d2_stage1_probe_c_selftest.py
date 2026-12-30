# -*- encoding: utf-8 -*-
"""Local self-test for the frozen Probe C configuration, boards and far constraint.

Run from the repository root:

    PYTHONPATH=src python experiments/probes/scale_multiplex/d2_scale_multiplex/d2_stage1_probe_c_selftest.py

The sampling/projection tests use synthetic homographies and require only NumPy.  If local
Probe B units are present, the script also verifies the exact Probe C carriers against the
stored Probe B boards and checks the free/flat-coarse amplitude construction.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from utils import d2_grid as G  # noqa: E402
from utils import d2_stage1_boards as B  # noqa: E402
from utils import d2_stage1_sampling as S  # noqa: E402
from utils import d2_stage1_steps as St  # noqa: E402


def load_probe_builder():
    """Import d2_stage1_probe.py without torch/cv2/lib (only its builders are needed)."""
    for name in ("cv2", "torch"):
        sys.modules.setdefault(name, types.ModuleType(name))
    lib = types.ModuleType("lib")

    def _missing(name):
        def _raise(*_args, **_kwargs):
            raise RuntimeError(f"stub lib.{name} called")
        return _raise

    lib.__getattr__ = _missing
    import hashlib

    lib.sha256_array = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    sys.modules.setdefault("lib", lib)
    sys.path.insert(0, str(ROOT / "src"))
    spec = importlib.util.spec_from_file_location(
        "d2_stage1_probe_for_test",
        ROOT / "experiments/probes/scale_multiplex/d2_scale_multiplex/d2_stage1_probe.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synthetic_operator(block: int = 2, area_samples: int = 4):
    def H(scale: float, cx: float, cy: float) -> np.ndarray:
        return np.array([
            [scale, 0.0, cx - scale * 90.0],
            [0.0, scale, cy - scale * 64.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

    entries = []
    for f, sc, cx in [(270, 0.40, 180.0), (271, 0.42, 185.0), (272, 0.45, 190.0)]:
        for view, dx in (("left", 0.0), ("right", 3.0)):
            entries.append(dict(frame=f, view=view, H=H(sc, cx + dx, 150.0)))
    return entries


def main() -> int:
    print("D2 Stage 1 Probe C config/constraint self-test")

    assert St.STEP_EVAL_SEEDS["probe_c"] == St.BASE_EVAL_SEEDS == (0, 1, 2, 3, 4)
    assert len(St.PROBE_C_LABELS) == 8 and len(set(St.PROBE_C_LABELS)) == 8
    assert St.PROBE_C_LABELS[0] == "B0_zero"
    assert St.PROBE_C_LABELS == tuple([
        "B0_zero",
        St.PROBE_C_INHERIT_FULL1_LABEL,
        St.PROBE_C_FREE_LABEL,
        St.PROBE_C_FLAT_LABEL,
        St.PROBE_C_RANDOM_FREE_LABEL,
        St.PROBE_C_STRESS_HSTRIPE_LABEL,
        St.PROBE_C_FARCONS_FULL1_LABEL,
        St.PROBE_C_FARCONS_HSTRIPE_LABEL,
    ])
    assert St.PROBE_C_INHERIT_BRIDGES == {
        St.PROBE_C_INHERIT_FULL1_LABEL: "FULL1__g2_graft_s0.50",
        St.PROBE_C_STRESS_HSTRIPE_LABEL: "HSTRIPE__g2_s1.00",
    }
    assert set(St.PROBE_C_CONSTRAINT_LABELS) == {
        St.PROBE_C_FARCONS_FULL1_LABEL, St.PROBE_C_FARCONS_HSTRIPE_LABEL
    }
    assert St.PROBE_C_FAR_BLOCK == 2
    assert St.PROBE_C_FAR_AREA_SAMPLES == 4
    assert St.PROBE_C_FAR_TOLERANCE == 0.50
    print("  seed/eval mapping, labels, bridge/carrier mapping, fixed tolerance: PASS")

    for step, rel in St.SETTINGS_DOC.items():
        assert (ROOT / rel).exists(), (step, rel)
    print("  settings-doc mapping exists: PASS")

    # Synthetic sampling operator: rows are convex block averages, constant detail -> 1.
    entries = synthetic_operator()
    for sc in (0.40, 0.65):
        H = entries[0]["H"] if sc == 0.40 else np.array(
            [[0.65, 0.0, 200.0 - 0.65 * 90.0],
             [0.0, 0.65, 150.0 - 0.65 * 64.0],
             [0.0, 0.0, 1.0]], dtype=np.float64
        )
        rows = S.board_homography_observation_rows(
            H, (400, 300), block=2, area_samples=4
        )
        assert rows.shape[0] > 0 and rows.shape[1] == 1440
        assert np.allclose(rows.sum(axis=1), 1.0, atol=1e-10)
        assert np.allclose(rows @ np.ones(1440), 1.0, atol=1e-10)
    op = S.accumulate_far_observation_gram(
        entries, (400, 300), block=2, area_samples=4
    )
    assert op["n_rows"] > 0 and op["n_frames"] == 3 and op["n_views"] == 2
    assert np.allclose(op["gram"], op["gram"].T, atol=1e-12)
    print(f"  synthetic far operator: rows={op['n_rows']}, row sums=1, constant maps to 1: PASS")

    projector = S.FarToleranceProjector(
        op["gram"], row_count=op["n_rows"], target_far_rms_ratio=St.PROBE_C_FAR_TOLERANCE,
        metadata=dict(frames=op["frames"], n_frames=op["n_frames"], n_views=op["n_views"],
                      block=2, area_samples=4),
    )
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(32, 45))
    detail = raw - G.lift2(G.coarsen2(raw))
    d_new, stats = projector.project(detail)
    assert d_new.shape == (32, 45)
    assert np.max(np.abs(G.coarsen2(d_new))) < 1e-10
    assert abs(stats["far_tol_achieved_ratio"] - 0.5) < 1e-6, stats
    assert abs(projector.far_rms_ratio(detail, d_new) - 0.5) < 1e-6
    assert 0.0 < stats["detail_retention"] < 1.0
    assert stats["far_operator_rows"] == op["n_rows"]
    print(
        f"  tolerance projector: achieved far RMS ratio={stats['far_tol_achieved_ratio']:.6f}, "
        f"detail retention={stats['detail_retention']:.3f}, G1 zero-mean exact: PASS"
    )

    # Data-dependent checks: carriers must be exact Probe B boards; free/flat amplitudes match.
    probe_b_units = ROOT / "results/temporal/scale_multiplex/D2/stage1/probe_b_g2/units"
    b0_path = probe_b_units / "B0_zero.npy"
    if b0_path.exists():
        b0 = np.load(b0_path).astype(np.float64)
        full_path = ROOT / "results/temporal/bandwidth/deeppruner_FULL_seed1/round300/_unit.npy"
        eq_path = (ROOT / "results/temporal/distance/deeppruner_vkitti2_scene18_clone_frame296_id5_"
                   "EQUALIZED/round200/_unit.jpg")
        if full_path.exists() and eq_path.exists():
            full = np.squeeze(np.load(full_path)).astype(np.float64)
            if full.ndim == 3:
                full = full.mean(axis=0)
            eq = np.asarray(Image.open(eq_path).convert("L"), dtype=np.float64) / 255.0 - 0.5
            probe = load_probe_builder()
            conds = probe.build_probe_c_conditions(
                b0, {"EQDP": eq, "FULL1": full}, projector
            )
            probe.validate_conditions(conds)
            by_label = {c["label"]: c for c in conds}
            assert tuple(c["label"] for c in conds) == St.PROBE_C_LABELS
            for label, ref_label in St.PROBE_C_INHERIT_BRIDGES.items():
                ref = np.load(probe_b_units / f"{ref_label}.npy").astype(np.float64)
                diff = float(np.max(np.abs(by_label[label]["unit"] - ref)))
                assert diff <= 1e-6, (label, ref_label, diff)
                print(f"  carrier bridge {label} vs {ref_label}: stored max diff={diff:.2e}: PASS")
            inh = by_label[St.PROBE_C_INHERIT_FULL1_LABEL]
            target = float((inh["unit"] - b0).std())
            free = by_label[St.PROBE_C_FREE_LABEL]
            assert abs(free["free_achieved_detail_rms"] - target) < 1e-6
            assert free["g1_mean_deviation_from_b0_max"] > 1e-3
            flat = by_label[St.PROBE_C_FLAT_LABEL]
            assert abs(flat["flat_envelope_const"] - float(b0.mean())) < 1e-12
            assert flat["g1_mean_deviation_from_b0_max"] > 1e-3
            rnd = by_label[St.PROBE_C_RANDOM_FREE_LABEL]
            assert abs(rnd["free_achieved_detail_rms"] - target) < 1e-6
            print(
                f"  free/flat/random controls: matched target detail RMS={target:.6f}, "
                "free parent means nonzero: PASS"
            )
            for label in St.PROBE_C_CONSTRAINT_LABELS:
                c = by_label[label]
                assert c["g0_readback_err"] < 1e-8 and c["g1_readback_err"] < 1e-8
                assert 0.0 < c["far_tol_post_rms_ratio"] < 1.0
                print(
                    f"  constraint {label}: pre/post far RMS ratio="
                    f"{c['far_tol_pre_rms_ratio']:.3f}/{c['far_tol_post_rms_ratio']:.3f}, "
                    f"detail retention={c['far_tol_detail_retention_post']:.3f}: PASS"
                )
            print("  full 8-condition Probe C builder and readback: PASS")
        else:
            print("  local source units not present; data-dependent builder check skipped")
    else:
        print("  local Probe B units not present; bridge/board checks skipped")

    print("\nD2 Stage 1 Probe C config/constraint self-test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
