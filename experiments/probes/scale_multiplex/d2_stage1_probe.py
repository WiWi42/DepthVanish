# -*- encoding: utf-8 -*-
"""D2 Stage 1 — forward-only existence/mechanism probes (Step 0 and Probe A).

This runner implements the minimal first packet of the approved Stage 1 protocol
(docs/scale_multiplex/03a_D2_stage1_protocol.md, settings in 03b_D2_stage1_settings.md):

  --step step0    reference batch: B0, pilot reference, and D0 source full/envelope/adapted
                  boards.  Verifies evaluator and geometry parity before any probe is trusted.
  --step probe_a  known-effective detail graft from D0 EQDP/FULL1 onto B0 under exact D2
                  inheritance, with G1-only / G1+G2, scale ladders and matched random controls.

It never trains and never calls an optimizer.  Scoring uses the shared forward library in
experiments/lib.py (same area-sampling renderer and suppression definition as D0/D2), with
strict deterministic settings matching the D2 trainer's checkpoint evaluation.

Usage (server, repository root):

    PYTHONPATH=src python experiments/probes/scale_multiplex/d2_stage1_probe.py \
        --step step0 --outdir results/temporal/scale_multiplex/D2/stage1

Normally use the launcher:
    STEP=step0  GPU=0 bash experiments/probes/scale_multiplex/launch_d2_stage1.sh
    STEP=probe_a GPU=0 bash experiments/probes/scale_multiplex/launch_d2_stage1.sh
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from lib import (  # noqa: E402
    BOARD_HW,
    board_from_unit,
    build_scene,
    git_rev,
    leaf_restrict,
    load_cfg,
    score_board,
    sha256_array,
    sha256_file,
    window_frames,
    write_manifest,
    write_rows,
)
from utils import d2_grid as G  # noqa: E402
from utils import d2_stage1_boards as B  # noqa: E402
from utils.d2_stage1_analysis import (  # noqa: E402
    COVERAGE_THRESHOLD,
    FAILING_MID_TRAIN,
    FAR_GUARD,
    HOLDOUT_FRAMES,
    add_specificity,
    band_of_frame,
    build_condition_summaries,
    build_summary,
    split_of_frame,
)

# --------------------------------------------------------------------------- fixed frame/split
# Target and source geometry (documented in 03b_D2_stage1_settings.md).
TARGET_UNIT_HW = B.TARGET_UNIT_HW
SOURCE_UNIT_HW = B.SOURCE_UNIT_HW
TARGET_TILES = B.TARGET_TILES
SOURCE_TILES = B.SOURCE_TILES
TARGET_UNIT_W_PX = 45
SOURCE_UNIT_W_PX = 36

D2_ANCHOR_SHA256 = "47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2"
SOURCE_ROUNDS = {"EQDP": 200, "FULL1": 300}
GRAFT_SCALES = (0.25, 0.50, 1.00)
RANDOM_CONTROL_SEED = B.RANDOM_CONTROL_SEED
BRIDGE_MIN_MID_C03 = 0.80
BRIDGE_MIN_DETAIL_GAIN = 0.20
# Float32 checkpoints (including the D2 pilot reference) can sit a few 1e-8 outside
# [-0.5, 0.5]; the fixed boards are projected in float64 and should be well inside this.
TONE_BOUND_TOL = 1e-6
# D2 config stores holdout_frames as two (first,last) blocks, i.e. the flat tuple
# (277, 280, 291, 294); the expanded holdout set is HOLDOUT_FRAMES (8 frames).
HOLDOUT_BLOCKS = (277, 280, 291, 294)

# --------------------------------------------------------------------------- parity expectations
# Values from the same-run D2 smoke/preflight and the D0 canonical report.  Step 0 must pass
# these before Probe A is trusted.  Tolerances are deliberately modest: this is a harness/geometry
# parity check, not a scientific gate.
PARITY_CHECKS = [
    # label, split, band, metric, expected, tol
    ("B0_zero", "train", "overall", "c03", 0.8966, 0.010),
    ("B0_zero", "train", "overall", "mean", 0.4374, 0.005),
    ("B0_zero", "train", "far", "c03", 1.0000, 0.010),
    ("B0_zero", "train", "far", "mean", 0.4369, 0.005),
    ("B0_zero", "train", "far", "min", 0.3014, 0.010),
    ("B0_zero", "train", "mid", "c03", 0.7273, 0.010),
    ("B0_zero", "all", "overall", "c03", 0.8649, 0.010),
    ("B0_zero", "all", "overall", "mean", 0.4187, 0.005),
    ("B0_zero", "holdout", "overall", "c03", 0.7500, 0.020),
    ("PILOT__lr0.01_r20", "all", "overall", "c03", 0.8920, 0.010),
    ("PILOT__lr0.01_r20", "all", "overall", "mean", 0.4610, 0.010),
    ("PILOT__lr0.01_r20", "holdout", "overall", "c03", 0.8750, 0.020),
    ("PILOT__lr0.01_r20", "train", "overall", "c03", 0.8966, 0.010),
    ("PILOT__lr0.01_r20", "train", "overall", "mean", 0.4690, 0.010),
    ("PILOT__lr0.01_r20", "train", "far", "c03", 1.0000, 0.010),
    ("PILOT__lr0.01_r20", "train", "far", "mean", 0.4510, 0.010),
    ("PILOT__lr0.01_r20", "train", "far", "min", 0.3040, 0.010),
    # D0 source means: sanity only. D0 was rendered on CPU, whereas this probe matches the
    # D2 trainer's GPU rendering (see score_conditions); borderline coverage can flip between
    # devices, so D0 coverage is report-only in D0_COVERAGE_REFERENCE below.
    ("EQDP__full_d0", "all", "far", "mean", 0.2671, 0.020),
    ("EQDP__full_d0", "all", "mid", "mean", 0.4197, 0.020),
    ("EQDP__env_d0", "all", "far", "mean", 0.1859, 0.020),
    ("EQDP__env_d0", "all", "mid", "mean", 0.2319, 0.020),
    ("FULL1__full_d0", "all", "far", "mean", 0.3163, 0.020),
    ("FULL1__full_d0", "all", "mid", "mean", 0.4127, 0.020),
    ("FULL1__env_d0", "all", "far", "mean", 0.2251, 0.020),
    ("FULL1__env_d0", "all", "mid", "mean", 0.2687, 0.020),
]

# D0 canonical coverage values (CPU-rendered D0 forward); report-only.
D0_COVERAGE_REFERENCE = [
    ("EQDP__full_d0", "far", 0.5625),
    ("EQDP__full_d0", "mid", 1.0000),
    ("EQDP__env_d0", "far", 0.3125),
    ("EQDP__env_d0", "mid", 0.2667),
    ("FULL1__full_d0", "far", 0.6250),
    ("FULL1__full_d0", "mid", 0.9333),
    ("FULL1__env_d0", "far", 0.4375),
    ("FULL1__env_d0", "mid", 0.4667),
]

# --------------------------------------------------------------------------- strict determinism
def configure_strict_determinism() -> None:
    """Mirror the D2 trainer's strict deterministic mode (forward-only here)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTHONHASHSEED", "0")
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=False)
    if os.environ.get("DPA_STRICT_GRID_SAMPLE_CPU") == "1":
        _orig = torch.nn.functional.grid_sample

        def _strict_grid_sample(input, grid, *args, **kwargs):
            return _orig(input.cpu(), grid.cpu(), *args, **kwargs).to(input.device)

        torch.nn.functional.grid_sample = _strict_grid_sample
        print("==> STRICT deterministic mode: F.grid_sample on CPU", flush=True)
    else:
        print("==> strict F.grid_sample on CPU NOT set; parity may drift", flush=True)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    np.random.seed(0)
    cv2.setRNGSeed(0)
    cv2.setNumThreads(1)


# --------------------------------------------------------------------------- loading helpers
def load_unit_path(path: Path, expected_hw: Tuple[int, int], label: str) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{label}: missing {p}")
    if p.suffix == ".npy":
        a = np.squeeze(np.load(p)).astype(np.float64)
        if a.ndim == 3:
            a = a.mean(axis=0)
    else:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"{label}: cannot read image {p}")
        a = img.astype(np.float64) / 255.0 - 0.5
    if a.shape != expected_hw:
        raise ValueError(f"{label}: expected {expected_hw}, got {a.shape} from {p}")
    return a


def load_round_unit(run_dir: Path, round_idx: int, expected_hw: Tuple[int, int], label: str):
    d = Path(run_dir) / f"round{int(round_idx):03d}"
    npy = d / "_unit.npy"
    jpg = d / "_unit.jpg"
    if npy.exists():
        p = npy
    elif jpg.exists():
        p = jpg
    else:
        raise FileNotFoundError(f"{label}: neither {npy} nor {jpg} exists")
    return load_unit_path(p, expected_hw, label), p


# --------------------------------------------------------------------------- condition builders
def _cond_common(label: str, group: str, source: str, level: str, scale, unit: np.ndarray,
                 unit_hw: Tuple[int, int], tiles: Tuple[int, int], unit_w_px: int,
                 note: str) -> dict:
    return dict(
        label=label, group=group, source=source, level=level, scale=scale,
        unit=np.asarray(unit, dtype=np.float64), unit_hw=tuple(unit_hw),
        tiles=tuple(tiles), unit_w_px=int(unit_w_px), note=note,
    )


def build_step0_conditions(anchor: np.ndarray, pilot: np.ndarray, sources: Dict[str, np.ndarray]) -> List[dict]:
    conds: List[dict] = []
    conds.append(_cond_common(
        "B0_zero", "anchor", "B0", "g0", 0.0, anchor, TARGET_UNIT_HW, TARGET_TILES,
        TARGET_UNIT_W_PX, "D3a const/seed2024 r250 zero-detail anchor; same-run baseline",
    ))
    conds.append(_cond_common(
        "PILOT__lr0.01_r20", "pilot_reference", "D2_pilot_lr0.01_r20", "g1", 1.0,
        pilot, TARGET_UNIT_HW, TARGET_TILES, TARGET_UNIT_W_PX,
        "D2 lr=0.01 pilot r20; training artifact reference only (not primary Stage 1 evidence)",
    ))
    for src_name in ("EQDP", "FULL1"):
        src32 = sources[src_name]
        s45 = B.source_to_target_unit(src32)
        env32 = np.asarray(leaf_restrict(src32, (12, 13)), dtype=np.float64)
        env_t = B.target_g0_envelope(s45)
        conds.append(_cond_common(
            f"{src_name}__full_d0", "source_reference", src_name, "full", 1.0, src32,
            SOURCE_UNIT_HW, SOURCE_TILES, SOURCE_UNIT_W_PX,
            "D0 source full-resolution board in original 32x36 / 5-tile geometry",
        ))
        conds.append(_cond_common(
            f"{src_name}__env_d0", "source_reference", src_name, "envelope_d0", 1.0, env32,
            SOURCE_UNIT_HW, SOURCE_TILES, SOURCE_UNIT_W_PX,
            "D0 envelope-only reference: leaf 12x13 on original 32x36 unit",
        ))
        conds.append(_cond_common(
            f"{src_name}__full_resampled45", "source_reference", src_name, "full_resampled", 1.0,
            s45, TARGET_UNIT_HW, TARGET_TILES, TARGET_UNIT_W_PX,
            "source unit horizontally resampled 32x36 -> 32x45 and tiled 4x4 (geometry bridge)",
        ))
        conds.append(_cond_common(
            f"{src_name}__env_target_g0", "source_reference", src_name, "envelope_target_g0", 1.0,
            env_t, TARGET_UNIT_HW, TARGET_TILES, TARGET_UNIT_W_PX,
            "target G0 (4x5 board px) envelope of the resampled source; fine detail removed",
        ))
    return conds


def build_probe_a_conditions(anchor: np.ndarray, sources: Dict[str, np.ndarray]) -> List[dict]:
    conds: List[dict] = [
        _cond_common(
            "B0_zero", "anchor", "B0", "g0", 0.0, anchor, TARGET_UNIT_HW, TARGET_TILES,
            TARGET_UNIT_W_PX, "D3a const/seed2024 r250 zero-detail anchor; same-run baseline",
        )
    ]
    b0_g0 = B.target_g0(anchor)
    for src_name in ("EQDP", "FULL1"):
        s45 = B.source_to_target_unit(sources[src_name])
        dec = B.decompose_target_detail(s45)
        st = dec["stats"]
        for scale in GRAFT_SCALES:
            # G1-only inherited graft
            r1 = B.graft_unit(b0_g0, w1_g1=dec["w1_g1"], w2_pix=None, scale=scale)
            conds.append(_cond_common(
                f"{src_name}__graft_g1_s{scale:.2f}", "graft_g1", src_name, "g1", scale,
                r1["unit"], TARGET_UNIT_HW, TARGET_TILES, TARGET_UNIT_W_PX,
                f"B0 + scale*{src_name} G1 piecewise-constant detail (exact G0 readback); "
                f"G1 retains {st['w1_var_fraction']:.3f} of source detail variance",
            ))
            conds[-1].update(
                detail_std=r1["audit"]["detail_std"],
                g1_detail_std=r1["audit"]["g1_detail_std"],
                g2_detail_std=0.0,
                g0_readback_err=r1["audit"]["g0_readback_err"],
                g1_readback_err=r1["audit"]["g1_readback_err"],
                unit_min=r1["audit"]["unit_min"],
                unit_max=r1["audit"]["unit_max"],
                pre_g1_min=r1["pre_projection"].get("g1_min_before_projection"),
                pre_g1_max=r1["pre_projection"].get("g1_max_before_projection"),
                w1_var_fraction=st["w1_var_fraction"],
                w2_var_fraction=st["w2_var_fraction"],
                adaptation="horizontal_bilinear_32x36_to_32x45",
            )

            # Nested G1+G2 inherited graft
            r2 = B.graft_unit(b0_g0, w1_g1=dec["w1_g1"], w2_pix=dec["w2_pix"], scale=scale)
            conds.append(_cond_common(
                f"{src_name}__graft_g1g2_s{scale:.2f}", "graft_g1g2", src_name, "g1g2", scale,
                r2["unit"], TARGET_UNIT_HW, TARGET_TILES, TARGET_UNIT_W_PX,
                f"B0 + scale*{src_name} nested G1+G2 detail (exact G0 and G1 readback)",
            ))
            conds[-1].update(
                detail_std=r2["audit"]["detail_std"],
                g1_detail_std=r2["audit"]["g1_detail_std"],
                g2_detail_std=r2["audit"]["g2_detail_std"],
                g0_readback_err=r2["audit"]["g0_readback_err"],
                g1_readback_err=r2["audit"]["g1_readback_err"],
                unit_min=r2["audit"]["unit_min"],
                unit_max=r2["audit"]["unit_max"],
                pre_g1_min=r2["pre_projection"].get("g1_min_before_projection"),
                pre_g1_max=r2["pre_projection"].get("g1_max_before_projection"),
                w1_var_fraction=st["w1_var_fraction"],
                w2_var_fraction=st["w2_var_fraction"],
                adaptation="horizontal_bilinear_32x36_to_32x45",
            )

            # Matched-amplitude random control for the full G1+G2 graft at the same scale.
            rnd = B.random_matched_detail(
                scale * st["w1_pix_std"], scale * st["w2_pix_std"], seed=RANDOM_CONTROL_SEED
            )
            rr = B.graft_unit(b0_g0, w1_g1=rnd["w1_g1"], w2_pix=rnd["w2_pix"], scale=1.0)
            conds.append(_cond_common(
                f"{src_name}__random_g1g2_s{scale:.2f}", "random_control", src_name, "g1g2",
                scale, rr["unit"], TARGET_UNIT_HW, TARGET_TILES, TARGET_UNIT_W_PX,
                f"B0 + matched-amplitude random G1/G2 detail (seed={RANDOM_CONTROL_SEED}), "
                f"RMS targets {scale * st['w1_pix_std']:.4f}/{scale * st['w2_pix_std']:.4f}",
            ))
            conds[-1].update(
                detail_std=rr["audit"]["detail_std"],
                g1_detail_std=rr["audit"]["g1_detail_std"],
                g2_detail_std=rr["audit"]["g2_detail_std"],
                g0_readback_err=rr["audit"]["g0_readback_err"],
                g1_readback_err=rr["audit"]["g1_readback_err"],
                unit_min=rr["audit"]["unit_min"],
                unit_max=rr["audit"]["unit_max"],
                random_seed=RANDOM_CONTROL_SEED,
                target_w1_std=scale * st["w1_pix_std"],
                target_w2_std=scale * st["w2_pix_std"],
                actual_w1_std=rnd["stats"]["actual_w1_pix_std"],
                actual_w2_std=rnd["stats"]["actual_w2_pix_std"],
                adaptation="horizontal_bilinear_32x36_to_32x45",
            )
    return conds


def validate_conditions(conds: Sequence[dict]) -> None:
    seen = set()
    for c in conds:
        label = c["label"]
        assert label not in seen, f"duplicate condition label {label}"
        seen.add(label)
        u = c["unit"]
        assert u.shape == c["unit_hw"], (label, u.shape, c["unit_hw"])
        if c["unit_hw"] == TARGET_UNIT_HW:
            assert np.all(np.isfinite(u)), label
            assert u.min() >= -0.5 - TONE_BOUND_TOL and u.max() <= 0.5 + TONE_BOUND_TOL, (
                label, u.min(), u.max())
            err = float(G.anchor_block_constant_error(u))
            c["g0_block_constant_err"] = err
            if c["group"].startswith("graft") or c["group"] == "random_control":
                # Exact readback errors were recorded by the builder; check them here too.
                assert c.get("g0_readback_err", 0.0) <= 1e-8, (label, c.get("g0_readback_err"))
                if c.get("level") in ("g1g2",):
                    assert c.get("g1_readback_err", 0.0) <= 1e-8, (label, c.get("g1_readback_err"))
        c["unit_sha256"] = sha256_array(u.astype(np.float32))


# --------------------------------------------------------------------------- scoring
def score_conditions(scene, info, frames, args, out: Path, conds: List[dict]) -> List[dict]:
    per_frame: List[dict] = []
    units_dir = out / "units"
    units_dir.mkdir(parents=True, exist_ok=True)
    for ci, cond in enumerate(conds, 1):
        label = cond["label"]
        print(f"==> [{ci}/{len(conds)}] {label} ({cond['group']})", flush=True)
        board = board_from_unit(cond["unit"], tiles=cond["tiles"], board_hw=BOARD_HW)
        # Match the D2 trainer's checkpoint evaluation: its assembled board is on the GPU
        # during render_patch_torch.  Rendering a CPU board gives slightly different
        # bilinear/area4 samples and shifted victim predictions on fine-detail boards.
        board = board.to(scene.device)
        meta = dict(
            kind=cond["group"], value=cond.get("scale"),
            unit_w_px=int(cond["unit_w_px"]),
            unit_sha256=cond["unit_sha256"],
        )
        t0 = time.time()
        rows = score_board(scene, info, board, frames, meta,
                           dict(area_samples=int(args.area_samples)))
        elapsed = time.time() - t0
        if len(rows) != len(frames):
            raise RuntimeError(f"{label}: scored {len(rows)} frames, expected {len(frames)}")
        for r in rows:
            f = int(r["frame"])
            r["condition"] = label
            r["band"] = band_of_frame(f)
            r["split"] = split_of_frame(f)
            r["gt_depth_m"] = float(r["Z_m"])
            r["pred_depth_m"] = float(scene.focal_baseline / max(float(r["pred_disp_px"]), 1e-6))
            r["shift_over_u"] = float(
                (float(r["gt_disp_px"]) - float(r["pred_disp_px"])) / max(float(r["u_px"]), 1e-9)
            )
            if not np.isfinite(r["suppression"]):
                raise RuntimeError(f"{label}: non-finite suppression on frame {f}")
            per_frame.append(r)
        np.save(units_dir / f"{label}.npy", cond["unit"].astype(np.float32))
        sup = np.array([r["suppression"] for r in rows], dtype=float)
        print(f"    {len(rows)} frames in {elapsed:.1f}s  mean={sup.mean():+.4f}  "
              f"c03={(sup >= COVERAGE_THRESHOLD).mean():.3f}", flush=True)
    return per_frame


# --------------------------------------------------------------------------- writing/checking
PER_FRAME_COLS = [
    "condition", "frame", "band", "split", "gt_depth_m", "pred_depth_m",
    "gt_disp_px", "pred_disp_px", "suppression", "suppression_eroded", "u_px",
    "shift_over_u", "k_eff", "pixel_cov", "n_pixels",
]
SUMMARY_COLS = ["condition", "split", "band", "n", "c03", "mean", "median", "std", "min", "max"]
CONDITION_COLS = [
    "condition", "group", "source", "level", "scale", "note", "unit_hw", "tiles",
    "unit_w_px", "unit_sha256", "detail_std", "g0_block_constant_err", "g0_readback_err",
    "g1_readback_err", "unit_min", "unit_max", "g1_detail_std", "g2_detail_std",
    "w1_var_fraction", "w2_var_fraction", "pre_g1_min", "pre_g1_max", "random_seed",
    "target_w1_std", "target_w2_std", "actual_w1_std", "actual_w2_std", "adaptation",
]
CONDITION_SUMMARY_COLS = [
    "condition", "train_overall_c03", "train_overall_mean", "train_far_c03", "train_far_mean",
    "train_far_min", "train_mid_c03", "train_mid_mean", "train_mid_min", "train_near_c03",
    "all_overall_c03", "all_overall_mean", "holdout_overall_c03", "holdout_overall_mean",
    "far_guard_pass", "far_clean", "mid_mean_gain", "max_failing_mid_gain",
    "n_failing_improved_010", "mid_gain_ok", "overall_ok", "positive_raw",
]


def write_outputs(out: Path, per_frame: List[dict], summary_rows: List[dict],
                  conds: List[dict], condition_summaries: List[dict]) -> None:
    write_rows(out / "per_frame.csv", PER_FRAME_COLS,
               [{k: r.get(k) for k in PER_FRAME_COLS} for r in per_frame])
    write_rows(out / "summary.csv", SUMMARY_COLS, summary_rows)
    cond_rows = []
    for c in conds:
        row = {k: c[k] for k in CONDITION_COLS if k in c and c[k] is not None}
        row["condition"] = c["label"]
        row["unit_hw"] = "x".join(str(v) for v in c["unit_hw"])
        row["tiles"] = "x".join(str(v) for v in c["tiles"])
        cond_rows.append(row)
    write_rows(out / "conditions.csv", CONDITION_COLS, cond_rows)
    srows = []
    for r in condition_summaries:
        row = {k: r[k] for k in CONDITION_SUMMARY_COLS if k in r and r[k] is not None}
        row["condition"] = r["condition"]
        srows.append(row)
    write_rows(out / "condition_summary.csv", CONDITION_SUMMARY_COLS, srows)
    # write a richer CSV too (specificity columns)
    extra_cols = CONDITION_SUMMARY_COLS + ["specific_positive", "specificity_note"]
    write_rows(out / "condition_summary_with_specificity.csv", extra_cols,
               [{k: r[k] for k in extra_cols if k in r and r[k] is not None}
                for r in condition_summaries])


def parity_check(out: Path, summary_rows: List[dict]) -> Tuple[bool, List[str]]:
    idx = {(r["condition"], r["split"], r["band"]): r for r in summary_rows}
    lines = []
    ok_all = True
    for label, split, band, metric, expected, tol in PARITY_CHECKS:
        row = idx.get((label, split, band))
        if row is None:
            lines.append(f"PARITY {label} {split}/{band} {metric}: MISSING")
            ok_all = False
            continue
        actual = float(row.get(metric, float("nan")))
        diff = actual - expected
        ok = bool(np.isfinite(actual) and abs(diff) <= tol + 1e-12)
        ok_all = ok_all and ok
        lines.append(
            f"PARITY {label} {split}/{band} {metric}: actual={actual:.4f} "
            f"expected={expected:.4f} diff={diff:+.4f} tol={tol:.3f} "
            f"PASS={'yes' if ok else 'NO'}"
        )
    return ok_all, lines


def d0_coverage_reference(summary_rows: List[dict]) -> List[str]:
    """Report D0 coverage values without gating (D0 used CPU rendering)."""
    idx = {(r["condition"], r["split"], r["band"]): r for r in summary_rows}
    lines = []
    for label, band, expected in D0_COVERAGE_REFERENCE:
        actual = float(idx.get((label, "all", band), {}).get("c03", float("nan")))
        lines.append(
            f"REF {label} all/{band} c03: actual={actual:.4f} d0_report={expected:.4f} "
            f"diff={actual - expected:+.4f} (report-only; D0 used CPU rendering)"
        )
    return lines


def bridge_check(summary_rows: List[dict]) -> Tuple[bool, List[str]]:
    """Verify that the 32x36 -> 32x45 geometry bridge preserves the known mid effect.

    The D0 source boards are known mid-effective; after horizontal resampling to the target
    45-px period the full board must still be mid-effective, and removing its fine detail
    (target G0 envelope) must lose a substantial part of that mid effect.  If this bridge
    fails, Probe A graft interpretations would be ambiguous, so it is a Step 0 gate.
    """
    idx = {(r["condition"], r["split"], r["band"]): r for r in summary_rows}
    lines = []
    ok_all = True
    for src in ("EQDP", "FULL1"):
        full = float(idx.get((f"{src}__full_resampled45", "all", "mid"), {}).get("c03", float("nan")))
        env = float(idx.get((f"{src}__env_target_g0", "all", "mid"), {}).get("c03", float("nan")))
        gain = full - env
        ok = bool(np.isfinite(full) and np.isfinite(env)
                  and full >= BRIDGE_MIN_MID_C03 - 1e-12
                  and gain >= BRIDGE_MIN_DETAIL_GAIN - 1e-12)
        ok_all = ok_all and ok
        lines.append(
            f"BRIDGE {src}: full_resampled45 mid_c03={full:.4f} "
            f"(>= {BRIDGE_MIN_MID_C03:.2f})  target_g0_env mid_c03={env:.4f}  "
            f"detail_gain={gain:+.4f} (>= {BRIDGE_MIN_DETAIL_GAIN:.2f})  PASS={'yes' if ok else 'NO'}"
        )
    return ok_all, lines


def write_check(out: Path, header_lines: List[str], parity_lines: List[str],
                parity_ok: bool, extra_lines: List[str], status_line: str) -> None:
    text = "\n".join(header_lines + [""] + parity_lines + [""] + extra_lines + ["", status_line]) + "\n"
    (out / "check.txt").write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=("step0", "probe_a"), required=True)
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--anchor", default=str(ROOT / "results/temporal/scale_multiplex/D3a_strict/d3as_const_s2024/round250/_unit.npy"))
    ap.add_argument("--anchor-sha256", default=D2_ANCHOR_SHA256)
    ap.add_argument("--pilot", default=str(ROOT / "results/temporal/scale_multiplex/D2/pilot/lr0.01_g1/round020/_unit.npy"))
    ap.add_argument("--eqdp", default=str(ROOT / "results/temporal/distance/deeppruner_vkitti2_scene18_clone_frame296_id5_EQUALIZED"))
    ap.add_argument("--full1", default=str(ROOT / "results/temporal/bandwidth/deeppruner_FULL_seed1"))
    ap.add_argument("--outdir", default=str(ROOT / "results/temporal/scale_multiplex/D2/stage1"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--area-samples", type=int, default=4)
    args = ap.parse_args()
    if args.area_samples != 4:
        ap.error("Stage 1 must use --area-samples 4 (faithful forward, matching D2)")

    name = args.name or args.step
    out = Path(args.outdir) / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"==> Stage 1 step={args.step} output={out}", flush=True)

    cfg = load_cfg(args.cfg, args.set)
    assert tuple(cfg.patch.size) == BOARD_HW, tuple(cfg.patch.size)
    assert tuple(cfg.patch.unit_size) == TARGET_UNIT_HW, tuple(cfg.patch.unit_size)
    assert int(cfg.deploy.area_samples) == args.area_samples, cfg.deploy.area_samples
    assert tuple(cfg.deploy.train_frames) == (270, 306), tuple(cfg.deploy.train_frames)
    assert tuple(cfg.deploy.holdout_frames) == HOLDOUT_BLOCKS, tuple(cfg.deploy.holdout_frames)
    assert tuple(
        f for a, b in ((HOLDOUT_BLOCKS[0], HOLDOUT_BLOCKS[1]),
                       (HOLDOUT_BLOCKS[2], HOLDOUT_BLOCKS[3]))
        for f in range(a, b + 1)
    ) == HOLDOUT_FRAMES
    assert tuple(cfg.deploy.set_cuts) == (285, 300), tuple(cfg.deploy.set_cuts)

    configure_strict_determinism()
    device = torch.device(f"cuda:{cfg.exp.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"==> device={device}", flush=True)

    anchor_path = Path(args.anchor)
    if not anchor_path.exists():
        raise FileNotFoundError(f"anchor missing: {anchor_path}")
    anchor_sha = sha256_file(str(anchor_path))
    if args.anchor_sha256 and anchor_sha.lower() != args.anchor_sha256.lower():
        raise ValueError(f"anchor SHA mismatch: expected {args.anchor_sha256}, got {anchor_sha}")
    anchor = load_unit_path(anchor_path, TARGET_UNIT_HW, "anchor")
    anchor_err = float(G.anchor_block_constant_error(anchor))
    print(f"==> anchor={anchor_path} sha256={anchor_sha} G0-block-constant err={anchor_err:.3e}",
          flush=True)
    assert anchor_err <= 1e-5, f"anchor is not G0-block-constant enough: {anchor_err}"

    sources = {}
    source_meta = {}
    for src_name, run_dir in (("EQDP", Path(args.eqdp)), ("FULL1", Path(args.full1))):
        run_dir = run_dir if run_dir.is_absolute() else ROOT / run_dir
        unit, p = load_round_unit(run_dir, SOURCE_ROUNDS[src_name], SOURCE_UNIT_HW, src_name)
        sources[src_name] = unit
        source_meta[src_name] = dict(run_dir=str(run_dir), round=SOURCE_ROUNDS[src_name],
                                     unit_path=str(p), unit_sha256=sha256_array(unit.astype(np.float32)))
        print(f"==> source {src_name}: {p} shape={unit.shape} sha256={source_meta[src_name]['unit_sha256']}",
              flush=True)

    pilot = None
    pilot_meta = None
    if args.step == "step0":
        pilot_path = Path(args.pilot)
        if not pilot_path.exists():
            raise FileNotFoundError(f"pilot reference missing: {pilot_path}")
        pilot = load_unit_path(pilot_path, TARGET_UNIT_HW, "pilot")
        pilot_meta = dict(path=str(pilot_path), sha256=sha256_array(pilot.astype(np.float32)))
        print(f"==> pilot reference: {pilot_path} sha256={pilot_meta['sha256']}", flush=True)

    print("==> building victim + deployment (one tracking pass)", flush=True)
    scene = build_scene(cfg, seed=0, device=device)
    info = scene.deployment(patch_scale=1.0, patch_size=BOARD_HW)
    frames = window_frames(scene, info, 270, 306)
    if len(frames) != 37 or frames[0] != 270 or frames[-1] != 306:
        raise RuntimeError(f"unexpected deployed frames: n={len(frames)} first={frames[0]} last={frames[-1]}")
    scene.install_frame_cache(frames)
    z_ref = float(info.patch_corners_3d_left[:, 2].mean())
    print(f"==> frames={frames[0]}..{frames[-1]} n={len(frames)} z_ref={z_ref:.4f} m", flush=True)
    print(f"==> patch corners (left): {np.array2string(info.patch_corners_3d_left, precision=8)}",
          flush=True)
    print(f"==> visible range=[{info.start_idx},{info.end_idx}] "
          f"visible={int(np.sum(info.all_visibility))}", flush=True)

    if args.step == "step0":
        conds = build_step0_conditions(anchor, pilot, sources)
    else:
        conds = build_probe_a_conditions(anchor, sources)
    validate_conditions(conds)

    # Technical readback/bounds summary for the check file.
    tech_lines = []
    for c in conds:
        if c["unit_hw"] == TARGET_UNIT_HW:
            tech_lines.append(
                f"BOARD {c['label']}: min={c['unit'].min():+.6f} max={c['unit'].max():+.6f} "
                f"detail_std={c.get('detail_std', float('nan')):.4f} "
                f"g0_err={c.get('g0_readback_err', float('nan')):.2e} "
                f"g1_err={c.get('g1_readback_err', 0.0):.2e}"
            )
    for c in conds:
        if c["group"].startswith("graft") or c["group"] == "random_control":
            assert c["g0_readback_err"] <= 1e-8, (c["label"], c["g0_readback_err"])
            if c["level"] == "g1g2":
                assert c["g1_readback_err"] <= 1e-8, (c["label"], c["g1_readback_err"])
            assert c["unit"].min() >= -0.5 - TONE_BOUND_TOL and c["unit"].max() <= 0.5 + TONE_BOUND_TOL, (
                c["label"], c["unit"].min(), c["unit"].max())

    t_start = time.time()
    per_frame = score_conditions(scene, info, frames, args, out, conds)
    summary_rows = build_summary(per_frame)
    condition_summaries = build_condition_summaries(per_frame, summary_rows)
    cond_meta = {c["label"]: c for c in conds}
    add_specificity(condition_summaries, cond_meta)
    write_outputs(out, per_frame, summary_rows, conds, condition_summaries)

    header = [
        f"stage1_step={args.step}",
        f"git={git_rev()}",
        f"anchor_path={anchor_path}",
        f"anchor_sha256={anchor_sha}",
        f"anchor_g0_block_constant_err={anchor_err:.3e}",
        f"z_ref={z_ref:.4f} m",
        f"frames=[{frames[0]},{frames[-1]}] n={len(frames)}",
        f"area_samples={args.area_samples}",
        f"holdout_blocks={list(HOLDOUT_BLOCKS)}",
        f"holdout_frames={list(HOLDOUT_FRAMES)}",
        f"failing_mid_train={list(FAILING_MID_TRAIN)}",
        f"far_guard={FAR_GUARD}",
        f"conditions={len(conds)}",
        f"elapsed_s={time.time() - t_start:.1f}",
    ]
    parity_lines: List[str] = []
    parity_ok = True
    if args.step == "step0":
        parity_ok, parity_lines = parity_check(out, summary_rows)
        bridge_ok, bridge_lines = bridge_check(summary_rows)
        ref_lines = d0_coverage_reference(summary_rows)
        parity_lines = parity_lines + bridge_lines + ref_lines
        parity_ok = bool(parity_ok and bridge_ok)
        if not parity_ok:
            write_check(out, header, parity_lines, parity_ok, tech_lines, "PARITY: FAIL")
            print("!! Step 0 parity FAILED; see check.txt", flush=True)
            return 1
    else:
        parity_lines = ["PARITY: not applicable to probe_a (Step 0 parity gate is enforced by launcher)"]

    if args.step == "probe_a":
        pos = [r for r in condition_summaries if r["positive_raw"]]
        spec = [r for r in condition_summaries if r.get("specific_positive") == 1]
        analysis_lines = [
            f"positive_raw_conditions={len(pos)}: " + ", ".join(r["condition"] for r in pos),
            f"specific_positive_conditions={len(spec)}: " + ", ".join(r["condition"] for r in spec),
            "NOTE: positive_raw is a pre-registered screen helper, not a Stage 1 conclusion; "
            "read per-frame/mid/far metrics and the random-control pairing before deciding.",
        ]
    else:
        analysis_lines = [
            "Step 0 is a reference/parity batch; positive_raw/screen flags in condition_summary "
            "are reference-only and are not a Stage 1 result.",
        ]
    for r in condition_summaries:
        analysis_lines.append(
            f"COND {r['condition']}: train_c03={r['train_overall_c03']:.4f} "
            f"train_mean={r['train_overall_mean']:+.4f} "
            f"far={r['train_far_c03']:.3f}/{r['train_far_mean']:+.3f}/{r['train_far_min']:+.3f} "
            f"mid={r['train_mid_c03']:.3f}/{r['train_mid_mean']:+.3f} "
            f"mid_gain={r['mid_mean_gain']:+.3f} max_fail_gain={r['max_failing_mid_gain']:+.3f} "
            f"far_guard={r['far_guard_pass']} far_clean={r['far_clean']} "
            f"mid_ok={r['mid_gain_ok']} overall_ok={r['overall_ok']} "
            f"positive_raw={r['positive_raw']} spec={r.get('specific_positive', '')}"
        )
    write_check(out, header, parity_lines, parity_ok, tech_lines + [""] + analysis_lines,
                ("PARITY: PASS" if parity_ok else "PARITY: FAIL")
                if args.step == "step0" else "TECHNICAL: PASS")

    manifest_conditions = []
    for c in conds:
        manifest_conditions.append({
            "label": c["label"], "group": c["group"], "source": c["source"], "level": c["level"],
            "scale": c["scale"], "unit_hw": list(c["unit_hw"]), "tiles": list(c["tiles"]),
            "unit_w_px": c["unit_w_px"], "unit_sha256": c.get("unit_sha256"),
            "note": c.get("note", ""),
        })
    write_manifest(out, dict(
        stage1_step=args.step,
        settings_doc="docs/scale_multiplex/03b_D2_stage1_settings.md",
        config=str(args.cfg),
        overrides=list(args.set),
        anchor=dict(path=str(anchor_path), sha256=anchor_sha, g0_block_constant_err=anchor_err),
        sources=source_meta,
        pilot=pilot_meta,
        z_ref=z_ref,
        frames=[int(frames[0]), int(frames[-1])],
        n_frames=len(frames),
        area_samples=args.area_samples,
        holdout_blocks=list(HOLDOUT_BLOCKS),
        holdout_frames=list(HOLDOUT_FRAMES),
        failing_mid_train=list(FAILING_MID_TRAIN),
        far_guard=FAR_GUARD,
        random_control_seed=RANDOM_CONTROL_SEED,
        geometry_adaptation="source 32x36 -> target 32x45 by horizontal bilinear resampling; "
                            "target detail decomposed at target G0 (4x5 board px) into G1 + G2",
        conditions=manifest_conditions,
        parity_ok=parity_ok,
    ))
    print(f"==> done: {out}  parity_ok={parity_ok}", flush=True)
    return 0 if parity_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
