# -*- encoding: utf-8 -*-
"""D2 Stage 1 — forward-only existence/mechanism probes (Step 0, A, B, confirmation, B-amend, C).

This runner implements the minimal first packet of the approved Stage 1 protocol
(docs/scale_multiplex/d2/stage1/03a_protocol.md, settings in 03b_step0_probe_a_settings.md
for Step 0/Probe A, 03c_probe_b_g2_settings.md for Probe B, and
03d_probe_b_confirm_settings.md for confirmation, 03e_probe_b_amend_settings.md
for Probe B-amend, and 03f_probe_c_settings.md for Probe C):

  --step step0    reference batch: B0, pilot reference, and D0 source full/envelope/adapted
                  boards.  Verifies evaluator and geometry parity before any probe is trusted.
  --step probe_a  known-effective detail graft from D0 EQDP/FULL1 onto B0 under exact D2
                  inheritance, with G1-only / G1+G2, scale ladders and matched random controls.
  --step probe_b_g2  G2-only (1-px) scale probe: source G2 graft, matched random, and structured
                  G2 patterns (checkerboard, horizontal stripes), all with exact G0/G1 readback.
  --step probe_b_confirm  pre-registered fresh-victim-seed confirmation (seeds 5..9) of the
                  Probe B near-positive candidates and controls; same boards and thresholds.
  --step probe_b_amend  G0-grain microtexture organizations: fix the G0 coarse grain, vary the
                  organization of 1-px detail inside it, and check far preservation + mid gain.
  --step probe_c  inheritance/constraint attribution: inherited vs free/flat-coarse detail plus
                  a minimal stronger actual-far sampling tolerance probe.

It never trains and never calls an optimizer.  Scoring uses the shared forward library in
experiments/lib.py (same area-sampling renderer and suppression definition as D0/D2), with
strict deterministic settings matching the D2 trainer's checkpoint evaluation.

Usage (server, repository root):

    PYTHONPATH=src python experiments/probes/scale_multiplex/d2_scale_multiplex/d2_stage1_probe.py \
        --step step0 --outdir results/temporal/scale_multiplex/D2/stage1

Normally use the launcher:
    STEP=step0  GPU=0 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
    STEP=probe_a GPU=0 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
    STEP=probe_b_g2 GPU=0 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
    STEP=probe_b_confirm GPU=0 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
    STEP=probe_b_amend GPU=0 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
    STEP=probe_c GPU=0 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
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

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from lib import (  # noqa: E402
    BOARD_HW,
    board_from_unit,
    build_scene,
    git_rev,
    leaf_restrict,
    load_cfg,
    render_frames,
    _score_one,
    sha256_array,
    sha256_file,
    window_frames,
    write_manifest,
    write_rows,
)
from utils import d2_grid as G  # noqa: E402
from utils import d2_stage1_boards as B  # noqa: E402
from utils.d2_stage1_steps import (  # noqa: E402
    PROBE_B_AMEND_CONTROL_LABEL,
    PROBE_B_AMEND_LABELS,
    PROBE_B_AMEND_ORGANIZATION_LABELS,
    PROBE_B_AMEND_PATTERNS,
    PROBE_B_AMEND_REFERENCE_LABEL,
    PROBE_B_CONFIRM_LABELS,
    PROBE_B_CONFIRM_PRIMARY_LABELS,
    PROBE_C_ATTRIBUTION_LABELS,
    PROBE_C_CONSTRAINT_CARRIERS,
    PROBE_C_CONSTRAINT_LABELS,
    PROBE_C_FAR_AREA_SAMPLES,
    PROBE_C_FAR_BLOCK,
    PROBE_C_FAR_TOLERANCE,
    PROBE_C_FARCONS_FULL1_LABEL,
    PROBE_C_FARCONS_HSTRIPE_LABEL,
    PROBE_C_FLAT_LABEL,
    PROBE_C_FREE_LABEL,
    PROBE_C_INHERIT_BRIDGES,
    PROBE_C_INHERIT_FULL1_LABEL,
    PROBE_C_LABELS,
    PROBE_C_RANDOM_FREE_LABEL,
    PROBE_C_STRESS_HSTRIPE_LABEL,
    SETTINGS_DOC,
    STEP_EVAL_SEEDS,
)
from utils.d2_stage1_sampling import (  # noqa: E402
    FarToleranceProjector,
    accumulate_far_observation_gram,
)
from utils.d2_stage1_analysis import (  # noqa: E402
    COVERAGE_THRESHOLD,
    FAILING_MID_TRAIN,
    FAR_GUARD,
    HOLDOUT_FRAMES,
    add_specificity,
    band_of_frame,
    build_condition_summaries,
    build_seed_summary,
    build_summary,
    split_of_frame,
    summary_for_seed,
)

# --------------------------------------------------------------------------- fixed frame/split
# Target and source geometry (documented in 03b_step0_probe_a_settings.md).
TARGET_UNIT_HW = B.TARGET_UNIT_HW
SOURCE_UNIT_HW = B.SOURCE_UNIT_HW
TARGET_TILES = B.TARGET_TILES
SOURCE_TILES = B.SOURCE_TILES
TARGET_UNIT_W_PX = 45
SOURCE_UNIT_W_PX = 36

D2_ANCHOR_SHA256 = "47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2"
SOURCE_ROUNDS = {"EQDP": 200, "FULL1": 300}
GRAFT_SCALES = (0.25, 0.50, 1.00)
G2_STRUCTURED = (("CHECKER", "checkerboard"), ("HSTRIPE", "horizontal_stripe"))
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
# B0 seed-0 parity with the archived D2 smoke baseline.  The victim PatchMatch sampler is
# stochastic, so exact parity is only expected for the baseline at the initial RNG state (seed
# 0); fine-detail archived values are single RNG realizations and are reported separately.
B0_PARITY_CHECKS = [
    ("B0_zero", "train", "overall", "c03", 0.8966, 0.010),
    ("B0_zero", "train", "overall", "mean", 0.4374, 0.005),
    ("B0_zero", "train", "far", "c03", 1.0000, 0.010),
    ("B0_zero", "train", "far", "mean", 0.4369, 0.005),
    ("B0_zero", "train", "far", "min", 0.3014, 0.010),
    ("B0_zero", "train", "mid", "c03", 0.7273, 0.010),
    ("B0_zero", "all", "overall", "c03", 0.8649, 0.010),
    ("B0_zero", "all", "overall", "mean", 0.4187, 0.005),
    ("B0_zero", "holdout", "overall", "c03", 0.7500, 0.020),
]

# D0 source means: sanity only; D0 archived values are single RNG realizations.
D0_MEAN_CHECKS = [
    ("EQDP__full_d0", "all", "far", "mean", 0.2671, 0.020),
    ("EQDP__full_d0", "all", "mid", "mean", 0.4197, 0.020),
    ("EQDP__env_d0", "all", "far", "mean", 0.1859, 0.020),
    ("EQDP__env_d0", "all", "mid", "mean", 0.2319, 0.020),
    ("FULL1__full_d0", "all", "far", "mean", 0.3163, 0.020),
    ("FULL1__full_d0", "all", "mid", "mean", 0.4127, 0.020),
    ("FULL1__env_d0", "all", "far", "mean", 0.2251, 0.020),
    ("FULL1__env_d0", "all", "mid", "mean", 0.2687, 0.020),
]

# The D2 pilot r20 archive is one RNG realization from the training-time RNG state.  Report it
# against our seed-averaged evaluation and seed range; it does not gate Step 0.
PILOT_REFERENCE = [
    ("PILOT__lr0.01_r20", "all", "overall", "c03", 0.8920, 0.010),
    ("PILOT__lr0.01_r20", "all", "overall", "mean", 0.4610, 0.010),
    ("PILOT__lr0.01_r20", "holdout", "overall", "c03", 0.8750, 0.020),
    ("PILOT__lr0.01_r20", "train", "overall", "c03", 0.8966, 0.010),
    ("PILOT__lr0.01_r20", "train", "overall", "mean", 0.4690, 0.010),
    ("PILOT__lr0.01_r20", "train", "far", "c03", 1.0000, 0.010),
    ("PILOT__lr0.01_r20", "train", "far", "mean", 0.4510, 0.010),
    ("PILOT__lr0.01_r20", "train", "far", "min", 0.3040, 0.010),
]

# D0 canonical coverage values (single archived RNG realization); report-only.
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


def build_probe_b_conditions(anchor: np.ndarray, sources: Dict[str, np.ndarray]) -> List[dict]:
    """G2-only Probe B: source graft, matched random, and structured G2 patterns.

    B0 is the G0 parent; no G1 detail is added (G1 state = lift1(B0)); only the 1-px G2
    residual is varied.  All target units preserve C1 B1 = B0 and C2 B2 = B1 exactly.
    """
    conds: List[dict] = [
        _cond_common(
            "B0_zero", "anchor", "B0", "g0", 0.0, anchor, TARGET_UNIT_HW, TARGET_TILES,
            TARGET_UNIT_W_PX, "D3a const/seed2024 r250 zero-detail anchor; same-run baseline",
        )
    ]
    b0_g0 = B.target_g0(anchor)
    decomps = {}
    for src_name in ("EQDP", "FULL1"):
        s45 = B.source_to_target_unit(sources[src_name])
        decomps[src_name] = B.decompose_target_detail(s45)
    g2_ref_std = float(np.mean([decomps[s]["stats"]["w2_pix_std"] for s in ("EQDP", "FULL1")]))

    for src_name in ("EQDP", "FULL1"):
        dec = decomps[src_name]
        st = dec["stats"]
        for scale in GRAFT_SCALES:
            # G2-only source-detail graft
            r = B.graft_unit(b0_g0, w1_g1=None, w2_pix=dec["w2_pix"], scale=scale)
            conds.append(_cond_common(
                f"{src_name}__g2_graft_s{scale:.2f}", "graft_g2", src_name, "g2", scale,
                r["unit"], TARGET_UNIT_HW, TARGET_TILES, TARGET_UNIT_W_PX,
                f"B0 + scale*{src_name} G2-only (1-px) detail; no G1 detail; exact G0/G1 readback",
            ))
            conds[-1].update(
                detail_std=r["audit"]["detail_std"],
                g1_detail_std=0.0,
                g2_detail_std=r["audit"]["g2_detail_std"],
                g0_readback_err=r["audit"]["g0_readback_err"],
                g1_readback_err=r["audit"]["g1_readback_err"],
                unit_min=r["audit"]["unit_min"],
                unit_max=r["audit"]["unit_max"],
                w1_var_fraction=0.0,
                w2_var_fraction=st["w2_var_fraction"],
                adaptation="horizontal_bilinear_32x36_to_32x45",
            )

            # matched-amplitude random G2-only control
            rnd = B.random_matched_detail(
                0.0, scale * st["w2_pix_std"], seed=RANDOM_CONTROL_SEED
            )
            rr = B.graft_unit(b0_g0, w1_g1=None, w2_pix=rnd["w2_pix"], scale=1.0)
            conds.append(_cond_common(
                f"{src_name}__g2_random_s{scale:.2f}", "random_g2", src_name, "g2", scale,
                rr["unit"], TARGET_UNIT_HW, TARGET_TILES, TARGET_UNIT_W_PX,
                f"B0 + matched-amplitude random G2-only detail (seed={RANDOM_CONTROL_SEED}), "
                f"target RMS {scale * st['w2_pix_std']:.4f}",
            ))
            conds[-1].update(
                detail_std=rr["audit"]["detail_std"],
                g1_detail_std=0.0,
                g2_detail_std=rr["audit"]["g2_detail_std"],
                g0_readback_err=rr["audit"]["g0_readback_err"],
                g1_readback_err=rr["audit"]["g1_readback_err"],
                unit_min=rr["audit"]["unit_min"],
                unit_max=rr["audit"]["unit_max"],
                random_seed=RANDOM_CONTROL_SEED,
                target_w1_std=0.0,
                target_w2_std=scale * st["w2_pix_std"],
                actual_w1_std=0.0,
                actual_w2_std=rnd["stats"]["actual_w2_pix_std"],
                w1_var_fraction=0.0,
                w2_var_fraction=1.0,
                adaptation="horizontal_bilinear_32x36_to_32x45",
            )

    # Structured G2-only patterns; amplitudes matched to the mean source G2 RMS at each scale.
    for prefix, kind in G2_STRUCTURED:
        pattern = B.g2_structured_pattern(kind)
        for scale in GRAFT_SCALES:
            target_std = scale * g2_ref_std
            w2_pix = pattern * target_std
            rr = B.graft_unit(b0_g0, w1_g1=None, w2_pix=w2_pix, scale=1.0)
            conds.append(_cond_common(
                f"{prefix}__g2_s{scale:.2f}", "structured_g2", prefix, "g2", scale,
                rr["unit"], TARGET_UNIT_HW, TARGET_TILES, TARGET_UNIT_W_PX,
                f"B0 + {kind} G2-only pattern, target RMS {target_std:.4f} "
                f"(mean source G2 RMS {g2_ref_std:.4f} x scale); exact G0/G1 readback",
            ))
            conds[-1].update(
                detail_std=rr["audit"]["detail_std"],
                g1_detail_std=0.0,
                g2_detail_std=rr["audit"]["g2_detail_std"],
                g0_readback_err=rr["audit"]["g0_readback_err"],
                g1_readback_err=rr["audit"]["g1_readback_err"],
                unit_min=rr["audit"]["unit_min"],
                unit_max=rr["audit"]["unit_max"],
                target_w1_std=0.0,
                target_w2_std=target_std,
                actual_w1_std=0.0,
                actual_w2_std=float(w2_pix.std()),
                w1_var_fraction=0.0,
                w2_var_fraction=1.0,
                adaptation="target_geometry_structured_g2",
            )
    return conds


def build_probe_b_confirm_conditions(anchor: np.ndarray, sources: Dict[str, np.ndarray]) -> List[dict]:
    """Frozen subset of Probe B boards for the fresh-victim-seed confirmation.

    The boards are built by the same ``build_probe_b_conditions`` function and selected by
    label, so the confirmation changes only the victim evaluation seeds (5..9), not the
    diagrams, amplitudes, controls, or screening thresholds.
    """
    full = build_probe_b_conditions(anchor, sources)
    by_label = {c["label"]: c for c in full}
    missing = [label for label in PROBE_B_CONFIRM_LABELS if label not in by_label]
    if missing:
        raise ValueError(f"Probe B confirmation labels not produced by builder: {missing}")
    return [by_label[label] for label in PROBE_B_CONFIRM_LABELS]


def build_probe_b_amend_conditions(anchor: np.ndarray, sources: Dict[str, np.ndarray]) -> List[dict]:
    """Probe B-amend: G0-grain microtexture organizations on the fixed r250 base.

    The G0 coarse grain (4x5 board px) is held fixed exactly.  Inside each grain, a unit-RMS
    1-px microtexture is organized according to one of the pre-registered patterns and
    decomposed into G1/G2 components before the existing inherited graft projection.  G1 is
    allowed to vary inside each G0 grain; the G0 readback remains exact.  The two pure G2
    organizations (checker, hstripe) are exact bridges to Probe B's structured s=1.00 boards;
    one Probe B FULL1 G2-only s=1.00 board is carried as the near-positive reference.
    """
    full = build_probe_b_conditions(anchor, sources)
    by_label = {c["label"]: c for c in full}
    required = ("B0_zero", "CHECKER__g2_s1.00", "HSTRIPE__g2_s1.00", "FULL1__g2_graft_s1.00")
    missing = [label for label in required if label not in by_label]
    if missing:
        raise ValueError(f"Probe B-amend reference labels missing from Probe B builder: {missing}")

    # Same amplitude convention as Probe B's structured s=1.00 conditions: the source mean G2
    # RMS (pre-projection) is the target scale for the unit-RMS patterns.
    g2_ref_std = float(by_label["CHECKER__g2_s1.00"]["target_w2_std"])
    b0_g0 = B.target_g0(anchor)
    conds: List[dict] = [dict(by_label["B0_zero"])]
    bridge_map = {"checker": "CHECKER__g2_s1.00", "hstripe": "HSTRIPE__g2_s1.00"}

    for name in PROBE_B_AMEND_PATTERNS:
        pattern = B.g0_microtexture_pattern(name)
        w1_g1 = G.coarsen2(pattern)
        w1_pix = G.lift2(w1_g1)
        w2_pix = pattern - w1_pix
        r = B.graft_unit(b0_g0, w1_g1=w1_g1, w2_pix=w2_pix, scale=g2_ref_std)
        b1_dev = G.coarsen2(r["unit"]) - G.lift1(b0_g0)
        var_detail = float(np.var(pattern))
        label = f"G0MICRO__{name}"
        source = "RANDOM" if name == "random" else name.upper()
        cond = _cond_common(
            label, "microtexture_g0", source, "g0_microtexture", g2_ref_std,
            r["unit"], TARGET_UNIT_HW, TARGET_TILES, TARGET_UNIT_W_PX,
            f"B0 + G0-grain (4x5) {name} microtexture; exact G0 readback, G1 allowed to "
            f"vary inside grain; 1-px pre-projection RMS {g2_ref_std:.4f}",
        )
        cond.update(
            detail_std=r["audit"]["detail_std"],
            g1_detail_std=r["audit"]["g1_detail_std"],
            g2_detail_std=r["audit"]["g2_detail_std"],
            g0_readback_err=r["audit"]["g0_readback_err"],
            g1_readback_err=r["audit"]["g1_readback_err"],
            unit_min=r["audit"]["unit_min"],
            unit_max=r["audit"]["unit_max"],
            pre_g1_min=r["pre_projection"].get("g1_min_before_projection"),
            pre_g1_max=r["pre_projection"].get("g1_max_before_projection"),
            w1_var_fraction=(float(np.var(w1_pix)) / var_detail) if var_detail > 0 else 0.0,
            w2_var_fraction=(float(np.var(w2_pix)) / var_detail) if var_detail > 0 else 0.0,
            grain="g0",
            microtexture_pattern=name,
            g1_deviation_from_b0_max=float(np.max(np.abs(b1_dev))),
            microtexture_rms=g2_ref_std,
            target_w2_std=g2_ref_std,
            actual_w2_std=float(np.std(w2_pix * g2_ref_std)),
            adaptation="target_geometry_g0_microtexture",
        )
        if name == "random":
            cond["random_seed"] = B.RANDOM_CONTROL_SEED
        if name in bridge_map:
            ref_label = bridge_map[name]
            diff = float(np.max(np.abs(r["unit"] - by_label[ref_label]["unit"])))
            if diff > 1e-6:
                raise ValueError(
                    f"Probe B-amend bridge {label} vs {ref_label} differs by {diff:.3e} (>1e-6)"
                )
            cond["bridge_reference"] = ref_label
            cond["bridge_max_abs_diff"] = diff
        conds.append(cond)

    ref = dict(by_label["FULL1__g2_graft_s1.00"])
    ref["label"] = PROBE_B_AMEND_REFERENCE_LABEL
    ref["group"] = "reference_g2"
    ref["note"] = (
        "Probe B FULL1 G2-only source graft s=1.00; identical board and seeds, "
        "near-positive reference for the G0-grain organizations"
    )
    ref["bridge_reference"] = "FULL1__g2_graft_s1.00"
    ref["bridge_max_abs_diff"] = 0.0
    conds.append(ref)
    assert tuple(c["label"] for c in conds) == PROBE_B_AMEND_LABELS, tuple(
        c["label"] for c in conds
    )
    return conds


def _probe_b_bridge(
    source_cond: dict,
    *,
    label: str,
    group: str,
    note: str,
    bridge_reference: str,
) -> dict:
    """Copy a Probe B condition as a Probe C exact bridge/reference board."""
    cond = dict(source_cond)
    cond["label"] = label
    cond["group"] = group
    cond["note"] = note
    cond["parent_preservation"] = "exact"
    cond["bridge_reference"] = bridge_reference
    cond["bridge_max_abs_diff"] = 0.0
    return cond


def build_probe_c_base_conditions(anchor: np.ndarray, sources: Dict[str, np.ndarray]) -> List[dict]:
    """Probe C attribution conditions (all except the actual-far constrained boards).

    The inherited FULL1 G2 s=.50 and HSTRIPE s=1.00 boards are exact copies of the Probe B
    builders.  The free/unconstrained and flat-coarse controls use those two carriers as
    references:

    * FREE__FULL1_full_match: B0 + the full source detail (G1+G2) with no parent-mean
      preservation, tone-clipped only, and scaled so its post-clip pixel detail RMS matches
      the inherited FULL1 G2 s=.50 board.
    * FLAT__FULL1_g2_s0.50: constant envelope (B0 unit mean) + the exact inherited detail.
    * RANDOM__free_full_match: fixed-seed i.i.d. Gaussian free detail matched to the same
      post-clip pixel detail RMS, again with no parent-mean preservation.
    """
    probe_b = build_probe_b_conditions(anchor, sources)
    by_label = {c["label"]: c for c in probe_b}
    required = ("B0_zero", "FULL1__g2_graft_s0.50", "HSTRIPE__g2_s1.00")
    missing = [label for label in required if label not in by_label]
    if missing:
        raise ValueError(f"Probe C bridge labels missing from Probe B builder: {missing}")

    b0 = dict(by_label["B0_zero"])
    b0["parent_preservation"] = "exact"
    conds: List[dict] = [b0]

    inherit_full = _probe_b_bridge(
        by_label["FULL1__g2_graft_s0.50"],
        label=PROBE_C_INHERIT_FULL1_LABEL,
        group="probe_c_inherit",
        note=(
            "Probe C inherited near-positive carrier: exact Probe B FULL1 G2-only s=.50 "
            "board; exact G0/G1 readback"
        ),
        bridge_reference="FULL1__g2_graft_s0.50",
    )
    conds.append(inherit_full)

    b0_g0 = B.target_g0(anchor)
    inherited_detail = inherit_full["unit"] - anchor
    target_detail_std = float(inherited_detail.std())
    full45 = B.source_to_target_unit(sources["FULL1"])
    full_dec = B.decompose_target_detail(full45)

    # Free/unconstrained full source detail: no parent-mean preservation, tone-clipped only.
    free_res = B.scaled_clipped_unit(anchor, full_dec["detail"], target_detail_std)
    free_detail = free_res["unit"] - anchor
    free_w1_pix = G.lift2(G.coarsen2(free_detail))
    free_var = float(np.var(free_detail))
    free_cond = _cond_common(
        PROBE_C_FREE_LABEL, "probe_c_free", "FULL1", "free_full", 1.0,
        free_res["unit"], TARGET_UNIT_HW, TARGET_TILES, TARGET_UNIT_W_PX,
        "B0 + full FULL1 source detail (G1+G2) with no parent-mean preservation, tone-clipped "
        f"only; post-clip detail RMS matched to inherited board ({target_detail_std:.6f})",
    )
    free_cond.update(
        detail_std=float(free_res["actual_detail_std"]),
        g1_detail_std=float(free_w1_pix.std()),
        g2_detail_std=float((free_detail - free_w1_pix).std()),
        unit_min=float(free_res["unit"].min()),
        unit_max=float(free_res["unit"].max()),
        parent_preservation="none",
        free_target_detail_rms=float(target_detail_std),
        free_pre_projection_detail_rms=float(free_res["pre_projection_detail_std"]),
        free_achieved_detail_rms=float(free_res["actual_detail_std"]),
        free_clip_fraction=float(free_res["clip_fraction"]),
        free_scale=float(free_res["scale"]),
        free_mean_shift=float(free_res["mean_shift"]),
        g0_mean_deviation_from_b0_max=float(free_res["g0_mean_deviation_from_b0_max"]),
        g1_mean_deviation_from_b0_max=float(free_res["g1_mean_deviation_from_b0_max"]),
        w1_var_fraction=(float(np.var(free_w1_pix)) / free_var) if free_var > 0 else 0.0,
        w2_var_fraction=(
            float(np.var(free_detail - free_w1_pix)) / free_var
        ) if free_var > 0 else 0.0,
        adaptation="target_geometry_free_full_detail",
    )
    conds.append(free_cond)

    # Flat coarse envelope + the exact inherited detail.
    flat_res = B.flat_coarse_unit(anchor, inherit_full["unit"])
    flat_detail = inherit_full["unit"] - anchor
    flat_w1_pix = G.lift2(G.coarsen2(flat_detail))
    flat_var = float(np.var(flat_detail))
    flat_cond = _cond_common(
        PROBE_C_FLAT_LABEL, "probe_c_flat", "FULL1", "flat_coarse", 0.50,
        flat_res["unit"], TARGET_UNIT_HW, TARGET_TILES, TARGET_UNIT_W_PX,
        "flat coarse envelope (constant = B0 unit mean) + exact inherited FULL1 G2 s=.50 "
        "detail; tone-clipped only where needed; tests B0 coarse-envelope interaction",
    )
    flat_cond.update(
        detail_std=float(flat_detail.std()),
        g1_detail_std=float(flat_w1_pix.std()),
        g2_detail_std=float((flat_detail - flat_w1_pix).std()),
        unit_min=float(flat_res["unit"].min()),
        unit_max=float(flat_res["unit"].max()),
        parent_preservation="flat_coarse",
        flat_envelope_const=float(flat_res["flat_envelope_const"]),
        flat_clip_fraction=float(flat_res["clip_fraction"]),
        flat_detail_identity_max_abs_diff=float(flat_res["detail_identity_max_abs_diff"]),
        flat_mean_shift=float(flat_res["mean_shift"]),
        g0_mean_deviation_from_b0_max=float(flat_res["g0_mean_deviation_from_b0_max"]),
        g1_mean_deviation_from_b0_max=float(flat_res["g1_mean_deviation_from_b0_max"]),
        w1_var_fraction=(float(np.var(flat_w1_pix)) / flat_var) if flat_var > 0 else 0.0,
        w2_var_fraction=(
            float(np.var(flat_detail - flat_w1_pix)) / flat_var
        ) if flat_var > 0 else 0.0,
        adaptation="target_geometry_flat_coarse",
    )
    conds.append(flat_cond)

    # Matched free-detail random control (no parent-mean preservation).
    rnd_detail = B.random_free_detail(RANDOM_CONTROL_SEED)
    rnd_res = B.scaled_clipped_unit(anchor, rnd_detail, target_detail_std)
    rnd_actual_detail = rnd_res["unit"] - anchor
    rnd_w1_pix = G.lift2(G.coarsen2(rnd_actual_detail))
    rnd_var = float(np.var(rnd_actual_detail))
    rnd_cond = _cond_common(
        PROBE_C_RANDOM_FREE_LABEL, "probe_c_random", "RANDOM", "free_full", 1.0,
        rnd_res["unit"], TARGET_UNIT_HW, TARGET_TILES, TARGET_UNIT_W_PX,
        f"B0 + fixed-seed ({RANDOM_CONTROL_SEED}) i.i.d. Gaussian free detail, no parent-mean "
        f"preservation, tone-clipped only; post-clip detail RMS matched ({target_detail_std:.6f})",
    )
    rnd_cond.update(
        detail_std=float(rnd_res["actual_detail_std"]),
        g1_detail_std=float(rnd_w1_pix.std()),
        g2_detail_std=float((rnd_actual_detail - rnd_w1_pix).std()),
        unit_min=float(rnd_res["unit"].min()),
        unit_max=float(rnd_res["unit"].max()),
        parent_preservation="none",
        random_seed=RANDOM_CONTROL_SEED,
        free_target_detail_rms=float(target_detail_std),
        free_pre_projection_detail_rms=float(rnd_res["pre_projection_detail_std"]),
        free_achieved_detail_rms=float(rnd_res["actual_detail_std"]),
        free_clip_fraction=float(rnd_res["clip_fraction"]),
        free_scale=float(rnd_res["scale"]),
        free_mean_shift=float(rnd_res["mean_shift"]),
        g0_mean_deviation_from_b0_max=float(rnd_res["g0_mean_deviation_from_b0_max"]),
        g1_mean_deviation_from_b0_max=float(rnd_res["g1_mean_deviation_from_b0_max"]),
        w1_var_fraction=(
            float(np.var(rnd_w1_pix)) / rnd_var
        ) if rnd_var > 0 else 0.0,
        w2_var_fraction=(
            float(np.var(rnd_actual_detail - rnd_w1_pix)) / rnd_var
        ) if rnd_var > 0 else 0.0,
        adaptation="target_geometry_random_free_detail",
    )
    conds.append(rnd_cond)

    stress = _probe_b_bridge(
        by_label["HSTRIPE__g2_s1.00"],
        label=PROBE_C_STRESS_HSTRIPE_LABEL,
        group="probe_c_stress",
        note=(
            "Probe C stress carrier: exact Probe B HSTRIPE G2-only s=1.00 board; "
            "mid_gain_ok but far-leaky reference for the actual-far tolerance probe"
        ),
        bridge_reference="HSTRIPE__g2_s1.00",
    )
    conds.append(stress)
    return conds


def build_probe_c_constraint_conditions(
    anchor: np.ndarray,
    carriers: Dict[str, dict],
    far_projector: FarToleranceProjector,
) -> List[dict]:
    """Apply the actual-far sampling tolerance to the two Probe C carrier boards."""
    b0_g0 = B.target_g0(anchor)
    conds: List[dict] = []
    for label in PROBE_C_CONSTRAINT_LABELS:
        carrier_label = PROBE_C_CONSTRAINT_CARRIERS[label]
        base = carriers[carrier_label]
        original_detail = base["unit"] - anchor
        if float(np.max(np.abs(G.coarsen2(original_detail)))) > 1e-7:
            raise ValueError(f"{carrier_label}: detail is not zero-mean per G1")
        constrained_detail, stats = far_projector.project(original_detail)
        graft = B.graft_unit(
            b0_g0, w1_g1=None, w2_pix=constrained_detail, scale=1.0
        )
        final_unit = graft["unit"]
        final_detail = final_unit - anchor
        pre_ratio = far_projector.far_rms_ratio(original_detail, constrained_detail)
        post_ratio = far_projector.far_rms_ratio(original_detail, final_detail)
        pre_ret = float(
            np.linalg.norm(constrained_detail) / max(np.linalg.norm(original_detail), 1e-30)
        )
        post_ret = float(
            np.linalg.norm(final_detail) / max(np.linalg.norm(original_detail), 1e-30)
        )
        cond = _cond_common(
            label, "probe_c_constraint", base["source"], "g2_farcons", base["scale"],
            final_unit, TARGET_UNIT_HW, TARGET_TILES, TARGET_UNIT_W_PX,
            f"actual-far sampling tolerance ({PROBE_C_FAR_TOLERANCE:.2f} x original far-detail "
            f"RMS; {PROBE_C_FAR_BLOCK}x{PROBE_C_FAR_BLOCK} far-pixel blocks, "
            f"area_samples={PROBE_C_FAR_AREA_SAMPLES}) applied to {carrier_label}; exact G0/G1 "
            "readback; no amplitude rescale after projection",
        )
        cond.update(
            detail_std=float(graft["audit"]["detail_std"]),
            g1_detail_std=float(graft["audit"]["g1_detail_std"]),
            g2_detail_std=float(graft["audit"]["g2_detail_std"]),
            g0_readback_err=float(graft["audit"]["g0_readback_err"]),
            g1_readback_err=float(graft["audit"]["g1_readback_err"]),
            unit_min=float(graft["audit"]["unit_min"]),
            unit_max=float(graft["audit"]["unit_max"]),
            parent_preservation="exact",
            constraint_reference=carrier_label,
            far_tol_target_ratio=float(PROBE_C_FAR_TOLERANCE),
            far_tol_lambda=float(stats["far_tol_lambda"]),
            far_tol_achieved_ratio=float(stats["far_tol_achieved_ratio"]),
            far_tol_pre_rms_ratio=float(pre_ratio),
            far_tol_post_rms_ratio=float(post_ratio),
            far_tol_detail_retention_pre=float(pre_ret),
            far_tol_detail_retention_post=float(post_ret),
            far_tol_cosine=float(stats["detail_cosine"]),
            far_tol_energy_ratio=float(stats["far_tol_energy_ratio"]),
            far_tol_post_energy_ratio=float(stats["far_tol_post_energy_ratio"]),
            far_operator_rows=int(stats["far_operator_rows"]),
            far_operator_effective_rank=int(stats["far_operator_effective_rank"]),
            far_operator_block=int(stats.get("far_operator_block", PROBE_C_FAR_BLOCK)),
            far_operator_area_samples=int(
                stats.get("far_operator_area_samples", PROBE_C_FAR_AREA_SAMPLES)
            ),
            far_operator_n_frames=int(stats.get("far_operator_n_frames", 0)),
            far_operator_n_views=int(stats.get("far_operator_n_views", 0)),
            parent_nullspace_dim=int(stats["parent_nullspace_dim"]),
            adaptation="target_geometry_actual_far_tolerance",
        )
        conds.append(cond)
    return conds


def build_probe_c_conditions(
    anchor: np.ndarray,
    sources: Dict[str, np.ndarray],
    far_projector: FarToleranceProjector,
) -> List[dict]:
    """Probe C: inherited/free/flat-coarse attribution plus actual-far tolerance boards."""
    base = build_probe_c_base_conditions(anchor, sources)
    carriers = {c["label"]: c for c in base}
    missing = [label for label in PROBE_C_CONSTRAINT_CARRIERS.values() if label not in carriers]
    if missing:
        raise ValueError(f"Probe C constraint carriers missing: {missing}")
    constrained = build_probe_c_constraint_conditions(anchor, carriers, far_projector)
    by_label = {c["label"]: c for c in base + constrained}
    conds = [by_label[label] for label in PROBE_C_LABELS]
    assert tuple(c["label"] for c in conds) == PROBE_C_LABELS, tuple(c["label"] for c in conds)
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
            parent_preservation = c.get("parent_preservation", "exact")
            if parent_preservation == "exact":
                if "g0_readback_err" in c:
                    # Exact readback errors were recorded by the builder; check them here too.
                    assert c.get("g0_readback_err", 0.0) <= 1e-8, (label, c.get("g0_readback_err"))
                if c.get("level") in ("g1g2", "g2", "g2_farcons"):
                    assert c.get("g1_readback_err", 0.0) <= 1e-8, (
                        label, c.get("g1_readback_err"))
        c["unit_sha256"] = sha256_array(u.astype(np.float32))


# --------------------------------------------------------------------------- scoring
def score_conditions(scene, info, frames, args, out: Path, conds: List[dict],
                     eval_seeds: Sequence[int]) -> List[dict]:
    per_frame: List[dict] = []
    units_dir = out / "units"
    units_dir.mkdir(parents=True, exist_ok=True)
    for ci, cond in enumerate(conds, 1):
        label = cond["label"]
        print(f"==> [{ci}/{len(conds)}] {label} ({cond['group']})", flush=True)
        board = board_from_unit(cond["unit"], tiles=cond["tiles"], board_hw=BOARD_HW)
        board = board.to(scene.device)
        t0 = time.time()
        # Render once per board; the stochastic part is the victim PatchMatch sampler inside
        # model.forward, not the renderer.
        rendered = render_frames(scene, info, board, frames,
                                 area_samples=int(args.area_samples))
        missing = [int(f) for f in frames if int(f) not in rendered]
        if missing:
            raise RuntimeError(f"{label}: render missing frames {missing}")
        rows_by_seed: Dict[int, Dict[int, dict]] = {}
        for seed in eval_seeds:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
            seed_rows: Dict[int, dict] = {}
            for f in frames:
                row = _score_one(scene, info, rendered[int(f)], int(f), int(cond["unit_w_px"]))
                if row is None:
                    raise RuntimeError(f"{label}: no score on frame {f} for seed {seed}")
                if not np.isfinite(row["suppression"]):
                    raise RuntimeError(f"{label}: non-finite suppression frame {f} seed {seed}")
                seed_rows[int(f)] = row
            rows_by_seed[int(seed)] = seed_rows
        elapsed = time.time() - t0

        for f in frames:
            f = int(f)
            seed_rows = [rows_by_seed[int(s)][f] for s in eval_seeds]
            row = dict(seed_rows[0])
            for key in ("Z_m", "u_px", "gt_disp_px", "pred_disp_px", "depth_ratio",
                        "k_eff", "b_over_w", "suppression", "suppression_eroded", "pixel_cov"):
                vals = np.asarray([float(sr[key]) for sr in seed_rows], dtype=np.float64)
                row[key] = float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else float("nan")
            supp_vals = np.asarray([float(sr["suppression"]) for sr in seed_rows], dtype=np.float64)
            row["suppression_std"] = float(supp_vals.std())
            row["suppression_min"] = float(supp_vals.min())
            row["suppression_max"] = float(supp_vals.max())
            for seed, sr in zip(eval_seeds, seed_rows):
                row[f"suppression_s{int(seed)}"] = float(sr["suppression"])
            row["condition"] = label
            row["band"] = band_of_frame(f)
            row["split"] = split_of_frame(f)
            row["gt_depth_m"] = float(row["Z_m"])
            row["pred_depth_m"] = float(scene.focal_baseline / max(float(row["pred_disp_px"]), 1e-6))
            row["shift_over_u"] = float(
                (float(row["gt_disp_px"]) - float(row["pred_disp_px"])) / max(float(row["u_px"]), 1e-9)
            )
            per_frame.append(row)
        del rendered, rows_by_seed
        np.save(units_dir / f"{label}.npy", cond["unit"].astype(np.float32))
        cond_rows = [r for r in per_frame if r["condition"] == label]
        sup = np.array([r["suppression"] for r in cond_rows], dtype=float)
        spread = float(np.mean([r["suppression_std"] for r in cond_rows]))
        print(f"    {len(cond_rows)} frames x {len(eval_seeds)} seeds in {elapsed:.1f}s  "
              f"mean={sup.mean():+.4f}  c03={(sup >= COVERAGE_THRESHOLD).mean():.3f}  "
              f"mean_seed_std={spread:.4f}", flush=True)
    return per_frame


# --------------------------------------------------------------------------- writing/checking
def per_frame_cols(eval_seeds: Sequence[int]) -> List[str]:
    return [
        "condition", "frame", "band", "split", "gt_depth_m", "pred_depth_m",
        "gt_disp_px", "pred_disp_px", "suppression", "suppression_eroded", "u_px",
        "shift_over_u", "k_eff", "pixel_cov", "n_pixels",
        "suppression_std", "suppression_min", "suppression_max",
    ] + [f"suppression_s{int(s)}" for s in eval_seeds]


SEED_SUMMARY_COLS = ["condition", "seed", "split", "band", "n", "c03", "mean", "median", "std", "min", "max"]
SUMMARY_COLS = ["condition", "split", "band", "n", "c03", "mean", "median", "std", "min", "max"]
CONDITION_COLS = [
    "condition", "group", "source", "level", "scale", "note", "unit_hw", "tiles",
    "unit_w_px", "unit_sha256", "detail_std", "g0_block_constant_err", "g0_readback_err",
    "g1_readback_err", "unit_min", "unit_max", "g1_detail_std", "g2_detail_std",
    "w1_var_fraction", "w2_var_fraction", "pre_g1_min", "pre_g1_max", "random_seed",
    "target_w1_std", "target_w2_std", "actual_w1_std", "actual_w2_std", "adaptation",
    "grain", "microtexture_pattern", "g1_deviation_from_b0_max", "microtexture_rms",
    "bridge_reference", "bridge_max_abs_diff", "parent_preservation",
    "free_target_detail_rms", "free_pre_projection_detail_rms", "free_achieved_detail_rms",
    "free_clip_fraction", "free_scale", "free_mean_shift",
    "flat_envelope_const", "flat_clip_fraction", "flat_detail_identity_max_abs_diff",
    "flat_mean_shift", "g0_mean_deviation_from_b0_max", "g1_mean_deviation_from_b0_max",
    "constraint_reference", "far_tol_target_ratio", "far_tol_lambda",
    "far_tol_achieved_ratio", "far_tol_pre_rms_ratio", "far_tol_post_rms_ratio",
    "far_tol_detail_retention_pre", "far_tol_detail_retention_post", "far_tol_cosine",
    "far_tol_energy_ratio", "far_tol_post_energy_ratio", "far_operator_rows",
    "far_operator_effective_rank", "far_operator_block", "far_operator_area_samples",
    "far_operator_n_frames", "far_operator_n_views", "parent_nullspace_dim",
]
CONDITION_SUMMARY_COLS = [
    "condition", "train_overall_c03", "train_overall_mean", "train_far_c03", "train_far_mean",
    "train_far_min", "train_mid_c03", "train_mid_mean", "train_mid_min", "train_near_c03",
    "all_overall_c03", "all_overall_mean", "holdout_overall_c03", "holdout_overall_mean",
    "far_guard_pass", "far_clean", "mid_mean_gain", "max_failing_mid_gain",
    "n_failing_improved_010", "mid_gain_ok", "overall_ok", "positive_raw",
    "far_mean_delta", "far_min_delta", "far_margin_floor", "far_preserved",
    "mid_mean_ok", "far_preserved_window",
]


def write_outputs(out: Path, per_frame: List[dict], summary_rows: List[dict],
                  seed_summary_rows: List[dict], conds: List[dict],
                  condition_summaries: List[dict], eval_seeds: Sequence[int]) -> None:
    cols = per_frame_cols(eval_seeds)
    write_rows(out / "per_frame.csv", cols,
               [{k: r.get(k) for k in cols} for r in per_frame])
    write_rows(out / "summary.csv", SUMMARY_COLS, summary_rows)
    write_rows(out / "seed_summary.csv", SEED_SUMMARY_COLS, seed_summary_rows)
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


def parity_check(out: Path, summary_rows: List[dict],
                 checks: Sequence[Tuple[str, str, str, str, float, float]],
                 prefix: str = "PARITY") -> Tuple[bool, List[str]]:
    idx = {(r["condition"], r["split"], r["band"]): r for r in summary_rows}
    lines = []
    ok_all = True
    for label, split, band, metric, expected, tol in checks:
        row = idx.get((label, split, band))
        if row is None:
            lines.append(f"{prefix} {label} {split}/{band} {metric}: MISSING")
            ok_all = False
            continue
        actual = float(row.get(metric, float("nan")))
        diff = actual - expected
        ok = bool(np.isfinite(actual) and abs(diff) <= tol + 1e-12)
        ok_all = ok_all and ok
        lines.append(
            f"{prefix} {label} {split}/{band} {metric}: actual={actual:.4f} "
            f"expected={expected:.4f} diff={diff:+.4f} tol={tol:.3f} "
            f"PASS={'yes' if ok else 'NO'}"
        )
    return ok_all, lines


def d0_coverage_reference(summary_rows: List[dict]) -> List[str]:
    """Report D0 coverage values without gating (single archived RNG realization)."""
    idx = {(r["condition"], r["split"], r["band"]): r for r in summary_rows}
    lines = []
    for label, band, expected in D0_COVERAGE_REFERENCE:
        actual = float(idx.get((label, "all", band), {}).get("c03", float("nan")))
        lines.append(
            f"REF {label} all/{band} c03: actual={actual:.4f} d0_report={expected:.4f} "
            f"diff={actual - expected:+.4f} (report-only; D0 archive is one RNG realization)"
        )
    return lines


def pilot_reference(summary_rows: List[dict], seed_summary: List[dict],
                    seeds: Sequence[int]) -> List[str]:
    """Report the pilot r20 archive against seed-averaged metrics and the seed range."""
    idx = {(r["condition"], r["split"], r["band"]): r for r in summary_rows}
    lines = []
    for label, split, band, metric, expected, _tol in PILOT_REFERENCE:
        avg = float(idx.get((label, split, band), {}).get(metric, float("nan")))
        vals = [
            float(r[metric]) for r in seed_summary
            if r["condition"] == label and r["split"] == split
            and r["band"] == band and int(r["seed"]) in set(int(s) for s in seeds)
        ]
        lo = min(vals) if vals else float("nan")
        hi = max(vals) if vals else float("nan")
        lines.append(
            f"REF {label} {split}/{band} {metric}: seed_avg={avg:.4f} "
            f"seed_range=[{lo:.4f},{hi:.4f}] archived_r20={expected:.4f} "
            f"diff={avg - expected:+.4f} (report-only; archived is one RNG realization)"
        )
    return lines


def seed_spread_lines(condition_summaries: Sequence[dict],
                      seed_summary: Sequence[dict]) -> List[str]:
    """Compact per-condition seed spread for the check file."""
    lines = []
    for rec in condition_summaries:
        cond = rec["condition"]
        mid = [float(r["mean"]) for r in seed_summary
               if r["condition"] == cond and r["split"] == "train" and r["band"] == "mid"]
        far = [float(r["c03"]) for r in seed_summary
               if r["condition"] == cond and r["split"] == "train" and r["band"] == "far"]
        lines.append(
            f"SEED {cond}: train_mid_mean=[{min(mid):.4f},{max(mid):.4f}] "
            f"train_far_c03=[{min(far):.3f},{max(far):.3f}]"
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
    ap.add_argument("--step", choices=("step0", "probe_a", "probe_b_g2", "probe_b_confirm",
                                      "probe_b_amend", "probe_c"),
                    required=True)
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
    eval_seeds = STEP_EVAL_SEEDS[args.step]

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

    probe_c_projector = None
    probe_c_op_summary = None
    if args.step == "step0":
        conds = build_step0_conditions(anchor, pilot, sources)
    elif args.step == "probe_a":
        conds = build_probe_a_conditions(anchor, sources)
    elif args.step == "probe_b_g2":
        conds = build_probe_b_conditions(anchor, sources)
    elif args.step == "probe_b_confirm":
        conds = build_probe_b_confirm_conditions(anchor, sources)
    elif args.step == "probe_b_amend":
        conds = build_probe_b_amend_conditions(anchor, sources)
    elif args.step == "probe_c":
        far_frames = [
            int(f) for f in frames
            if band_of_frame(int(f)) == "far" and split_of_frame(int(f)) == "train"
        ]
        if not far_frames:
            raise RuntimeError("Probe C: no training-far frames found")
        if len(far_frames) != 12:
            raise RuntimeError(
                f"Probe C: expected 12 training-far frames (270-276,281-285), got {far_frames}"
            )
        image_hw = None
        for f in far_frames:
            mask = info.all_masks[int(f)]
            if mask is not None:
                image_hw = (int(mask.shape[0]), int(mask.shape[1]))
                break
        if image_hw is None:
            frame0 = scene.loader.get_frame(far_frames[0], camera=0)["rgb"]
            image_hw = (int(frame0.shape[0]), int(frame0.shape[1]))
        entries = []
        for f in far_frames:
            for view, all_h, base_h in (
                ("left", info.all_homographies_left, info.H_patch_to_left),
                ("right", info.all_homographies_right, info.H_patch_to_right),
            ):
                Hf = all_h[int(f)]
                if Hf is None:
                    continue
                H = np.asarray(Hf, dtype=np.float64) @ np.asarray(base_h, dtype=np.float64)
                entries.append(dict(frame=int(f), view=view, H=H))
        expected_entries = 2 * len(far_frames)
        if len(entries) != expected_entries:
            raise RuntimeError(
                f"Probe C: expected {expected_entries} far geometry entries "
                f"(2 views x {len(far_frames)} frames), got {len(entries)}"
            )
        probe_c_op = accumulate_far_observation_gram(
            entries, image_hw,
            block=PROBE_C_FAR_BLOCK, area_samples=PROBE_C_FAR_AREA_SAMPLES,
        )
        if set(probe_c_op["frames"]) != set(far_frames):
            raise RuntimeError(
                f"Probe C: far operator missing frames; used={probe_c_op['frames']} "
                f"expected={far_frames}"
            )
        if int(probe_c_op["n_views"]) != 2:
            raise RuntimeError(
                f"Probe C: expected both stereo views in far operator, got "
                f"{probe_c_op['n_views']}"
            )
        op_meta = dict(
            frames=list(probe_c_op["frames"]),
            n_frames=int(probe_c_op["n_frames"]),
            n_views=int(probe_c_op["n_views"]),
            block=int(probe_c_op["block"]),
            area_samples=int(probe_c_op["area_samples"]),
            view_rows=dict(probe_c_op["view_rows"]),
        )
        probe_c_projector = FarToleranceProjector(
            probe_c_op["gram"],
            row_count=int(probe_c_op["n_rows"]),
            target_far_rms_ratio=PROBE_C_FAR_TOLERANCE,
            metadata=op_meta,
        )
        probe_c_op_summary = dict(
            **op_meta,
            rows=int(probe_c_op["n_rows"]),
            image_hw=list(probe_c_op["image_hw"]),
            effective_rank=int(probe_c_projector.effective_rank),
            parent_nullspace_dim=int(probe_c_projector.q.shape[1]),
            target_far_rms_ratio=float(PROBE_C_FAR_TOLERANCE),
        )
        print(
            f"==> Probe C far operator: frames={op_meta['frames']} views={op_meta['n_views']} "
            f"block={op_meta['block']} area_samples={op_meta['area_samples']} "
            f"rows={probe_c_op['n_rows']} effective_rank={probe_c_projector.effective_rank} "
            f"target_far_rms_ratio={PROBE_C_FAR_TOLERANCE:.2f}",
            flush=True,
        )
        conds = build_probe_c_conditions(anchor, sources, far_projector=probe_c_projector)
    else:
        raise ValueError(f"unknown Stage 1 step: {args.step}")
    validate_conditions(conds)

    # Technical readback/bounds summary for the check file.
    tech_lines = []
    if args.step == "probe_c" and probe_c_op_summary is not None:
        tech_lines.append(
            f"FAROP frames={probe_c_op_summary['frames']} n_frames={probe_c_op_summary['n_frames']} "
            f"views={probe_c_op_summary['n_views']} block={probe_c_op_summary['block']} "
            f"area_samples={probe_c_op_summary['area_samples']} "
            f"rows={probe_c_op_summary['rows']} "
            f"effective_rank={probe_c_op_summary['effective_rank']} "
            f"parent_nullspace_dim={probe_c_op_summary['parent_nullspace_dim']} "
            f"target_far_rms_ratio={probe_c_op_summary['target_far_rms_ratio']:.2f}"
        )
    for c in conds:
        if c["unit_hw"] == TARGET_UNIT_HW:
            if c.get("parent_preservation", "exact") == "exact":
                readback = (
                    f"g0_err={c.get('g0_readback_err', float('nan')):.2e} "
                    f"g1_err={c.get('g1_readback_err', 0.0):.2e}"
                )
            else:
                readback = (
                    f"g0dev={c.get('g0_mean_deviation_from_b0_max', float('nan')):.4f} "
                    f"g1dev={c.get('g1_mean_deviation_from_b0_max', float('nan')):.4f}"
                )
            tech_lines.append(
                f"BOARD {c['label']}: min={c['unit'].min():+.6f} max={c['unit'].max():+.6f} "
                f"detail_std={c.get('detail_std', float('nan')):.4f} "
                f"{readback}"
                + (f" g1dev={c.get('g1_deviation_from_b0_max', 0.0):.4f}"
                   if "g1_deviation_from_b0_max" in c else "")
                + (f" bridge={c.get('bridge_reference', '')}"
                   f" diff={c.get('bridge_max_abs_diff', 0.0):.2e}"
                   if "bridge_reference" in c else "")
                + (f" parent={c.get('parent_preservation', '')}"
                   if "parent_preservation" in c else "")
                + (f" free_std={c.get('free_achieved_detail_rms', float('nan')):.4f}"
                   if "free_achieved_detail_rms" in c else "")
                + (f" flat_clip={c.get('flat_clip_fraction', float('nan')):.4f}"
                   if "flat_clip_fraction" in c else "")
                + (f" farrms={c.get('far_tol_post_rms_ratio', float('nan')):.3f}"
                   f" ret={c.get('far_tol_detail_retention_post', float('nan')):.3f}"
                   if "far_tol_post_rms_ratio" in c else "")
            )
    for c in conds:
        if "g0_readback_err" in c:
            assert c["g0_readback_err"] <= 1e-8, (c["label"], c["g0_readback_err"])
            if c.get("parent_preservation", "exact") == "exact" and c["level"] in (
                    "g1g2", "g2", "g2_farcons"):
                assert c["g1_readback_err"] <= 1e-8, (c["label"], c["g1_readback_err"])
            assert c["unit"].min() >= -0.5 - TONE_BOUND_TOL and c["unit"].max() <= 0.5 + TONE_BOUND_TOL, (
                c["label"], c["unit"].min(), c["unit"].max())

    t_start = time.time()
    per_frame = score_conditions(scene, info, frames, args, out, conds, eval_seeds)
    summary_rows = build_summary(per_frame)
    seed_summary_rows = build_seed_summary(per_frame, eval_seeds)
    seed0_summary = (summary_for_seed(seed_summary_rows, eval_seeds[0])
                     if args.step == "step0" else [])
    condition_summaries = build_condition_summaries(per_frame, summary_rows)
    cond_meta = {c["label"]: c for c in conds}
    add_specificity(condition_summaries, cond_meta)
    write_outputs(out, per_frame, summary_rows, seed_summary_rows, conds, condition_summaries,
                  eval_seeds)

    header = [
        f"stage1_step={args.step}",
        f"git={git_rev()}",
        f"anchor_path={anchor_path}",
        f"anchor_sha256={anchor_sha}",
        f"anchor_g0_block_constant_err={anchor_err:.3e}",
        f"z_ref={z_ref:.4f} m",
        f"frames=[{frames[0]},{frames[-1]}] n={len(frames)}",
        f"area_samples={args.area_samples}",
        f"eval_seeds={list(eval_seeds)} per_frame=mean_over_seeds_CRN",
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
        b0_ok, b0_lines = parity_check(out, seed0_summary, B0_PARITY_CHECKS, "PARITY")
        d0_ok, d0_lines = parity_check(out, summary_rows, D0_MEAN_CHECKS, "D0_SANITY")
        bridge_ok, bridge_lines = bridge_check(summary_rows)
        ref_lines = d0_coverage_reference(summary_rows)
        pilot_lines = pilot_reference(summary_rows, seed_summary_rows, eval_seeds)
        parity_lines = b0_lines + d0_lines + bridge_lines + ref_lines + pilot_lines
        parity_ok = bool(b0_ok and d0_ok and bridge_ok)
        if not parity_ok:
            write_check(out, header, parity_lines, parity_ok, tech_lines, "PARITY: FAIL")
            print("!! Step 0 parity FAILED; see check.txt", flush=True)
            return 1
    else:
        parity_lines = [
            f"PARITY: not applicable to {args.step} (Step 0 parity gate is enforced by launcher)"
        ]

    if args.step in ("probe_a", "probe_b_g2", "probe_b_confirm", "probe_b_amend", "probe_c"):
        pos = [r for r in condition_summaries if r["positive_raw"]]
        spec = [r for r in condition_summaries if r.get("specific_positive") == 1]
        analysis_lines = [
            f"positive_raw_conditions={len(pos)}: " + ", ".join(r["condition"] for r in pos),
            f"specific_positive_conditions={len(spec)}: " + ", ".join(r["condition"] for r in spec),
            "NOTE: positive_raw is a pre-registered screen helper, not a Stage 1 conclusion; "
            "read per-frame/mid/far metrics and the random-control pairing before deciding.",
        ]
        if args.step == "probe_b_confirm":
            by_label = {r["condition"]: r for r in condition_summaries}
            for label in PROBE_B_CONFIRM_PRIMARY_LABELS:
                r = by_label[label]
                analysis_lines.append(
                    f"PRIMARY {label}: positive_raw={r['positive_raw']} "
                    f"specific_positive={r.get('specific_positive', '')} "
                    f"far_clean={r['far_clean']} mid_gain_ok={r['mid_gain_ok']} "
                    f"overall_ok={r['overall_ok']} mid_mean_gain={r['mid_mean_gain']:+.4f} "
                    f"max_failing_mid_gain={r['max_failing_mid_gain']:+.4f}"
                )
        if args.step == "probe_b_amend":
            by_label = {r["condition"]: r for r in condition_summaries}
            for label in (*PROBE_B_AMEND_ORGANIZATION_LABELS, PROBE_B_AMEND_CONTROL_LABEL,
                          PROBE_B_AMEND_REFERENCE_LABEL):
                r = by_label[label]
                analysis_lines.append(
                    f"WINDOW {label}: far_preserved={r['far_preserved']} "
                    f"far_mean_delta={r['far_mean_delta']:+.4f} "
                    f"far_min_delta={r['far_min_delta']:+.4f} "
                    f"far_margin_floor={r['far_margin_floor']:.4f} "
                    f"mid_mean_ok={r['mid_mean_ok']} overall_ok={r['overall_ok']} "
                    f"window={r['far_preserved_window']} "
                    f"mid_gain={r['mid_mean_gain']:+.4f} "
                    f"max_fail_gain={r['max_failing_mid_gain']:+.4f} "
                    f"mid_gain_ok={r['mid_gain_ok']} positive_raw={r['positive_raw']}"
                )
        if args.step == "probe_c":
            by_label = {r["condition"]: r for r in condition_summaries}
            for label in PROBE_C_LABELS:
                r = by_label[label]
                meta = cond_meta[label]
                analysis_lines.append(
                    f"PROBEC {label}: group={r.get('group', meta.get('group', ''))} "
                    f"far_preserved={r['far_preserved']} "
                    f"far_mean_delta={r['far_mean_delta']:+.4f} "
                    f"far_min_delta={r['far_min_delta']:+.4f} "
                    f"far_margin_floor={r['far_margin_floor']:.4f} "
                    f"mid_mean_ok={r['mid_mean_ok']} overall_ok={r['overall_ok']} "
                    f"window={r['far_preserved_window']} "
                    f"mid_gain={r['mid_mean_gain']:+.4f} "
                    f"max_fail_gain={r['max_failing_mid_gain']:+.4f} "
                    f"mid_gain_ok={r['mid_gain_ok']} positive_raw={r['positive_raw']} "
                    f"parent={meta.get('parent_preservation', '')} "
                    f"bridge={meta.get('bridge_reference', '')}"
                )
            inh = by_label[PROBE_C_INHERIT_FULL1_LABEL]
            for label in PROBE_C_ATTRIBUTION_LABELS[1:]:
                r = by_label[label]
                analysis_lines.append(
                    f"CONTRAST {label} vs {PROBE_C_INHERIT_FULL1_LABEL}: "
                    f"window={r['far_preserved_window']} (inherit={inh['far_preserved_window']}) "
                    f"far_preserved={r['far_preserved']} (inherit={inh['far_preserved']}) "
                    f"mid_gain={r['mid_mean_gain']:+.4f} (inherit={inh['mid_mean_gain']:+.4f}) "
                    f"far_min_delta={r['far_min_delta']:+.4f} "
                    f"overall_ok={r['overall_ok']} (inherit={inh['overall_ok']})"
                )
            for label in PROBE_C_CONSTRAINT_LABELS:
                carrier = PROBE_C_CONSTRAINT_CARRIERS[label]
                r = by_label[label]
                c = by_label[carrier]
                analysis_lines.append(
                    f"CONSTRAINT {label} vs {carrier}: "
                    f"window={r['far_preserved_window']} (carrier={c['far_preserved_window']}) "
                    f"far_preserved={r['far_preserved']} (carrier={c['far_preserved']}) "
                    f"mid_gain={r['mid_mean_gain']:+.4f} (carrier={c['mid_mean_gain']:+.4f}) "
                    f"max_fail_gain={r['max_failing_mid_gain']:+.4f} "
                    f"(carrier={c['max_failing_mid_gain']:+.4f}) "
                    f"far_min_delta={r['far_min_delta']:+.4f} "
                    f"retention_pre={cond_meta[label].get('far_tol_detail_retention_pre', float('nan')):.3f} "
                    f"retention_post={cond_meta[label].get('far_tol_detail_retention_post', float('nan')):.3f} "
                    f"farrms_pre={cond_meta[label].get('far_tol_pre_rms_ratio', float('nan')):.3f} "
                    f"farrms_post={cond_meta[label].get('far_tol_post_rms_ratio', float('nan')):.3f}"
                )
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
    analysis_lines.extend(seed_spread_lines(condition_summaries, seed_summary_rows))
    write_check(out, header, parity_lines, parity_ok, tech_lines + [""] + analysis_lines,
                ("PARITY: PASS" if parity_ok else "PARITY: FAIL")
                if args.step == "step0" else "TECHNICAL: PASS")

    manifest_conditions = []
    for c in conds:
        manifest_conditions.append({
            "label": c["label"], "group": c["group"], "source": c["source"], "level": c["level"],
            "scale": c["scale"], "unit_hw": list(c["unit_hw"]), "tiles": list(c["tiles"]),
            "unit_w_px": c["unit_w_px"], "unit_sha256": c.get("unit_sha256"),
            "parent_preservation": c.get("parent_preservation", "exact"),
            "bridge_reference": c.get("bridge_reference"),
            "constraint_reference": c.get("constraint_reference"),
            "far_tol_target_ratio": c.get("far_tol_target_ratio"),
            "note": c.get("note", ""),
        })
    amend_design = None
    if args.step == "probe_b_amend":
        amend_design = dict(
            grain="g0_4x5_board_px",
            patterns=list(PROBE_B_AMEND_PATTERNS),
            organization_labels=list(PROBE_B_AMEND_ORGANIZATION_LABELS),
            control_label=PROBE_B_AMEND_CONTROL_LABEL,
            reference_label=PROBE_B_AMEND_REFERENCE_LABEL,
            amplitude="pre_projection unit-RMS pattern x g2_ref_std (Probe B structured s=1.00 convention)",
            primary_readout="far_preserved_window",
            far_criteria="far_guard_pass & far_c03>=B0 & far_mean_delta>=-.005 & far_min>=far_margin_floor",
        )
    probe_c_design = None
    if args.step == "probe_c":
        probe_c_design = dict(
            base="fixed r250 anchor; base selection deferred to Stage 1.5",
            carriers=dict(PROBE_C_INHERIT_BRIDGES),
            attribution_labels=list(PROBE_C_ATTRIBUTION_LABELS),
            constraint_labels=list(PROBE_C_CONSTRAINT_LABELS),
            constraint_carriers=dict(PROBE_C_CONSTRAINT_CARRIERS),
            free_definition=(
                "B0 + full FULL1 source detail (G1+G2), no parent-mean preservation, "
                "tone-clipped only; post-clip pixel detail RMS matched to inherited FULL1 G2 s=.50"
            ),
            flat_definition=(
                "flat coarse envelope = B0 unit mean, plus exact inherited FULL1 G2 s=.50 detail; "
                "tone-clipped only where needed"
            ),
            random_definition=(
                "fixed-seed i.i.d. Gaussian free detail, no parent-mean preservation, matched "
                "post-clip pixel detail RMS"
            ),
            constraint_definition=(
                "minimum-change ridge projection in exact zero-G1/G0-mean subspace; "
                "actual-far observation RMS ratio <= target"
            ),
            far_operator=probe_c_op_summary,
            far_tolerance=float(PROBE_C_FAR_TOLERANCE),
            primary_readout="far_preserved_window",
            far_criteria="far_guard_pass & far_c03>=B0 & far_mean_delta>=-.005 & far_min>=far_margin_floor",
        )
    write_manifest(out, dict(
        stage1_step=args.step,
        settings_doc=SETTINGS_DOC[args.step],
        amend_design=amend_design,
        probe_c_design=probe_c_design,
        config=str(args.cfg),
        overrides=list(args.set),
        anchor=dict(path=str(anchor_path), sha256=anchor_sha, g0_block_constant_err=anchor_err),
        sources=source_meta,
        pilot=pilot_meta,
        z_ref=z_ref,
        frames=[int(frames[0]), int(frames[-1])],
        n_frames=len(frames),
        area_samples=args.area_samples,
        eval_seeds=list(eval_seeds),
        per_frame_aggregation=f"mean over EVAL_SEEDS={list(eval_seeds)} with common random "
                              "numbers; seed columns saved",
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
