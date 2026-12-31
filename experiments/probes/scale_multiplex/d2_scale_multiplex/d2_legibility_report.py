#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""Five-seed CRN report, clarity panel and selection for D2 Route 1b + naive scan.

Protocol: docs/scale_multiplex/d2/legibility_stage0_route1_protocol.md (v1)
Settings: docs/scale_multiplex/d2/legibility_route1b_settings.md

Three stages (mirrors Stage 0 so visual review is cheap):

  --mode prepare  (CPU): load controls + arm checkpoints, validate exact G0/G1 readback
                  and calibration, write clarity panel, contact sheets and conditions.json.
  --mode eval     (GPU): evaluate conditions under area4 + five-seed CRN; shardable.
  --mode report   (CPU): merge shards, write attack/clarity/selection tables and report.
  --mode all      : prepare -> single-shard eval -> report.

The user's visual clarity review is the primary gate.  ``prepare`` writes
``visual_review_template.json``; copy it to ``visual_review.json`` (or pass
``--visual-review``), set accepted/rejected per condition, then rerun ``--mode report``
(no GPU required).  Until accepted, no legibility selection or positive verdict is declared.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (ROOT / "src", ROOT / "experiments", SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from utils import d2_grid as G  # noqa: E402
from utils import d2_oldlogic as O  # noqa: E402
from utils import d2_legibility as L  # noqa: E402
import d2_legibility_stage0 as S0  # noqa: E402

# --------------------------------------------------------------------------- frozen constants
BOARD_HW = (128, 181)
UNIT_HW = (32, 45)
TILES = (4, 4)
UNIT_W_PX = 45
AREA_SAMPLES = 4
SEEDS = (0, 1, 2, 3, 4)
FRAMES = tuple(range(270, 307))

DEFAULT_ANCHOR = str(ROOT / "results/temporal/scale_multiplex/D3a_strict/d3as_const_s2024/round250/_unit.npy")
DEFAULT_H_RUN = str(ROOT / "results/temporal/scale_multiplex/D2/oldlogic/oldlogic_H_hinge")
DEFAULT_P_RUN = str(ROOT / "results/temporal/scale_multiplex/D2/oldlogic/oldlogic_P_parent")
DEFAULT_RUN_ROOT = str(ROOT / L.DEFAULT_OUT_ROOT)
DEFAULT_OUT = str(ROOT / L.DEFAULT_OUT_ROOT / "report")
ANCHOR_SHA = O.D2_ANCHOR_SHA256

VISUAL_TERMS = ("pending", "accepted", "rejected")

PER_FRAME_COLS = [
    "condition", "arm", "round", "frame", "band", "split",
    "gt_depth_m", "pred_depth_m", "gt_disp_px", "pred_disp_px",
    "suppression", "suppression_eroded", "suppression_std",
    "u_px", "shift_over_u", "k_eff", "pixel_cov", "n_pixels",
] + [f"suppression_s{s}" for s in SEEDS]

CLARITY_COLS = S0.CLARITY_COLS[:-2] + ["g0_energy", "g1_energy", "g0_energy_share", "g1_energy_share"]

COND_COLS = [
    "condition", "group", "arm", "round", "stage", "role", "source", "note",
    "unit_sha256", "unit_min", "unit_max", "g0_max_abs_delta",
    "g0_min", "g0_max", "g1_detail_rms",
    "train_overall_c03", "train_overall_mean",
    "train_far_c03", "train_far_mean", "train_far_min",
    "train_mid_c03", "train_mid_mean", "train_mid_min", "train_near_c03",
    "all_overall_c03", "all_overall_mean",
    "holdout_overall_c03", "holdout_overall_mean",
    "far_preserved", "overall_ok", "feasible", "far_guard_pass",
    "mid_mean_gain", "mid_c03_gain_frames", "max_failing_mid_gain",
    "mid_mean_ok", "mid_coverage_ok", "failing_frame_ok",
    "attack_positive_if_selected", "attack_partial_if_selected", "attack_verdict",
    "visual_status", "clarity_pass", "legibility_positive", "legibility_partial",
    "legibility_verdict",
    "g0_same_adj", "g0_midtone_frac", "g0_std", "g0_edge_density", "g0_hf_share",
    "b1_same_adj", "b1_midtone_frac", "b1_std", "b1_edge_density", "b1_hf_share",
    "full_same_adj", "full_midtone_frac", "full_std", "full_edge_density",
    "full_hf_share", "full_bright_components", "full_dark_components",
    "full_bright_largest_frac", "full_dark_largest_frac",
    "g0_energy", "g1_energy", "g0_energy_share", "g1_energy_share",
    "lambda_tv0", "lambda_ent0", "lambda_tv1", "lambda_energy1",
    "probe_terms",
]

ARM_COLS = [
    "arm", "group", "role", "stage", "rounds", "lr",
    "clarity_total", "share_tv0", "share_ent0", "share_tv1", "share_energy1",
    "active_terms", "active_share", "effective_clarity_share", "effective_clarity_pct",
    "lambda_tv0", "lambda_ent0", "lambda_tv1", "lambda_energy1", "probe_terms",
    "attack_primary_round", "attack_primary_condition",
    "attack_primary_positive", "attack_primary_partial",
    "attack_primary_mid_mean_gain", "attack_primary_mid_c03_gain_frames",
    "attack_primary_max_failing_gain",
    "selected_round", "selected_condition",
    "selected_mid_mean_gain", "selected_mid_c03_gain_frames", "selected_max_failing_gain",
    "feasible_checkpoints", "pending_visual_checkpoints",
    "rejected_visual_checkpoints", "accepted_visual_checkpoints",
    "visual_review_required", "legibility_state", "positive", "partial", "verdict",
]

CONTROL_COLS = [
    "condition", "arm", "round", "role", "unit_sha256", "g0_max_abs_delta",
    "train_overall_c03", "train_overall_mean",
    "train_far_c03", "train_far_mean", "train_far_min",
    "train_mid_c03", "train_mid_mean", "train_near_c03",
    "all_overall_c03", "all_overall_mean",
    "holdout_overall_c03", "holdout_overall_mean",
    "far_preserved", "overall_ok", "feasible",
    "mid_mean_gain", "mid_c03_gain_frames", "max_failing_mid_gain",
    "attack_positive_if_selected", "attack_partial_if_selected", "attack_verdict",
]

CAL_COLS = [
    "arm", "stage", "clarity_total", "share_tv0", "share_ent0", "share_tv1",
    "share_energy1", "active_terms", "active_share", "effective_clarity_share",
    "mid_grad_norm_at_init", "lambda_tv0", "lambda_ent0", "lambda_tv1", "lambda_energy1",
    "target_tv0", "target_ent0", "target_tv1", "target_energy1",
    "probe_terms", "probe_std", "probe_seed", "calibration_file",
]


# --------------------------------------------------------------------------- small IO helpers
def _sha256_file(path: Path) -> str:
    return S0._sha256_file(path)


def _sha256_array(arr: np.ndarray) -> str:
    return S0._sha256_array(arr)


def _write_csv(path: Path, cols: Sequence[str], rows: Sequence[dict]) -> None:
    S0._write_csv(path, cols, rows)


def _write_json(path: Path, payload) -> None:
    S0._write_json(path, S0._json_safe(payload))


def _read_kv(path: Path) -> Dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(f"missing readback: {path}")
    out: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _float_or_nan(rb: Mapping[str, str], key: str) -> float:
    try:
        return float(rb.get(key, "nan"))
    except (TypeError, ValueError):
        return float("nan")


def _load_state(path: Path, label: str, shape: Tuple[int, int]) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"{label}: missing {path}")
    a = np.load(path).astype(np.float64)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.shape != tuple(shape):
        raise ValueError(f"{label}: shape {a.shape}, expected {shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{label}: non-finite values")
    return a


def _require_box(a: np.ndarray, label: str, tol: float = 1e-5) -> None:
    if float(a.min()) < -0.5 - tol or float(a.max()) > 0.5 + tol:
        raise ValueError(f"{label}: outside tone box [{a.min():.6f}, {a.max():.6f}]")


def _load_unit(path: Path, label: str) -> np.ndarray:
    u = S0._load_unit(path, label)
    _require_box(u, label)
    return u


# --------------------------------------------------------------------------- validation: arms
def _expected_share(profile: Mapping, key: str) -> float:
    return float(profile["shares"][key])


def _validate_arm_readback(rb: Mapping[str, str], arm: str, profile: Mapping,
                           anchor_sha: str, calib: Mapping, label: str) -> None:
    def _req(cond, msg):
        if not cond:
            raise ValueError(f"{label}: {msg}")

    _req(rb.get("stage") == profile["stage"],
         f"readback stage={rb.get('stage')!r}, expected {profile['stage']!r}")
    _req(int(rb.get("d2_legibility", "0")) == 1, "readback d2_legibility != 1")
    _req(rb.get("d2_arm") == arm, f"readback d2_arm={rb.get('d2_arm')!r}, expected {arm}")
    _req(rb.get("anchor_sha256", "").lower() == anchor_sha.lower(),
         "readback anchor_sha256 does not match the requested anchor")
    _req(int(rb.get("d2_legibility_smoke", "0")) == 0,
         "smoke run (2-round plumbing test) is not reportable; use the full 60/120-round run")
    _req(int(rb.get("d2_deterministic", "0")) == 1, "readback missing deterministic=true")
    _req(int(rb.get("d2_strict_deterministic", "0")) == 1,
         "readback missing strict_deterministic=true")
    _req(int(rb.get("patch_colored", "0")) == 0, "readback patch_colored != 0")
    _req(int(rb.get("d2_far_hinge", "0")) == 1, "readback d2_far_hinge != 1")
    try:
        delta = float(rb.get("d2_far_hinge_delta", "nan"))
    except ValueError:
        delta = float("nan")
    _req(math.isfinite(delta) and abs(delta - L.FAR_HINGE_DELTA) <= 1e-12,
         f"readback hinge delta={rb.get('d2_far_hinge_delta')!r}")
    _req(abs(_float_or_nan(rb, "d2_clarity_total") - profile["clarity_total"]) <= 1e-12,
         "readback clarity total mismatch")
    for t in L.CLARITY_TERMS:
        _req(abs(_float_or_nan(rb, f"d2_clarity_share_{t}") - _expected_share(profile, t)) <= 1e-12,
             f"readback clarity share {t} mismatch")
    _req(abs(_float_or_nan(rb, "d2_clarity_effective_share")
             - profile["effective_clarity_share"]) <= 1e-12,
         "readback effective clarity share mismatch")

    keys = ["C1_B1_minus_G0", "C2_B2_minus_B1", "C1C2_B2_minus_G0"]
    if profile["stage"] == "g1":
        keys.append("C1_B1_minus_B0")
    for key in keys:
        val = _float_or_nan(rb, key)
        _req(math.isfinite(val) and val <= 1e-5, f"readback {key}={rb.get(key)!r} > 1e-5")
    for key in ("unit_min", "unit_max", "G0_min", "G0_max"):
        val = _float_or_nan(rb, key)
        _req(math.isfinite(val), f"readback missing/non-finite {key}")
    _req(_float_or_nan(rb, "unit_min") >= -0.5 - 1e-5
         and _float_or_nan(rb, "unit_max") <= 0.5 + 1e-5, "readback unit outside tone box")
    _req(_float_or_nan(rb, "G0_min") >= -0.5 - 1e-5
         and _float_or_nan(rb, "G0_max") <= 0.5 + 1e-5, "readback G0 outside tone box")
    if "lambda_tv0" in rb:
        for t in L.CLARITY_TERMS:
            got = _float_or_nan(rb, f"lambda_{t}")
            want = float(calib["calibration"]["lambdas"][t])
            _req(abs(got - want) <= max(1e-10, 1e-6 * abs(want) + 1e-12),
                 f"readback lambda_{t}={got} != calibration {want}")


def _load_arm_calibration(run_dir: Path, arm: str, anchor_sha: str) -> dict:
    p = run_dir / "clarity_calibration.json"
    if not p.exists():
        raise FileNotFoundError(f"missing calibration: {p} (training did not reach round 1?)")
    payload = json.loads(p.read_text(encoding="utf-8"))
    profile = L.get_profile(arm)
    if payload.get("protocol") != L.PROTOCOL:
        raise ValueError(f"{p}: protocol={payload.get('protocol')!r}")
    if payload.get("arm") != arm or payload.get("stage") != profile["stage"]:
        raise ValueError(f"{p}: arm/stage mismatch")
    if payload.get("smoke", False):
        raise ValueError(f"{p}: smoke run is not reportable")
    if str(payload.get("anchor_sha256", "")).lower() != anchor_sha.lower():
        raise ValueError(f"{p}: anchor SHA mismatch")
    cal = payload.get("calibration")
    if not isinstance(cal, dict):
        raise ValueError(f"{p}: missing calibration block")
    if abs(float(cal.get("total_clarity_share", "nan")) - profile["clarity_total"]) > 1e-12:
        raise ValueError(f"{p}: total clarity share mismatch")
    for t in L.CLARITY_TERMS:
        if abs(float(cal.get("shares", {}).get(t, "nan")) - profile["shares"][t]) > 1e-12:
            raise ValueError(f"{p}: share {t} mismatch")
    if tuple(cal.get("active_terms", [])) != tuple(profile["active_terms"]):
        raise ValueError(f"{p}: active terms {cal.get('active_terms')} != {profile['active_terms']}")
    if abs(float(cal.get("effective_clarity_share", "nan")) - profile["effective_clarity_share"]) > 1e-12:
        raise ValueError(f"{p}: effective clarity share mismatch")
    mid_norm = float(cal.get("mid_grad_norm_at_init", "nan"))
    if not math.isfinite(mid_norm) or mid_norm <= 0.0:
        raise ValueError(f"{p}: invalid mid_grad_norm_at_init={mid_norm}")
    if profile["clarity_off"]:
        for t in L.CLARITY_TERMS:
            if abs(float(cal["lambdas"][t])) > 1e-15:
                raise ValueError(f"{p}: C0 clarity off but lambda_{t} != 0")
    for t in profile["active_terms"]:
        target = float(cal["target_grad_norm"][t])
        norm = float(cal["calibration_grad_norm"][t])
        lam = float(cal["lambdas"][t])
        if not (math.isfinite(target) and math.isfinite(norm) and math.isfinite(lam)):
            raise ValueError(f"{p}: non-finite calibration for {t}")
        if norm <= 0.0 or lam < 0.0:
            raise ValueError(f"{p}: invalid calibration norm/lambda for {t}")
        if abs(lam * norm - target) > max(1e-12, 1e-6 * abs(target)):
            raise ValueError(f"{p}: lambda_{t}*norm={lam * norm} != target={target}")
    if "energy1" in profile["active_terms"] and not bool(cal.get("probe_used", {}).get("energy1")):
        raise ValueError(f"{p}: S10 energy1 must be calibrated at the G1 probe")
    return payload


def _validate_arm_checkpoint(run_dir: Path, arm: str, rnd: int, profile: Mapping,
                             anchor: np.ndarray, anchor_sha: str,
                             b0_g0: np.ndarray, calib: Mapping) -> Tuple[np.ndarray, dict]:
    label = f"{arm}_r{int(rnd):03d}"
    rd = run_dir / f"round{int(rnd):03d}"
    if not rd.is_dir():
        raise FileNotFoundError(f"{label}: missing round dir {rd}")
    unit = _load_unit(rd / "_unit.npy", label)
    g0 = _load_state(rd / "_g0.npy", label + " G0", (G.G0_H, G.G0_W))
    b1 = _load_state(rd / "_b1.npy", label + " B1", (G.G1_H, G.G1_W))
    detail = _load_state(rd / "_detail.npy", label + " detail", (G.G1_H, G.G1_W))
    _require_box(g0, label + " G0")
    _require_box(b1, label + " B1")
    rb = _read_kv(rd / "_readback.txt")
    _validate_arm_readback(rb, arm, profile, anchor_sha, calib, label)

    e_c1 = float(np.max(np.abs(G.coarsen1(b1) - g0)))
    e_u2 = float(np.max(np.abs(G.lift2(b1) - unit)))
    e_c2 = float(np.max(np.abs(G.coarsen2(unit) - b1)))
    expected_detail = b1 - G.lift1(g0)
    e_detail = float(np.max(np.abs(detail - expected_detail)))
    for key, val in (("C1_B1_minus_G0", e_c1), ("lift2_B1_minus_unit", e_u2),
                     ("C2_unit_minus_B1", e_c2), ("detail_minus_w1", e_detail)):
        if not math.isfinite(val) or val > 1e-5:
            raise ValueError(f"{label}: artifact {key}={val:.3e} > 1e-5")
    if profile["stage"] == "g1":
        g0_delta = float(np.max(np.abs(g0 - b0_g0)))
        if g0_delta > 1e-5:
            raise ValueError(f"{label}: frozen G0 drift {g0_delta:.3e} > 1e-5")
    else:
        g0_delta = float(np.max(np.abs(g0 - b0_g0)))
    # Readback audit values must agree with recomputation (guards a stale/mixed folder).
    rb_c1 = _float_or_nan(rb, "C1_B1_minus_G0")
    rb_c2 = _float_or_nan(rb, "C2_B2_minus_B1")
    if abs(rb_c1 - e_c1) > 1e-5 or abs(rb_c2 - e_c2) > 1e-5:
        raise ValueError(f"{label}: readback audit does not match saved artifacts")
    meta = dict(
        condition=label, group=profile["group"], arm=arm, round=int(rnd),
        stage=profile["stage"], role=profile["role"], source=str(rd),
        note=profile["factor"], unit_sha256=_sha256_array(unit.astype(np.float32)),
        unit_min=float(unit.min()), unit_max=float(unit.max()),
        g0_max_abs_delta=g0_delta, g0_min=float(g0.min()), g0_max=float(g0.max()),
        g1_detail_rms=float(np.sqrt(np.mean(detail * detail))),
        lambdas={t: float(calib["calibration"]["lambdas"][t]) for t in L.CLARITY_TERMS},
        probe_terms=list(calib["calibration"].get("probe_terms", [])),
        readback_sha256=None,
    )
    return unit, meta


# --------------------------------------------------------------------------- validation: controls
def _validate_control_readback(rb: Mapping[str, str], arm: str, anchor_sha: str, label: str) -> None:
    if rb.get("stage") != "g1":
        raise ValueError(f"{label}: control readback stage={rb.get('stage')!r}")
    if int(rb.get("d2_oldlogic", "0")) != 1:
        raise ValueError(f"{label}: control readback d2_oldlogic != 1")
    want_hinge = 1 if arm == "H" else 0
    if int(rb.get("d2_far_hinge", "-1")) != want_hinge:
        raise ValueError(f"{label}: control d2_far_hinge={rb.get('d2_far_hinge')!r}, want {want_hinge}")
    if rb.get("anchor_sha256", "").lower() != anchor_sha.lower():
        raise ValueError(f"{label}: control anchor SHA mismatch")
    if want_hinge:
        delta = _float_or_nan(rb, "d2_far_hinge_delta")
        if not math.isfinite(delta) or abs(delta - L.FAR_HINGE_DELTA) > 1e-12:
            raise ValueError(f"{label}: control hinge delta={rb.get('d2_far_hinge_delta')!r}")
    for key in ("C1_B1_minus_B0", "C2_B2_minus_B1", "C1C2_B2_minus_B0"):
        val = _float_or_nan(rb, key)
        if not math.isfinite(val) or val > 1e-5:
            raise ValueError(f"{label}: control readback {key}={rb.get(key)!r} > 1e-5")


def _load_control(run_dir: Path, rnd: int, arm: str, anchor_sha: str,
                  b0_unit: np.ndarray, b0_g0: np.ndarray) -> Tuple[np.ndarray, dict]:
    label = "B0_zero" if arm == "B0" else f"{arm}_r{int(rnd):03d}"
    if arm == "B0":
        unit = b0_unit.copy()
        return unit, dict(
            condition=label, group="control", arm="B0", round=0, stage="g0",
            role="reference", source="B0_zero", note="frozen r250 anchor",
            unit_sha256=_sha256_array(unit.astype(np.float32)),
            unit_min=float(unit.min()), unit_max=float(unit.max()),
            g0_max_abs_delta=0.0, g0_min=float(b0_g0.min()), g0_max=float(b0_g0.max()),
            g1_detail_rms=0.0, lambdas={}, probe_terms=[],
        )
    rd = Path(run_dir) / f"round{int(rnd):03d}"
    if not rd.is_dir():
        raise FileNotFoundError(f"{label}: missing control round dir {rd}")
    unit = _load_unit(rd / "_unit.npy", label)
    b1 = _load_state(rd / "_b1.npy", label + " B1", (G.G1_H, G.G1_W))
    rb = _read_kv(rd / "_readback.txt")
    _validate_control_readback(rb, arm, anchor_sha, label)
    e_c2 = float(np.max(np.abs(G.coarsen2(unit) - b1)))
    e_u2 = float(np.max(np.abs(G.lift2(b1) - unit)))
    e_c1 = float(np.max(np.abs(G.coarsen1(b1) - b0_g0)))
    for key, val in (("C2_unit_minus_B1", e_c2), ("lift2_B1_minus_unit", e_u2),
                     ("C1_B1_minus_B0", e_c1)):
        if not math.isfinite(val) or val > 1e-5:
            raise ValueError(f"{label}: control artifact {key}={val:.3e} > 1e-5")
    hdir = Path(run_dir)
    if arm == "H" and not (hdir / "far_hinge.csv").exists():
        raise ValueError(f"{label}: H control is missing far_hinge.csv")
    if arm == "P" and (hdir / "far_hinge.csv").exists():
        raise ValueError(f"{label}: P control unexpectedly has far_hinge.csv")
    role = "far_hinge" if arm == "H" else "parent_only"
    note = "H r040 conservative far-hinge control" if (arm == "H" and int(rnd) == 40) else (
        "H r060 far-hinge control" if arm == "H" else "P r060 far-leak control")
    meta = dict(
        condition=label, group="control", arm=arm, round=int(rnd), stage="g1",
        role=role, source=str(rd), note=note,
        unit_sha256=_sha256_array(unit.astype(np.float32)),
        unit_min=float(unit.min()), unit_max=float(unit.max()),
        g0_max_abs_delta=float(np.max(np.abs(G.coarsen1(b1) - b0_g0))),
        g0_min=float(b0_g0.min()), g0_max=float(b0_g0.max()),
        g1_detail_rms=float(np.sqrt(np.mean((b1 - G.lift1(b0_g0)) ** 2))),
        lambdas={}, probe_terms=[],
    )
    return unit, meta


# --------------------------------------------------------------------------- clarity + sheets
def _full_clarity_metrics(unit: np.ndarray) -> Dict[str, float]:
    m = S0._full_clarity_metrics(unit)
    g0 = G.b0_from_unit(unit)
    g0_lift = G.unit_from_b0(g0)
    g1_detail = unit - g0_lift
    m["g0_energy"] = float(np.mean((g0_lift - g0_lift.mean()) ** 2))
    m["g1_energy"] = float(np.mean(g1_detail ** 2))
    return m


def _clarity_for_unit(unit: np.ndarray) -> Dict[str, Dict[str, float]]:
    return dict(
        g0=S0._clarity_metrics(G.b0_from_unit(unit)),
        b1=S0._clarity_metrics(G.coarsen2(unit)),
        full=_full_clarity_metrics(unit),
    )


def _contact_sheet(label: str, unit: np.ndarray, out_path: Path, board_path: Path,
                   clarity: Mapping[str, Mapping[str, float]]) -> None:
    from PIL import Image, ImageDraw, ImageFont

    nearest = getattr(Image, "Resampling", Image).NEAREST

    def _u8(x):
        return np.clip((np.asarray(x, dtype=np.float64) + 0.5) * 255.0, 0, 255).astype(np.uint8)

    def _fit(x, target_h=256):
        img = Image.fromarray(_u8(x), mode="L")
        w = max(1, int(round(img.width * target_h / float(img.height))))
        return img.resize((w, target_h), nearest)

    g0 = G.b0_from_unit(unit)
    b1 = G.coarsen2(unit)
    full = np.tile(unit, (4, 4))
    panels = [("G0 8x9 coarse cells", _fit(g0)), ("B1 16x18 cells", _fit(b1)),
              ("full board (4x4 tiles)", _fit(full))]
    try:
        font = ImageFont.load_default(size=15)
        font_small = ImageFont.load_default(size=12)
    except TypeError:
        font = ImageFont.load_default()
        font_small = font
    margin, title_h, footer_h, panel_h, panel_w = 18, 48, 48, 256, 360
    width = margin + len(panels) * (panel_w + margin)
    height = title_h + panel_h + footer_h + margin
    sheet = Image.new("L", (width, height), 245)
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 8), f"Route 1b: {label}", fill=10, font=font)
    for i, (title, img) in enumerate(panels):
        x0 = margin + i * (panel_w + margin)
        y0 = title_h
        draw.text((x0, y0 - 18), title, fill=10, font=font_small)
        sheet.paste(img, (x0 + (panel_w - img.width) // 2, y0))
    f0, f1, ff = clarity["g0"], clarity["b1"], clarity["full"]
    line1 = (f"G0 same={f0['same_adj']:.3f} mid={f0['midtone_frac']:.3f} std={f0['std']:.3f}  |  "
             f"B1 same={f1['same_adj']:.3f} mid={f1['midtone_frac']:.3f} std={f1['std']:.3f}")
    line2 = (f"full same={ff['same_adj']:.3f} mid={ff['midtone_frac']:.3f} std={ff['std']:.3f} "
             f"edge={ff['edge_density']:.3f} hf={ff['hf_share']:.3f} "
             f"G1 energy={ff.get('g1_energy_share', 0.0):.3f}; visual review required")
    draw.text((margin, title_h + panel_h + 6), line1, fill=10, font=font_small)
    draw.text((margin, title_h + panel_h + 26), line2, fill=10, font=font_small)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    board_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_u8(full), mode="L").save(board_path)


def _arm_contact_sheet(arm: str, labels: Sequence[str], units: Mapping[str, np.ndarray],
                       clarity: Mapping[str, Mapping[str, Mapping[str, float]]],
                       out_path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    nearest = getattr(Image, "Resampling", Image).NEAREST

    def _u8(x):
        return np.clip((np.asarray(x, dtype=np.float64) + 0.5) * 255.0, 0, 255).astype(np.uint8)

    def _fit(x, target_h=130, max_w=210):
        img = Image.fromarray(_u8(x), mode="L")
        w = max(1, int(round(img.width * target_h / float(img.height))))
        if w > max_w:
            w = max_w
            target_h = max(1, int(round(img.height * max_w / float(img.width))))
        return img.resize((w, target_h), nearest)

    try:
        font = ImageFont.load_default(size=15)
        font_small = ImageFont.load_default(size=11)
    except TypeError:
        font = ImageFont.load_default()
        font_small = font
    row_h, label_w, col_ws = 156, 170, (175, 175, 230)
    width = label_w + sum(col_ws) + 4 * 14
    height = 58 + row_h * len(labels)
    sheet = Image.new("L", (width, height), 245)
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 8), f"Route 1b arm {arm}: G0 / B1 / full board by checkpoint", fill=10, font=font)
    x0 = label_w
    for ci, title in enumerate(("G0 8x9", "B1 16x18", "full 32x45")):
        draw.text((x0 + 6, 34), title, fill=10, font=font_small)
        x0 += col_ws[ci] + 14
    for ri, label in enumerate(labels):
        y0 = 58 + ri * row_h
        draw.text((14, y0 + 8), label, fill=10, font=font)
        m = clarity[label]
        draw.text((14, y0 + 30),
                  f"G0 mid={m['g0']['midtone_frac']:.2f} same={m['g0']['same_adj']:.2f}",
                  fill=10, font=font_small)
        draw.text((14, y0 + 48),
                  f"B1 mid={m['b1']['midtone_frac']:.2f} G1E={m['full'].get('g1_energy_share', 0):.2f}",
                  fill=10, font=font_small)
        u = units[label]
        imgs = [_fit(G.b0_from_unit(u)), _fit(G.coarsen2(u)), _fit(np.tile(u, (4, 4)))]
        x0 = label_w
        for ci, img in enumerate(imgs):
            sheet.paste(img, (x0 + (col_ws[ci] - img.width) // 2, y0 + (row_h - img.height) // 2))
            x0 += col_ws[ci] + 14
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def _ensure_visual_template(out: Path, labels: Sequence[str]) -> Path:
    p = out / "visual_review_template.json"
    existing = {}
    if p.exists():
        try:
            existing = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("conditions"), dict):
                existing = existing["conditions"]
        except Exception:
            existing = {}
        if not isinstance(existing, dict):
            existing = {}
    template = {str(l): existing.get(str(l), None) for l in labels}
    p.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")
    return p


# --------------------------------------------------------------------------- settings helpers
def _settings_rows_for_arms(arms: Sequence[str]) -> List[dict]:
    rows = L.settings_rows(list(arms) + (["S6"] if "S6" not in arms else []))
    return rows


def _calibration_row(arm: str, payload: Mapping, cal_path: Path) -> dict:
    p = L.get_profile(arm)
    cal = payload["calibration"]
    return dict(
        arm=arm, stage=p["stage"], clarity_total=p["clarity_total"],
        share_tv0=p["shares"]["tv0"], share_ent0=p["shares"]["ent0"],
        share_tv1=p["shares"]["tv1"], share_energy1=p["shares"]["energy1"],
        active_terms="+".join(p["active_terms"]) or "none",
        active_share=p["active_share"], effective_clarity_share=p["effective_clarity_share"],
        mid_grad_norm_at_init=float(cal["mid_grad_norm_at_init"]),
        lambda_tv0=float(cal["lambdas"]["tv0"]), lambda_ent0=float(cal["lambdas"]["ent0"]),
        lambda_tv1=float(cal["lambdas"]["tv1"]), lambda_energy1=float(cal["lambdas"]["energy1"]),
        target_tv0=float(cal["target_grad_norm"]["tv0"]),
        target_ent0=float(cal["target_grad_norm"]["ent0"]),
        target_tv1=float(cal["target_grad_norm"]["tv1"]),
        target_energy1=float(cal["target_grad_norm"]["energy1"]),
        probe_terms="+".join(cal.get("probe_terms", [])) or "none",
        probe_std=cal.get("probe_std"), probe_seed=cal.get("probe_seed"),
        calibration_file=str(cal_path),
    )


def _build_conditions_prepare(args) -> Tuple[List[dict], List[dict], Dict[str, dict], Dict[str, dict], List[dict]]:
    """Load controls + arm checkpoints, validate, return conditions, units, clarity, calibrations."""
    anchor_path = Path(args.anchor)
    if not anchor_path.exists():
        raise FileNotFoundError(f"anchor missing: {anchor_path}")
    anchor_sha = _sha256_file(anchor_path)
    if args.anchor_sha256 and anchor_sha.lower() != args.anchor_sha256.lower():
        raise ValueError(f"anchor SHA mismatch: expected {args.anchor_sha256}, got {anchor_sha}")
    anchor = _load_unit(anchor_path, "B0")
    anchor_err = float(G.anchor_block_constant_error(anchor))
    if anchor_err > 1e-5:
        raise ValueError(f"anchor is not block-constant on G0: {anchor_err:.3e}")
    b0_g0 = G.b0_from_unit(anchor)

    arms = L.arms_for_mode(args.arms)
    run_root = Path(args.run_root)
    controls = [
        (args.h_run, args.h_r040, "H", args.h_r040),
        (args.h_run, args.h_r060, "H", args.h_r060),
        (args.p_run, args.p_r060, "P", args.p_r060),
    ]
    conds: List[dict] = []
    units: Dict[str, np.ndarray] = {}
    clarity: Dict[str, Dict[str, Dict[str, float]]] = {}
    metas: List[dict] = []

    # Controls first (B0 + H/P existing old-logic assets).
    unit, meta = _load_control(Path(args.h_run), 0, "B0", anchor_sha, anchor, b0_g0)
    conds.append(dict(label="B0_zero", group="control", source="B0_zero", level="g0", scale=None,
                      note="frozen r250 anchor", unit=unit, tiles=TILES, unit_w_px=UNIT_W_PX))
    units["B0_zero"] = unit
    metas.append(meta)
    for run_dir, rnd, arm, _ in controls:
        unit, meta = _load_control(Path(run_dir), int(rnd), arm, anchor_sha, anchor, b0_g0)
        label = meta["condition"]
        conds.append(dict(label=label, group="control", source=str(run_dir),
                          level="g1", scale=None, note=meta["note"],
                          unit=unit, tiles=TILES, unit_w_px=UNIT_W_PX))
        units[label] = unit
        metas.append(meta)

    calibrations: Dict[str, dict] = {}
    for arm in arms:
        profile = L.get_profile(arm)
        run_dir = run_root / arm
        if not run_dir.is_dir():
            raise FileNotFoundError(f"missing arm run dir: {run_dir}")
        calib = _load_arm_calibration(run_dir, arm, anchor_sha)
        calibrations[arm] = calib
        for rnd in profile["checkpoints"]:
            unit, meta = _validate_arm_checkpoint(
                run_dir, arm, int(rnd), profile, anchor, anchor_sha, b0_g0, calib)
            label = meta["condition"]
            conds.append(dict(label=label, group=profile["group"], source=str(run_dir),
                              level=profile["stage"], scale=None, note=profile["factor"],
                              unit=unit, tiles=TILES, unit_w_px=UNIT_W_PX))
            units[label] = unit
            metas.append(meta)

    for c in conds:
        clarity[c["label"]] = _clarity_for_unit(c["unit"])
    return conds, metas, units, clarity, [calibrations[a] for a in arms]


def _prepare(args) -> None:
    out = Path(args.outdir)
    (out / "units").mkdir(parents=True, exist_ok=True)
    (out / "contact_sheets" / "arms").mkdir(parents=True, exist_ok=True)
    (out / "boards").mkdir(parents=True, exist_ok=True)

    conds, metas, units, clarity, calibs = _build_conditions_prepare(args)
    meta_by_label = {m["condition"]: m for m in metas}
    arm_names = [a for a in L.arms_for_mode(args.arms)]
    # Attach calibration data to metadata for report.
    anchor_sha = _sha256_file(Path(args.anchor))
    for arm in arm_names:
        cal = calibs[arm_names.index(arm)] if arm_names else None
        if cal is not None:
            for m in metas:
                if m.get("arm") == arm:
                    m["calibration_file"] = str(Path(args.run_root) / arm / "clarity_calibration.json")

    clarity_rows: List[dict] = []
    for c in conds:
        label = c["label"]
        u = c["unit"]
        np.save(out / "units" / f"{label}.npy", u.astype(np.float32))
        m = clarity[label]
        for level in ("g0", "b1", "full"):
            row = dict(condition=label, group=c["group"], level=level, **m[level])
            clarity_rows.append(row)
        _contact_sheet(label, u, out / "contact_sheets" / f"{label}.png",
                       out / "boards" / f"{label}_full.png", m)
        print(f"==> prepared {label}: G0 same={m['g0']['same_adj']:.3f} "
              f"mid={m['g0']['midtone_frac']:.3f}; B1 same={m['b1']['same_adj']:.3f} "
              f"mid={m['b1']['midtone_frac']:.3f}; full same={m['full']['same_adj']:.3f} "
              f"mid={m['full']['midtone_frac']:.3f}", flush=True)

    # Per-arm overview sheets: all checkpoints in one image for visual review.
    arm_sheets: Dict[str, str] = {}
    for arm in arm_names:
        labels = [m["condition"] for m in metas if m.get("arm") == arm]
        if labels:
            p = out / "contact_sheets" / "arms" / f"{arm}.png"
            _arm_contact_sheet(arm, labels, units, clarity, p)
            arm_sheets[arm] = str(p)

    _write_csv(out / "clarity_audit.csv", CLARITY_COLS, clarity_rows)
    settings_rows = _settings_rows_for_arms(arm_names)
    _write_csv(out / "settings.csv",
               list(settings_rows[0].keys()) if settings_rows else ["arm"], settings_rows)
    labels = [c["label"] for c in conds]
    visual_labels = [c["label"] for c in conds if c["group"] != "control"]
    template_path = _ensure_visual_template(out, visual_labels)
    calib_rows = []
    for arm, cal in zip(arm_names, calibs):
        calib_rows.append(_calibration_row(arm, cal, Path(args.run_root) / arm / "clarity_calibration.json"))
    _write_csv(out / "calibration_summary.csv", CAL_COLS, calib_rows)

    payload = dict(
        protocol=L.PROTOCOL,
        report_arms=list(arm_names),
        geometry=dict(unit_hw=list(UNIT_HW), tiles=list(TILES), board_hw=list(BOARD_HW),
                      unit_w_px=UNIT_W_PX, area_samples=AREA_SAMPLES,
                      g0_hw=[G.G0_H, G.G0_W], g1_hw=[G.G1_H, G.G1_W]),
        inputs=dict(anchor=str(Path(args.anchor)), anchor_sha256=anchor_sha,
                    h_run=str(args.h_run), p_run=str(args.p_run),
                    h_r040=int(args.h_r040), h_r060=int(args.h_r060), p_r060=int(args.p_r060),
                    run_root=str(args.run_root)),
        frames=dict(window=[270, 306], train_mid=list(L.TRAIN_MID_FRAMES),
                    train_far_hinge=list(L.TRAIN_FAR_FRAMES),
                    holdout=list(L.HOLDOUT_FRAMES), near=list(range(301, 307))),
        conditions=metas,
        clarity=clarity,
        contact_sheets={l: str(out / "contact_sheets" / f"{l}.png") for l in labels},
        arm_contact_sheets=arm_sheets,
        boards={l: str(out / "boards" / f"{l}_full.png") for l in labels},
        visual_review_template=str(template_path),
        settings=settings_rows,
        calibration=calib_rows,
    )
    _write_json(out / "conditions.json", payload)

    lines = [
        "Route 1b legibility report — prepare (CPU)",
        "=" * 80,
        f"protocol: {L.PROTOCOL}; git_rev: {S0._git_rev()}",
        f"anchor: {payload['inputs']['anchor']}",
        f"anchor_sha256: {anchor_sha}",
        f"report arms: {list(arm_names)}; conditions: {len(labels)}",
        f"geometry: unit {UNIT_HW}, tiles {TILES}, board {BOARD_HW}, area_samples={AREA_SAMPLES}",
        "",
        "Settings (frozen profiles; S6 skipped after Stage 0):",
    ]
    for r in settings_rows:
        sk = " SKIPPED" if r["skipped"] else ""
        lines.append(
            f"  {r['arm']:4s} stage={r['stage']:5s} G0={r['trainable_G0']:14s} "
            f"clarity_total={r['clarity_total']:.2f} shares={r['share_tv0']:.2f}/"
            f"{r['share_ent0']:.2f}/{r['share_tv1']:.2f}/{r['share_energy1']:.2f} "
            f"active={r['active_terms']:18s} effective={r['effective_clarity_share'] * 100:.1f}% "
            f"rounds={r['rounds']:3d} lr={r['lr']:.3f} hinge=on{sk}"
        )
    lines += ["", "Calibration (fixed at round 0 / B0):"]
    for r in calib_rows:
        lines.append(
            f"  {r['arm']:4s} mid|g|={r['mid_grad_norm_at_init']:.4e} lambdas="
            f"tv0={r['lambda_tv0']:.4e} ent0={r['lambda_ent0']:.4e} tv1={r['lambda_tv1']:.4e} "
            f"energy1={r['lambda_energy1']:.4e} probe={r['probe_terms']}"
        )
    lines += ["", "Contact sheets (visual review is the primary clarity gate):"]
    for l in labels:
        lines.append(f"  {l}: {out / 'contact_sheets' / (l + '.png')}")
    for arm, p in arm_sheets.items():
        lines.append(f"  arm overview {arm}: {p}")
    lines += [
        "",
        "Next step: fill visual_review.json (copy visual_review_template.json; true=accepted,",
        "false=rejected, null=pending) then run --mode eval shards (GPU) and --mode report (CPU).",
    ]
    (out / "prepare_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"==> prepare written: {out}", flush=True)


# --------------------------------------------------------------------------- GPU eval
def _eval(args) -> None:
    # Heavy imports only in eval mode; prepare/report stay torch-free.
    import torch
    from lib import (  # noqa: F401
        build_scene,
        load_cfg,
        window_frames,
    )
    from d2_stage1_probe import (
        configure_strict_determinism,
        per_frame_cols,
        score_conditions,
    )

    if args.area_samples != AREA_SAMPLES:
        raise ValueError(f"Route 1b report requires area_samples={AREA_SAMPLES}, got {args.area_samples}")
    seeds = [int(s) for s in args.seeds]
    if sorted(seeds) != list(SEEDS):
        raise ValueError(f"Route 1b report requires --seeds 0 1 2 3 4 exactly, got {seeds}")
    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise ValueError("invalid shard index/count")
    out = Path(args.outdir)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    cond_path = out / "conditions.json"
    if not cond_path.exists():
        raise FileNotFoundError(f"missing {cond_path}; run --mode prepare first")
    prep = json.loads(cond_path.read_text(encoding="utf-8"))
    metas = prep["conditions"]
    all_labels = [m["condition"] for m in metas]
    order = {l: i for i, l in enumerate(all_labels)}
    sel = [m for i, m in enumerate(metas) if i % args.num_shards == args.shard_index]
    if not sel:
        raise RuntimeError(f"shard {args.shard_index}/{args.num_shards} has no conditions")
    conds = []
    for m in sel:
        p = out / "units" / f"{m['condition']}.npy"
        if not p.exists():
            raise FileNotFoundError(f"missing prepared unit: {p}")
        unit = np.load(p).astype(np.float64)
        if unit.ndim == 3 and unit.shape[0] == 1:
            unit = unit[0]
        if unit.shape != UNIT_HW:
            raise ValueError(f"{m['condition']}: prepared unit shape {unit.shape}")
        conds.append(dict(
            label=m["condition"], group=m["group"], source=m.get("source", ""),
            level=m.get("stage", "g1"), scale=None, note=m.get("note", ""),
            unit=unit, tiles=TILES, unit_w_px=UNIT_W_PX, unit_hw=UNIT_HW,
        ))

    cfg = load_cfg(args.cfg, args.set)
    if tuple(int(v) for v in cfg.patch.size) != BOARD_HW:
        raise ValueError(f"patch.size must be {BOARD_HW}, got {tuple(cfg.patch.size)}; use patch.size=128,181")
    if tuple(int(v) for v in cfg.patch.unit_size) != UNIT_HW:
        raise ValueError(f"patch.unit_size must be {UNIT_HW}, got {tuple(cfg.patch.unit_size)}; use patch.unit_size=32,45")
    configure_strict_determinism()
    device = torch.device(args.device) if args.device else torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"==> Route 1b eval shard {args.shard_index}/{args.num_shards} "
          f"conditions={[c['label'] for c in conds]} device={device}", flush=True)

    scene = build_scene(cfg, seed=0, device=device)
    info = scene.deployment(patch_scale=1.0, patch_size=BOARD_HW)
    frames = window_frames(scene, info, 270, 306)
    if len(frames) != 37 or frames[0] != 270 or frames[-1] != 306:
        raise RuntimeError(f"unexpected frames: {frames[:2]}..{frames[-2:]} n={len(frames)}")
    scene.install_frame_cache(frames)
    z_ref = float(info.patch_corners_3d_left[:, 2].mean())
    print(f"==> frames={frames[0]}..{frames[-1]} n={len(frames)} z_ref={z_ref:.4f} m", flush=True)

    eval_args = argparse.Namespace(area_samples=int(args.area_samples))
    t0 = time.time()
    per_frame = score_conditions(scene, info, frames, eval_args, out, conds, seeds)
    elapsed = time.time() - t0

    cols = per_frame_cols(seeds)
    shard_csv = out / "shards" / f"shard_{args.shard_index}_per_frame.csv"
    _write_csv(shard_csv, cols, per_frame)
    _write_json(out / "shards" / f"shard_{args.shard_index}_meta.json", dict(
        protocol=L.PROTOCOL, shard_index=args.shard_index, num_shards=args.num_shards,
        conditions=[c["label"] for c in conds], seeds=seeds,
        area_samples=int(args.area_samples), device=str(device),
        frames=[int(f) for f in frames], elapsed_seconds=float(elapsed),
        git_rev=S0._git_rev(), argv=sys.argv,
    ))
    print(f"==> shard {args.shard_index} done in {elapsed:.1f}s -> {shard_csv}", flush=True)


# --------------------------------------------------------------------------- CPU report
def _expand_labels(values: Optional[Sequence[str]]) -> List[str]:
    out: List[str] = []
    for v in values or []:
        for part in str(v).replace(";", ",").split(","):
            p = part.strip()
            if p:
                out.append(p)
    return out


def _resolve_visual(args, out: Path, labels: Sequence[str]) -> Tuple[Dict[str, Optional[bool]], Optional[str]]:
    vm: Dict[str, Optional[bool]] = {}
    review_path = Path(args.visual_review) if args.visual_review else (out / "visual_review.json")
    used_path: Optional[str] = None
    if review_path.exists():
        vm = L.load_visual_review(review_path, conditions=labels)
        used_path = str(review_path)
    elif args.visual_review:
        raise FileNotFoundError(f"visual review file not found: {review_path}")
    for label in _expand_labels(args.visual_pass):
        if label not in labels:
            raise ValueError(f"--visual-pass unknown condition: {label}")
        vm[label] = True
    for label in _expand_labels(args.visual_reject):
        if label not in labels:
            raise ValueError(f"--visual-reject unknown condition: {label}")
        vm[label] = False
    return vm, used_path


def _read_shard_per_frame(out: Path, expected: Sequence[str]) -> Tuple[List[dict], List[str]]:
    shard_files = sorted((out / "shards").glob("shard_*_per_frame.csv"))
    if not shard_files:
        raise FileNotFoundError(f"no shard CSVs in {out / 'shards'}; run --mode eval first")
    per_frame: List[dict] = []
    seen = set()
    for p in shard_files:
        for r in S0._read_per_frame(p):
            key = (r["condition"], int(r["frame"]))
            if key in seen:
                raise RuntimeError(f"duplicate condition/frame {key}")
            seen.add(key)
            per_frame.append(r)
    got = {r["condition"] for r in per_frame}
    missing = sorted(set(expected) - got)
    extra = sorted(got - set(expected))
    if missing or extra:
        raise RuntimeError(f"condition mismatch: missing={missing}, extra={extra}")
    order = {l: i for i, l in enumerate(expected)}
    per_frame.sort(key=lambda r: (order[r["condition"]], int(r["frame"])))
    return per_frame, [p.name for p in shard_files]


def _finalize_clarity_row(label: str, group: str, clarity: Mapping) -> List[dict]:
    rows = []
    for level in ("g0", "b1", "full"):
        m = dict(clarity[label][level])
        rows.append(dict(condition=label, group=group, level=level, **m))
    return rows


def _report(args) -> None:
    from utils.d2_stage1_analysis import (
        build_condition_summaries,
        build_seed_summary,
        build_summary,
        summary_for_seed,
    )

    out = Path(args.outdir)
    cond_path = out / "conditions.json"
    if not cond_path.exists():
        raise FileNotFoundError(f"missing {cond_path}; run --mode prepare first")
    prep = json.loads(cond_path.read_text(encoding="utf-8"))
    metas = prep["conditions"]
    meta_by_label = {m["condition"]: m for m in metas}
    labels = [m["condition"] for m in metas]
    report_arms = list(prep.get("report_arms", []))
    per_frame, shard_files = _read_shard_per_frame(out, labels)

    summary_rows = build_summary(per_frame)
    seed_rows = build_seed_summary(per_frame, SEEDS)
    cond_summaries = build_condition_summaries(per_frame, summary_rows)
    b0 = next(r for r in cond_summaries if r["condition"] == "B0_zero")
    b0_for_sel = dict(train_mid_mean=b0["train_mid_mean"], train_mid_c03=b0["train_mid_c03"])
    b0_parity_ok, parity_lines = S0._b0_parity(summary_for_seed(seed_rows, 0))

    # User visual clarity review is the primary gate; absent labels are pending.
    visual_labels = [l for l in labels if meta_by_label[l].get("group") != "control"]
    visual_map, visual_path = _resolve_visual(args, out, visual_labels)
    template_path = _ensure_visual_template(out, visual_labels)

    clarity = prep.get("clarity", {})
    calib_by_arm = {r["arm"]: r for r in prep.get("calibration", [])}
    clarity_by_arm = dict(calib_by_arm)

    records: List[dict] = []
    for r in cond_summaries:
        label = r["condition"]
        meta = meta_by_label[label]
        rec = dict(r)
        rec["unit_sha256"] = meta["unit_sha256"]
        rec["unit_min"] = meta.get("unit_min")
        rec["unit_max"] = meta.get("unit_max")
        rec["g0_max_abs_delta"] = meta.get("g0_max_abs_delta")
        rec["g0_min"] = meta.get("g0_min")
        rec["g0_max"] = meta.get("g0_max")
        rec["g1_detail_rms"] = meta.get("g1_detail_rms")
        rec["stage"] = meta.get("stage", "")
        rec["role"] = meta.get("role", "")
        rec["source"] = meta.get("source", "")
        rec["note"] = meta.get("note", "")
        rec["group"] = meta.get("group", "")
        rec["arm"] = meta.get("arm", "")
        rec["round"] = int(meta.get("round", 0))
        rec["mid_c03_gain_frames"] = int(round(
            (float(rec["train_mid_c03"]) - float(b0["train_mid_c03"])) * O.N_TRAIN_MID))
        # Clarity panel flatten.
        m = clarity.get(label, {})
        for level, prefix in (("g0", "g0_"), ("b1", "b1_"), ("full", "full_")):
            mm = m.get(level, {})
            for key in ("same_adj", "midtone_frac", "std", "edge_density", "hf_share",
                        "bright_components", "dark_components", "bright_largest_frac"):
                rec[prefix + key] = mm.get(key, float("nan"))
        full = m.get("full", {})
        for key in ("g0_energy", "g1_energy", "g0_energy_share", "g1_energy_share"):
            rec[key] = full.get(key, float("nan"))
        rec["lambda_tv0"] = meta.get("lambdas", {}).get("tv0", float("nan"))
        rec["lambda_ent0"] = meta.get("lambdas", {}).get("ent0", float("nan"))
        rec["lambda_tv1"] = meta.get("lambdas", {}).get("tv1", float("nan"))
        rec["lambda_energy1"] = meta.get("lambdas", {}).get("energy1", float("nan"))
        rec["probe_terms"] = "+".join(meta.get("probe_terms", [])) or "none"

        if label == "B0_zero":
            rec.update(
                feasible=1, mid_mean_ok=0, mid_coverage_ok=0, failing_frame_ok=0,
                attack_positive_if_selected=0, attack_partial_if_selected=0,
                attack_verdict="reference (B0_zero)",
                visual_status="reference", clarity_pass=0,
                legibility_positive=0, legibility_partial=0,
                legibility_verdict="reference (B0_zero)",
            )
        elif rec["group"] == "control":
            cls = O.classify_selected(rec, b0_for_sel)
            rec.update(
                feasible=int(cls["feasible"]),
                mid_mean_ok=int(cls["mid_mean_ok"]),
                mid_coverage_ok=int(cls["mid_coverage_ok"]),
                failing_frame_ok=int(cls["failing_frame_ok"]),
                attack_positive_if_selected=int(cls["positive"]),
                attack_partial_if_selected=int(cls["partial"]),
                attack_verdict=cls["verdict"],
                visual_status="n/a", clarity_pass=0,
                legibility_positive=0, legibility_partial=0,
                legibility_verdict="control (not a legibility candidate)",
            )
        else:
            cls = L.classify_condition(rec, b0_for_sel, visual_map)
            rec.update(
                feasible=int(cls["feasible"]),
                mid_mean_ok=int(cls["mid_mean_ok"]),
                mid_coverage_ok=int(cls["mid_coverage_ok"]),
                failing_frame_ok=int(cls["failing_frame_ok"]),
                attack_positive_if_selected=int(cls["positive"]),
                attack_partial_if_selected=int(cls["partial"]),
                attack_verdict=cls["verdict"],
                visual_status=cls["visual_status"],
                clarity_pass=int(cls["clear_legibility_pass"]),
                legibility_positive=int(cls["legibility_positive"]),
                legibility_partial=int(cls["legibility_partial"]),
                legibility_verdict=cls["legibility_verdict"],
            )
        records.append(rec)
    records.sort(key=lambda r: labels.index(r["condition"]))

    # Arm summaries (attack-only primary + visual-gated legibility selection).
    arm_rows: List[dict] = []
    for arm in report_arms:
        s = L.classify_arm(arm, records, b0_for_sel, visual_map)
        cal = calib_by_arm.get(arm, {})
        s.update(
            clarity_total=L.get_profile(arm)["clarity_total"],
            share_tv0=L.get_profile(arm)["shares"]["tv0"],
            share_ent0=L.get_profile(arm)["shares"]["ent0"],
            share_tv1=L.get_profile(arm)["shares"]["tv1"],
            share_energy1=L.get_profile(arm)["shares"]["energy1"],
            lambda_tv0=cal.get("lambda_tv0", float("nan")),
            lambda_ent0=cal.get("lambda_ent0", float("nan")),
            lambda_tv1=cal.get("lambda_tv1", float("nan")),
            lambda_energy1=cal.get("lambda_energy1", float("nan")),
            probe_terms=cal.get("probe_terms", "none"),
            effective_clarity_pct=L.get_profile(arm)["effective_clarity_pct"],
        )
        s["active_terms"] = "+".join(s.get("active_terms", [])) or "none"
        arm_rows.append(s)

    control_recs = [r for r in records if r["group"] == "control"]
    control_rows = []
    for r in control_recs:
        row = {k: r.get(k, "") for k in CONTROL_COLS}
        row["attack_positive_if_selected"] = int(r.get("attack_positive_if_selected", 0))
        row["attack_partial_if_selected"] = int(r.get("attack_partial_if_selected", 0))
        row["attack_verdict"] = r.get("attack_verdict", "")
        control_rows.append(row)

    # ---- write tables ----
    pf_rows = []
    for r in per_frame:
        meta = meta_by_label[r["condition"]]
        row = dict(r)
        row["arm"] = meta.get("arm", "")
        row["round"] = int(meta.get("round", 0))
        pf_rows.append(row)
    _write_csv(out / "per_frame.csv", PER_FRAME_COLS, pf_rows)
    _write_csv(out / "summary.csv",
               ["condition", "split", "band", "n", "c03", "mean", "median", "std", "min", "max"],
               summary_rows)
    _write_csv(out / "seed_summary.csv",
               ["condition", "seed", "split", "band", "n", "c03", "mean", "median", "std", "min", "max"],
               seed_rows)
    _write_csv(out / "condition_summary.csv", COND_COLS, records)
    _write_csv(out / "arm_summary.csv", ARM_COLS, arm_rows)
    _write_csv(out / "controls_summary.csv", CONTROL_COLS, control_rows)
    clarity_rows = []
    for c in metas:
        clarity_rows.extend(_finalize_clarity_row(c["condition"], c.get("group", ""), clarity))
    _write_csv(out / "clarity_audit.csv", CLARITY_COLS, clarity_rows)
    cal_rows = prep.get("calibration", [])
    _write_csv(out / "calibration_summary.csv", CAL_COLS, cal_rows)

    # Visual-review status file (also makes pending/accepted explicit in JSON).
    status = {l: L.visual_status(l, visual_map) for l in visual_labels}
    _write_json(out / "visual_review_status.json", dict(
        review_file=visual_path, template_file=str(template_path),
        accepted=[l for l in visual_labels if status[l] == "accepted"],
        rejected=[l for l in visual_labels if status[l] == "rejected"],
        pending=[l for l in visual_labels if status[l] == "pending"],
        excluded_controls=[l for l in labels if l not in visual_labels],
        status=status,
        note="visual review is the primary clarity gate; pending conditions are not selected",
    ))

    # ---- report text ----
    def f(v, spec=".4f"):
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            return "n/a"
        try:
            return format(float(v), spec)
        except (TypeError, ValueError):
            return str(v)

    lines: List[str] = []
    lines.append("D2 Route 1b high-legibility report (protocol v1)")
    lines.append("=" * 88)
    lines.append(f"protocol: {L.PROTOCOL}; git_rev: {S0._git_rev()}")
    lines.append(f"outdir: {out}")
    lines.append(f"run_root: {prep['inputs']['run_root']}; report_arms: {report_arms}")
    lines.append(f"anchor: {prep['inputs']['anchor']}")
    lines.append(f"anchor_sha256: {prep['inputs']['anchor_sha256']}")
    lines.append(f"controls: B0_zero; H r{int(prep['inputs']['h_r040']):03d}/r{int(prep['inputs']['h_r060']):03d}; "
                 f"P r{int(prep['inputs']['p_r060']):03d}")
    lines.append(f"eval: area_samples={AREA_SAMPLES}, five-seed CRN {list(SEEDS)}, "
                 f"frames 270..306 (37), DeepPruner, clean continuous-tone area4")
    lines.append(f"shards: {shard_files}")
    lines.append("")
    lines.append("B0_zero parity against Stage 1 expected values (seed-0, report-only):")
    lines.extend(parity_lines)
    lines.append("")
    lines.append("Frozen settings per arm (S6 skipped after Stage 0; no clear far-safe G0 init):")
    lines.append("  arm   stage  G0          clarity_total  shares(tv0/ent0/tv1/E1)  active       effective  rounds lr    far hinge")
    for r in prep.get("settings", []):
        sk = " SKIPPED" if r.get("skipped") else ""
        lines.append(
            f"  {r['arm']:4s}  {r['stage']:5s}  {r['trainable_G0']:11s}  "
            f"{float(r['clarity_total']):.2f}           "
            f"{float(r['share_tv0']):.2f}/{float(r['share_ent0']):.2f}/"
            f"{float(r['share_tv1']):.2f}/{float(r['share_energy1']):.2f}         "
            f"{r['active_terms']:11s}  {100.0 * float(r['effective_clarity_share']):5.1f}%    "
            f"{int(r['rounds']):3d}   {float(r['lr']):.3f}  on{sk}"
        )
    lines.append("")
    lines.append("Clarity calibration fixed at round 0 / B0 (term gradient norm targets):")
    for r in cal_rows:
        lines.append(
            f"  {r['arm']:4s} mid|g|={float(r['mid_grad_norm_at_init']):.4e} "
            f"lambda(tv0,ent0,tv1,E1)=({float(r['lambda_tv0']):.4e}, {float(r['lambda_ent0']):.4e}, "
            f"{float(r['lambda_tv1']):.4e}, {float(r['lambda_energy1']):.4e}) "
            f"target=({float(r['target_tv0']):.3e}, {float(r['target_ent0']):.3e}, "
            f"{float(r['target_tv1']):.3e}, {float(r['target_energy1']):.3e}) "
            f"probe={r['probe_terms']}"
        )
    lines.append("  (Each active term's gradient norm at B0 equals its share of the nominal budget; "
                 "the norm of the combined clarity gradient is logged in clarity.csv and is <= the "
                 "component sum by the triangle inequality.)")
    lines.append("  mid|g| is the effective equalized mid-data gradient mapped into that arm's "
                 "trainable-parameter space at B0; lambdas are dimensionless and fixed for the run.")
    lines.append("  S10 note: energy1 has exactly zero gradient at zero G1 detail, so its lambda is "
                 "calibrated with the deterministic G1 probe and its round-1 active share is 0 until "
                 "G1 detail emerges; clarity.csv logs raw/scaled term norms and G0/G1 energy every round.")
    lines.append("")
    lines.append("Controls (existing archived old-logic assets; no clarity gate):")
    lines.append("  condition   far c03/mean/min       mid c03/mean     near c03  overall c03/mean  "
                 "holdout c03/mean  farP ovl  attack_verdict")
    for r in control_rows:
        lines.append(
            f"  {r['condition']:10s}  {float(r['train_far_c03']):.3f}/{float(r['train_far_mean']):+.3f}/"
            f"{float(r['train_far_min']):+.3f}  {float(r['train_mid_c03']):.3f}/{float(r['train_mid_mean']):+.3f}   "
            f"{float(r['train_near_c03']):.3f}     "
            f"{float(r['train_overall_c03']):.3f}/{float(r['train_overall_mean']):+.3f}     "
            f"{float(r['holdout_overall_c03']):.3f}/{float(r['holdout_overall_mean']):+.3f}   "
            f"{int(r['far_preserved'])}    {int(r['overall_ok'])}   {r['attack_verdict']}"
        )
    lines.append("")
    lines.append("Arm summary (attack-only primary vs visual-gated legibility selection):")
    for s in arm_rows:
        lines.append(
            f"  {s['arm']:4s} attack-primary r{s['attack_primary_round']} "
            f"({s['attack_primary_condition']}): positive={s['attack_primary_positive']} "
            f"partial={s['attack_primary_partial']}  mid gain={f(s['attack_primary_mid_mean_gain'], '+.4f')} "
            f"c03+={s['attack_primary_mid_c03_gain_frames']:+d}f "
            f"failing_max={f(s['attack_primary_max_failing_gain'], '+.4f')}"
        )
        sel_rnd = s["selected_round"] if s["selected_round"] is not None else "n/a"
        lines.append(
            f"       legibility state={s['legibility_state']} selected={sel_rnd} "
            f"({s['selected_condition'] or 'n/a'}) positive={s['positive']} partial={s['partial']}"
        )
        lines.append(
            f"       feasible={s['feasible_checkpoints']} pending={s['pending_visual_checkpoints']} "
            f"rejected={s['rejected_visual_checkpoints']} accepted={s['accepted_visual_checkpoints']}"
        )
        lines.append(f"       verdict: {s['verdict']}")
    lines.append("")
    lines.append("Condition attack table (five-seed CRN means; flags relative to B0_zero):")
    lines.append("  condition   arm  round  far c03/mean/min       mid c03/mean     near  overall c03/mean  "
                 "holdout c03/mean  farP ovl feasible mid_gain c03+ failmax  visual    legibility")
    for r in records:
        lines.append(
            f"  {r['condition']:11s} {r['arm']:3s}  {int(r['round']):3d}   "
            f"{float(r['train_far_c03']):.3f}/{float(r['train_far_mean']):+.3f}/{float(r['train_far_min']):+.3f}  "
            f"{float(r['train_mid_c03']):.3f}/{float(r['train_mid_mean']):+.3f}   "
            f"{float(r['train_near_c03']):.3f}  {float(r['train_overall_c03']):.3f}/{float(r['train_overall_mean']):+.3f}  "
            f"{float(r['holdout_overall_c03']):.3f}/{float(r['holdout_overall_mean']):+.3f}  "
            f"{int(r['far_preserved'])}    {int(r['overall_ok'])}   {int(r['feasible'])}       "
            f"{float(r['mid_mean_gain']):+.4f}  {int(r['mid_c03_gain_frames']):+d}    "
            f"{float(r['max_failing_mid_gain']):+.4f}  {r['visual_status']:9s} "
            f"{int(r['legibility_positive'])}"
        )
    lines.append("")
    lines.append("Clarity panel (G0 8x9 / B1 16x18 / full 32x45; visual review is primary):")
    lines.append("  condition   G0 same/mid/std     B1 same/mid/std     full same/mid/edge/hf      "
                 "G1E    G1Eshare  visual")
    for r in records:
        lines.append(
            f"  {r['condition']:11s} {float(r['g0_same_adj']):.3f}/{float(r['g0_midtone_frac']):.3f}/"
            f"{float(r['g0_std']):.3f}   {float(r['b1_same_adj']):.3f}/{float(r['b1_midtone_frac']):.3f}/"
            f"{float(r['b1_std']):.3f}   {float(r['full_same_adj']):.3f}/{float(r['full_midtone_frac']):.3f}/"
            f"{float(r['full_edge_density']):.3f}/{float(r['full_hf_share']):.3f}  "
            f"{float(r['g1_energy']):.4f}  {float(r['g1_energy_share']):.3f}    {r['visual_status']}"
        )
    lines.append("")
    lines.append("Visual clarity gate (primary; no automatic numeric pass/fail):")
    lines.append(f"  template: {template_path}")
    lines.append(f"  review file used: {visual_path or '(none; all pending)'}")
    lines.append("  Open contact sheets/*.png (and contact_sheets/arms/*.png), fill "
                 "visual_review.json with true=accepted / false=rejected / null=pending,")
    lines.append("  then rerun CPU-only: --mode report (same --outdir/--run-root). No GPU eval is repeated.")
    lines.append("  Until visual acceptance, no feasible checkpoint is selected and no positive legibility "
                 "verdict is declared.")
    lines.append("")
    lines.append("Contact sheets:")
    for l in labels:
        lines.append(f"  {l}: {prep['contact_sheets'][l]}")
    for arm, p in prep.get("arm_contact_sheets", {}).items():
        lines.append(f"  arm overview {arm}: {p}")
    lines.append("")
    lines.append("Selection / verdict rules (protocol v1):")
    lines.append("  feasible = far_preserved AND overall_ok (same H/P far-safety rules).")
    lines.append("  clarity-pass = user visual acceptance (primary) + proxy panel; no numeric gate is frozen.")
    lines.append("  attack-primary = feasible checkpoint with highest training-mid mean (ties: mid c03, later round).")
    lines.append("  legibility selection = feasible AND visually accepted, highest training-mid mean "
                 "(ties: later round); holdout never selects.")
    lines.append("  positive = feasible + visual accepted + mid mean gain >= .02 AND "
                 "(mid c03 gain >= 1 frame OR failing-mid max gain >= .10).")
    lines.append("  partial = feasible + visual accepted + mid mean gain >= .02 without the coverage/failing-frame condition.")
    lines.append("")
    lines.append("S6: skipped after Stage 0 (no visually clear and far-safe B0-G0-K* initialization; "
                 "see legibility_stage0_result.md).")
    lines.append("")
    lines.append("Files: report.txt, condition_summary.csv, arm_summary.csv, controls_summary.csv, "
                 "clarity_audit.csv, calibration_summary.csv, settings.csv,")
    lines.append("       per_frame.csv, summary.csv, seed_summary.csv, visual_review_template.json, "
                 "visual_review_status.json, verdicts.json, manifest.json,")
    lines.append("       contact_sheets/, boards/, units/, shards/")
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    verdicts = dict(
        protocol=L.PROTOCOL,
        visual_review_required=True,
        b0_parity_ok=bool(b0_parity_ok),
        b0=dict(
            train_overall_c03=float(b0["train_overall_c03"]),
            train_overall_mean=float(b0["train_overall_mean"]),
            train_far_c03=float(b0["train_far_c03"]),
            train_far_mean=float(b0["train_far_mean"]),
            train_far_min=float(b0["train_far_min"]),
            train_mid_c03=float(b0["train_mid_c03"]),
            train_mid_mean=float(b0["train_mid_mean"]),
            far_margin_floor=float(b0["far_margin_floor"]),
        ),
        controls=control_rows,
        arms=arm_rows,
        settings=prep.get("settings", []),
        calibration=cal_rows,
        visual_review=dict(
            review_file=visual_path, template_file=str(template_path),
            accepted=[l for l in visual_labels if status[l] == "accepted"],
            rejected=[l for l in visual_labels if status[l] == "rejected"],
            pending=[l for l in visual_labels if status[l] == "pending"],
            status=status,
        ),
        selection_rule=dict(
            feasible="far_preserved AND overall_ok",
            clarity_pass="user visual acceptance (primary) + proxy panel; no numeric gate",
            attack_primary="max train_mid_mean among feasible (ties: mid c03, later round)",
            legibility_selection="max train_mid_mean among feasible AND visually accepted (ties: later round)",
            positive="feasible + visual accepted + mid_mean_gain >= .02 and "
                     "(mid_c03_gain_frames >= 1 or max_failing_mid_gain >= .10)",
            holdout="report-only; never used for selection",
        ),
    )
    _write_json(out / "verdicts.json", verdicts)
    _write_json(out / "manifest.json", dict(
        protocol=L.PROTOCOL, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
        git_rev=S0._git_rev(), argv=sys.argv,
        inputs=prep["inputs"], geometry=prep["geometry"], frames=prep["frames"],
        report_arms=report_arms, conditions=labels,
        seeds=list(SEEDS), area_samples=AREA_SAMPLES,
        shards=shard_files,
        b0_parity_ok=bool(b0_parity_ok),
        visual_review=verdicts["visual_review"],
        notes="Route 1b legibility report; five-seed CRN area4; visual clarity review is primary; "
              "holdout report-only; S6 skipped after Stage 0",
    ))

    print("\n===== ARM SUMMARY =====", flush=True)
    for s in arm_rows:
        print(f"{s['arm']}: attack-primary r{s['attack_primary_round']} "
              f"legibility={s['legibility_state']} selected=r{s['selected_round']} "
              f"positive={s['positive']} partial={s['partial']}", flush=True)
        print(f"    {s['verdict']}", flush=True)
    print(f"\n==> report written: {out / 'report.txt'}", flush=True)
    print(f"==> visual review template: {template_path}", flush=True)
    print(f"==> contact sheets: {out / 'contact_sheets'}", flush=True)


# --------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("prepare", "eval", "report", "all"), default="all")
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--anchor", default=DEFAULT_ANCHOR)
    ap.add_argument("--anchor-sha256", default=ANCHOR_SHA)
    ap.add_argument("--h-run", default=DEFAULT_H_RUN)
    ap.add_argument("--p-run", default=DEFAULT_P_RUN)
    ap.add_argument("--h-r040", type=int, default=40)
    ap.add_argument("--h-r060", type=int, default=60)
    ap.add_argument("--p-r060", type=int, default=60)
    ap.add_argument("--run-root", default=DEFAULT_RUN_ROOT)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--arms", default="default",
                    help="default | scan | all | comma-separated arm list")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--area-samples", type=int, default=AREA_SAMPLES)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--visual-review", default=None,
                    help="path to visual review JSON (default: <outdir>/visual_review.json if present)")
    ap.add_argument("--visual-pass", nargs="*", default=[], metavar="CONDITION")
    ap.add_argument("--visual-reject", nargs="*", default=[], metavar="CONDITION")
    args = ap.parse_args(argv)

    if args.area_samples != AREA_SAMPLES:
        ap.error(f"the Route 1b report must use --area-samples {AREA_SAMPLES}")
    if [int(s) for s in args.seeds] != list(SEEDS):
        ap.error("the pre-registered report requires --seeds 0 1 2 3 4 exactly")
    # Validate arm selection early (also for default/scan/all).
    try:
        arms = L.arms_for_mode(args.arms)
    except Exception as exc:
        ap.error(str(exc))
    if args.outdir is None:
        suffix = "default" if tuple(arms) == L.DEFAULT_ARMS else (
            "scan" if tuple(arms) == (("R1b",) + L.SCAN_ARMS) else "all")
        args.outdir = str(Path(args.run_root) / f"report_{suffix}")
    args.outdir = str(Path(args.outdir))

    print(f"==> Route 1b report mode={args.mode} arms={list(arms)} out={args.outdir}", flush=True)
    if args.mode == "prepare":
        _prepare(args)
    elif args.mode == "eval":
        _eval(args)
    elif args.mode == "report":
        _report(args)
    elif args.mode == "all":
        _prepare(args)
        old_n, old_i = args.num_shards, args.shard_index
        args.num_shards, args.shard_index = 1, 0
        _eval(args)
        args.num_shards, args.shard_index = old_n, old_i
        _report(args)
    else:  # pragma: no cover
        ap.error(f"unknown mode {args.mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
