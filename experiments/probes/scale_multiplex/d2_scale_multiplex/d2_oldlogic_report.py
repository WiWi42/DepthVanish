#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""Five-seed CRN report for the D2 old-logic refinement probe.

Evaluates:
  * B0_zero (the frozen r250 anchor),
  * every checkpoint of the P (parent-only) run,
  * every checkpoint of the H (parent + far-hinge) run,
under the same evaluator as D2 Stage 1 (area4, strict determinism, five seeds 0..4,
common random numbers per seed).  It then selects each arm's pre-registered primary
checkpoint and applies the old-logic positive/partial/negative rule.

Example (server):
    PYTHONPATH=src python experiments/probes/scale_multiplex/d2_scale_multiplex/d2_oldlogic_report.py \
      --parent-only results/temporal/scale_multiplex/D2/oldlogic/oldlogic_P_parent \
      --far-hinge   results/temporal/scale_multiplex/D2/oldlogic/oldlogic_H_hinge \
      --outdir      results/temporal/scale_multiplex/D2/oldlogic/report
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# Match Stage 1 / the D2 trainer's strict deterministic environment.  These must be set
# before torch initialises CUDA; the launcher also exports them.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("DPA_STRICT_GRID_SAMPLE_CPU", "1")

import numpy as np
import torch

# Import the Stage 1 probe's evaluator/parity helpers rather than reimplementing them.
ROOT = Path(__file__).resolve().parents[4]
SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (SCRIPT_DIR, ROOT / "experiments", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from lib import (  # noqa: E402
    BOARD_HW,
    build_scene,
    git_rev,
    load_cfg,
    sha256_array,
    sha256_file,
    window_frames,
    write_manifest,
    write_rows,
)
from d2_stage1_probe import (  # noqa: E402
    B0_PARITY_CHECKS,
    D2_ANCHOR_SHA256,
    TARGET_TILES,
    TARGET_UNIT_HW,
    TARGET_UNIT_W_PX,
    configure_strict_determinism,
    load_unit_path,
    score_conditions,
)
from utils import d2_grid as G  # noqa: E402
from utils import d2_oldlogic as O  # noqa: E402
from utils.d2_stage1_analysis import (  # noqa: E402
    build_condition_summaries,
    build_seed_summary,
    build_summary,
    summary_for_seed,
)

DEFAULT_ANCHOR = str(
    ROOT / "results/temporal/scale_multiplex/D3a_strict/d3as_const_s2024/round250/_unit.npy"
)
DEFAULT_PARENT = str(ROOT / "results/temporal/scale_multiplex/D2/oldlogic/oldlogic_P_parent")
DEFAULT_HINGE = str(ROOT / "results/temporal/scale_multiplex/D2/oldlogic/oldlogic_H_hinge")
DEFAULT_OUT = str(ROOT / "results/temporal/scale_multiplex/D2/oldlogic/report")
DEFAULT_ROUNDS = (10, 20, 30, 40, 50, 60)
DEFAULT_SEEDS = (0, 1, 2, 3, 4)

COND_COLS = [
    "condition", "arm", "round", "group",
    "unit_sha256", "g0_max_abs_delta", "unit_min", "unit_max",
    "train_overall_c03", "train_overall_mean",
    "train_far_c03", "train_far_mean", "train_far_min",
    "train_mid_c03", "train_mid_mean", "train_mid_min", "train_near_c03",
    "all_overall_c03", "all_overall_mean",
    "holdout_overall_c03", "holdout_overall_mean",
    "far_preserved", "mid_mean_ok", "overall_ok", "far_preserved_window",
    "selected_mid_mean_ok",
    "mid_mean_gain", "mid_c03_gain_frames", "max_failing_mid_gain",
    "n_failing_improved_010", "mid_gain_ok", "feasible", "selected",
    "positive_if_selected", "partial_if_selected",
]

ARM_COLS = [
    "arm", "selected_round", "selected_condition",
    "mid_mean_gain", "mid_c03_gain_frames", "max_failing_mid_gain",
    "mid_mean_ok", "mid_coverage_ok", "failing_frame_ok",
    "positive", "partial", "verdict",
]


def _g0(unit: np.ndarray) -> np.ndarray:
    return G.coarsen1(G.coarsen2(np.asarray(unit, dtype=np.float64)))


def _json_safe(obj):
    """Convert non-finite floats / NumPy scalars to JSON-standard values."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _unit_shapes(unit: np.ndarray, label: str) -> dict:
    if unit.shape != TARGET_UNIT_HW:
        raise ValueError(f"{label}: unit shape {unit.shape}, expected {TARGET_UNIT_HW}")
    if not np.all(np.isfinite(unit)):
        raise ValueError(f"{label}: non-finite unit values")
    umin, umax = float(unit.min()), float(unit.max())
    if umin < -0.5 - 1e-5 or umax > 0.5 + 1e-5:
        raise ValueError(f"{label}: unit outside tone box: [{umin:.6f}, {umax:.6f}]")
    return dict(
        unit_sha256=sha256_array(unit.astype(np.float32)),
        unit_min=umin,
        unit_max=umax,
    )


def _load_condition_unit(run_dir: Path, round_idx: int, label: str) -> np.ndarray:
    p = Path(run_dir) / f"round{int(round_idx):03d}" / "_unit.npy"
    if not p.exists():
        raise FileNotFoundError(f"{label}: missing {p}")
    return load_unit_path(p, TARGET_UNIT_HW, label)


def _read_readback(run_dir: Path, round_idx: int, label: str) -> dict:
    p = Path(run_dir) / f"round{int(round_idx):03d}" / "_readback.txt"
    if not p.exists():
        raise FileNotFoundError(f"{label}: missing {p}")
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _validate_readback(rb: dict, arm: str, anchor_sha: str, label: str) -> None:
    """Verify arm identity and the frozen parent/protocol fields on disk."""
    want_hinge = "1" if arm == "H" else "0"
    if rb.get("stage") != "g1":
        raise ValueError(f"{label}: readback stage={rb.get('stage')!r}, expected 'g1'")
    if rb.get("d2_oldlogic") != "1":
        raise ValueError(f"{label}: readback d2_oldlogic={rb.get('d2_oldlogic')!r}, expected '1'")
    if rb.get("d2_far_hinge") != want_hinge:
        raise ValueError(
            f"{label}: readback d2_far_hinge={rb.get('d2_far_hinge')!r}, expected {want_hinge} for arm {arm}")
    try:
        delta = float(rb.get("d2_far_hinge_delta", "nan"))
    except ValueError:
        delta = float("nan")
    if not np.isfinite(delta) or abs(delta - O.FAR_HINGE_DELTA) > 1e-12:
        raise ValueError(f"{label}: readback hinge delta={rb.get('d2_far_hinge_delta')!r}")
    if rb.get("anchor_sha256", "").lower() != anchor_sha.lower():
        raise ValueError(f"{label}: readback anchor_sha256 does not match the requested anchor")
    for key in ("C1_B1_minus_B0", "C1C2_B2_minus_B0"):
        try:
            err = float(rb.get(key, "nan"))
        except ValueError:
            err = float("nan")
        if not np.isfinite(err) or err > 1e-5:
            raise ValueError(f"{label}: parent readback {key}={rb.get(key)!r} > 1e-5")


def _b0_parity_lines(summary_rows, eval_seeds) -> tuple[bool, list[str]]:
    idx = {(r["condition"], r["split"], r["band"]): r for r in summary_rows}
    lines, ok = [], True
    for cond, split, band, key, expected, tol in B0_PARITY_CHECKS:
        row = idx.get((cond, split, band))
        if row is None:
            lines.append(f"  MISSING {cond} {split}/{band}")
            ok = False
            continue
        actual = float(row.get(key, float("nan")))
        delta = actual - float(expected)
        passed = np.isfinite(actual) and abs(delta) <= float(tol)
        ok = ok and passed
        lines.append(
            f"  {'PASS' if passed else 'WARN'} {cond} {split}/{band} {key}: "
            f"actual={actual:.4f} expected={expected:.4f} diff={delta:+.4f} tol={tol:.3f}"
        )
    return ok, lines


def _write_report(path: Path, args, anchor_sha: str, b0: dict, b0_lines: list[str],
                  arm_rows: list[dict], records: list[dict], summary_rows: list[dict]) -> None:
    def _fmt(v, spec):
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            return "n/a"
        return format(v, spec)

    lines = []
    lines.append("D2 old-logic coarse-anchored G1 refinement — report")
    lines.append("=" * 72)
    lines.append(f"anchor: {args.anchor}")
    lines.append(f"anchor_sha256: {anchor_sha}")
    lines.append(f"parent-only run: {args.parent_only}")
    lines.append(f"far-hinge run:   {args.far_hinge}")
    lines.append(f"rounds: {list(args.rounds)}")
    lines.append(f"eval seeds: {list(args.seeds)} (common random numbers)")
    lines.append(f"area_samples: {args.area_samples}")
    lines.append("")
    lines.append("B0_zero training-frame reference (five-seed CRN):")
    lines.append(
        f"  overall c03={b0['train_overall_c03']:.4f} mean={b0['train_overall_mean']:+.4f}; "
        f"far c03={b0['train_far_c03']:.4f} mean={b0['train_far_mean']:+.4f} "
        f"min={b0['train_far_min']:+.4f}; mid c03={b0['train_mid_c03']:.4f} "
        f"mean={b0['train_mid_mean']:+.4f}; far floor={b0['far_margin_floor']:+.4f}"
    )
    lines.append("")
    lines.append("B0 parity against Stage 1 expected values (report-only):")
    lines.extend(b0_lines)
    lines.append("")
    lines.append("Arm results (primary checkpoint chosen by the pre-registered rule):")
    for rec in arm_rows:
        _sel = rec["selected_round"] if rec["selected_round"] is not None else "n/a"
        lines.append(
            f"  {rec['arm']}: selected={_sel} "
            f"condition={rec['selected_condition']} positive={int(rec['positive'])} "
            f"partial={int(rec['partial'])}"
        )
        lines.append(
            f"      mid mean gain={_fmt(rec['mid_mean_gain'], '+.4f')} "
            f"mid c03 gain frames={_fmt(rec['mid_c03_gain_frames'], '+d')} "
            f"max failing gain={_fmt(rec['max_failing_mid_gain'], '+.4f')}"
        )
        lines.append(f"      verdict: {rec['verdict']}")
    lines.append("")
    lines.append("All checkpoints:")
    for r in records:
        lines.append(
            f"  {r['arm']} r{int(r['round']):03d}: far_preserved={r['far_preserved']} "
            f"overall_ok={r['overall_ok']} far c03/mean/min="
            f"{r['train_far_c03']:.3f}/{r['train_far_mean']:+.3f}/{r['train_far_min']:+.3f} "
            f"mid c03/mean={r['train_mid_c03']:.3f}/{r['train_mid_mean']:+.3f} "
            f"mid gain={r['mid_mean_gain']:+.4f} c03+={r['mid_c03_gain_frames']:+d}f "
            f"failmax={r['max_failing_mid_gain']:+.4f} selected={int(r['selected'])}"
        )
    lines.append("")
    lines.append("Files: per_frame.csv, summary.csv, condition_summary.csv, arm_summary.csv,")
    lines.append("       units/*.npy, manifest.json, verdicts.json, report.txt")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--anchor", default=DEFAULT_ANCHOR)
    ap.add_argument("--anchor-sha256", default=D2_ANCHOR_SHA256)
    ap.add_argument("--parent-only", default=DEFAULT_PARENT)
    ap.add_argument("--far-hinge", default=DEFAULT_HINGE)
    ap.add_argument("--rounds", nargs="+", type=int, default=list(DEFAULT_ROUNDS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    ap.add_argument("--outdir", default=DEFAULT_OUT)
    ap.add_argument("--area-samples", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-b0-parity-warn", action="store_true",
                    help="accepted for symmetry; B0 parity is always report-only")
    args = ap.parse_args(argv)

    if args.area_samples != 4:
        ap.error("the old-logic report must use --area-samples 4 (matching Stage 1/D2)")
    rounds = sorted({int(r) for r in args.rounds})
    seeds = [int(s) for s in args.seeds]
    if not rounds or any(r < 1 for r in rounds):
        ap.error("--rounds must contain positive integers")
    if sorted(seeds) != [0, 1, 2, 3, 4]:
        ap.error("the pre-registered report requires --seeds 0 1 2 3 4 exactly")
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_cfg(args.cfg, args.set)
    configure_strict_determinism()
    device = torch.device(args.device) if args.device else torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"==> report out={out} device={device}", flush=True)

    anchor_path = Path(args.anchor)
    if not anchor_path.exists():
        raise FileNotFoundError(f"anchor missing: {anchor_path}")
    anchor_sha = sha256_file(str(anchor_path))
    if args.anchor_sha256 and anchor_sha.lower() != args.anchor_sha256.lower():
        raise ValueError(
            f"anchor SHA mismatch: expected {args.anchor_sha256}, got {anchor_sha}")
    anchor = load_unit_path(anchor_path, TARGET_UNIT_HW, "B0")
    anchor_g0 = _g0(anchor)

    parent_dir, hinge_dir = Path(args.parent_only), Path(args.far_hinge)
    if not parent_dir.is_dir():
        raise FileNotFoundError(f"parent-only run dir missing: {parent_dir}")
    if not hinge_dir.is_dir():
        raise FileNotFoundError(f"far-hinge run dir missing: {hinge_dir}")
    if (parent_dir / "far_hinge.csv").exists():
        raise ValueError(f"parent-only run unexpectedly has far_hinge.csv: {parent_dir}")
    if not (hinge_dir / "far_hinge.csv").exists():
        raise ValueError(f"far-hinge run is missing far_hinge.csv: {hinge_dir}")

    conds = []
    meta = {}

    def add_condition(label, arm, rnd, unit, group, source, note):
        info = _unit_shapes(unit, label)
        g0_err = float(np.max(np.abs(_g0(unit) - anchor_g0)))
        if g0_err > 1e-5:
            raise ValueError(
                f"{label}: G0 parent means drift from B0 by {g0_err:.3e} (>1e-5); "
                "run violates the frozen-parent constraint")
        meta[label] = dict(
            condition=label, arm=arm, round=int(rnd), group=group,
            g0_max_abs_delta=g0_err, **info,
        )
        conds.append(dict(
            label=label, group=group, source=source, level="g1", scale=None,
            note=note, unit=unit.astype(np.float64), tiles=TARGET_TILES,
            unit_w_px=TARGET_UNIT_W_PX,
        ))

    add_condition("B0_zero", "B0", 0, anchor, "reference", "B0", "frozen r250 anchor")
    for rnd in rounds:
        for arm, run_dir, prefix, group in (
            ("P", parent_dir, "P", "parent_only"),
            ("H", hinge_dir, "H", "far_hinge"),
        ):
            label = f"{prefix}_r{rnd:03d}"
            unit = _load_condition_unit(run_dir, rnd, label)
            rb = _read_readback(run_dir, rnd, label)
            _validate_readback(rb, arm, anchor_sha, label)
            add_condition(label, arm, rnd, unit, group, str(run_dir),
                          f"{arm} checkpoint r{rnd:03d}")
    print(f"==> conditions: {[c['label'] for c in conds]}", flush=True)

    print("==> building victim + deployment (one tracking pass)", flush=True)
    scene = build_scene(cfg, seed=0, device=device)
    info = scene.deployment(patch_scale=1.0, patch_size=BOARD_HW)
    frames = window_frames(scene, info, 270, 306)
    if len(frames) != 37 or frames[0] != 270 or frames[-1] != 306:
        raise RuntimeError(f"unexpected deployed frames: n={len(frames)} first={frames[0]} last={frames[-1]}")
    scene.install_frame_cache(frames)
    z_ref = float(info.patch_corners_3d_left[:, 2].mean())
    print(f"==> frames={frames[0]}..{frames[-1]} n={len(frames)} z_ref={z_ref:.4f} m", flush=True)

    t0 = time.time()
    per_frame = score_conditions(scene, info, frames, args, out, conds, seeds)
    elapsed = time.time() - t0
    print(f"==> scoring finished in {elapsed:.1f}s ({len(conds)} conditions x {len(frames)} frames x {len(seeds)} seeds)", flush=True)

    summary_rows = build_summary(per_frame)
    seed_rows = build_seed_summary(per_frame, seeds)
    seed_rows_seed0 = summary_for_seed(seed_rows, 0)
    cond_summaries = build_condition_summaries(per_frame, summary_rows)
    b0 = next(r for r in cond_summaries if r["condition"] == "B0_zero")
    b0_for_sel = dict(train_mid_mean=b0["train_mid_mean"], train_mid_c03=b0["train_mid_c03"])

    records: list[dict] = []
    for r in cond_summaries:
        if r["condition"] == "B0_zero":
            continue
        m = meta[r["condition"]]
        rec = dict(r)
        rec.update(
            arm=m["arm"], round=m["round"], group=m["group"],
            unit_sha256=m["unit_sha256"],
            g0_max_abs_delta=m["g0_max_abs_delta"],
            unit_min=m["unit_min"], unit_max=m["unit_max"],
        )
        rec["mid_c03_gain_frames"] = int(round(
            (rec["train_mid_c03"] - b0["train_mid_c03"]) * O.N_TRAIN_MID))
        cls = O.classify_selected(rec, b0_for_sel)
        rec["feasible"] = int(cls["feasible"])
        rec["selected_mid_mean_ok"] = int(cls["mid_mean_ok"])
        rec["mid_coverage_ok"] = int(cls["mid_coverage_ok"])
        rec["failing_frame_ok"] = int(cls["failing_frame_ok"])
        rec["positive_if_selected"] = int(cls["positive"])
        rec["partial_if_selected"] = int(cls["partial"])
        rec["max_failing_mid_gain"] = cls["max_failing_mid_gain"]
        records.append(rec)

    arm_rows = []
    for arm in ("P", "H"):
        arm_recs = [r for r in records if r["arm"] == arm]
        selected = O.select_primary_checkpoint(arm_recs)
        for r in arm_recs:
            r["selected"] = int(r is selected)
        cls = O.classify_selected(selected, b0_for_sel)
        arm_rows.append(dict(
            arm=arm,
            selected_round=(int(selected["round"]) if selected is not None else None),
            selected_condition=(selected["condition"] if selected is not None else ""),
            mid_mean_gain=cls["mid_mean_gain"],
            mid_c03_gain_frames=cls["mid_c03_gain_frames"],
            max_failing_mid_gain=cls["max_failing_mid_gain"],
            mid_mean_ok=int(cls["mid_mean_ok"]),
            mid_coverage_ok=int(cls["mid_coverage_ok"]),
            failing_frame_ok=int(cls["failing_frame_ok"]),
            positive=int(cls["positive"]),
            partial=int(cls["partial"]),
            verdict=cls["verdict"],
        ))

    # ---- write tables ----
    report_per_frame_cols = [
        "condition", "arm", "round", "frame", "band", "split",
        "gt_depth_m", "pred_depth_m", "gt_disp_px", "pred_disp_px",
        "suppression", "suppression_std", "u_px", "shift_over_u",
    ] + [f"suppression_s{s}" for s in seeds]
    pf_rows = []
    for r in per_frame:
        m = meta[r["condition"]]
        row = dict(r)
        row.update(arm=m["arm"], round=m["round"])
        pf_rows.append(row)
    write_rows(out / "per_frame.csv", report_per_frame_cols, pf_rows)
    write_rows(out / "summary.csv",
               ["condition", "split", "band", "n", "c03", "mean", "median", "std", "min", "max"],
               summary_rows)
    write_rows(out / "condition_summary.csv", COND_COLS, records)
    write_rows(out / "arm_summary.csv", ARM_COLS, arm_rows)

    b0_parity_ok, parity_lines = _b0_parity_lines(seed_rows_seed0, seeds)
    _write_report(out / "report.txt", args, anchor_sha, b0, parity_lines, arm_rows,
                  records, summary_rows)

    verdicts = dict(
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
        arms=arm_rows,
    )
    (out / "verdicts.json").write_text(
        json.dumps(_json_safe(verdicts), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_manifest(out, dict(
        probe="D2 old-logic coarse-anchored G1 refinement report",
        anchor=str(anchor_path), anchor_sha256=anchor_sha,
        parent_only=str(parent_dir), far_hinge=str(hinge_dir),
        rounds=rounds, eval_seeds=seeds, area_samples=int(args.area_samples),
        frames=[int(f) for f in frames],
        conditions=[c["label"] for c in conds],
        b0_parity_ok=bool(b0_parity_ok),
        notes="Stage 1 evaluator, five-seed CRN; seed-0 B0 parity; readback/arm identity "
              "verified; selection uses training frames only",
    ))

    print("\n===== ARM SUMMARY =====", flush=True)
    for rec in arm_rows:
        print(f"{rec['arm']}: selected r{rec['selected_round']}  "
              f"positive={rec['positive']} partial={rec['partial']}  {rec['verdict']}", flush=True)
    print(f"\n==> report written: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
