#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""Scale-multiplex Stage A — forward-only far-observation audit.

Protocol: docs/scale_multiplex/redesign/stage_a/protocol.md
Design:   docs/scale_multiplex/redesign/observation_consistency_design.md

This runner implements the archived Stage A protocol:

  --mode anchor-audit  (CPU, no dataset) clarity/contact-sheet audit of B0 r250, the
                       user-requested onset anchor R140, the early far-preserving candidate
                       R210, the R200 baseline check, and H/P controls.
  --mode prepare       (server / dataset): build the native far-camera-pixel observation
                       operator, audit rank/nullspace, project the pre-registered target
                       panel into the tolerance+box sets, and write all candidate units,
                       projection diagnostics and image-space residual statistics.
  --mode eval          (GPU / dataset): five-seed CRN victim evaluation of selected
                       conditions; --phase b0 evaluates anchors/controls and the full B0
                       tolerance ladder, --phase anchors evaluates R140/R210 at the frozen
                       setting.
  --mode report        (CPU): merge what has been evaluated, check B0 parity, apply the
                       pre-registered freeze and anchor rules, and write the Stage A report.

No training, no optimizer, no victim gradients.  Stage B is not started by this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
SCRIPT_DIR = Path(__file__).resolve().parent
D2_REPORT_DIR = ROOT / "experiments/probes/scale_multiplex/d2_scale_multiplex"
for _p in (ROOT / "src", ROOT / "experiments", SCRIPT_DIR, D2_REPORT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from utils import d2_oc as OC  # noqa: E402
from utils.d2_stage1_analysis import (  # noqa: E402
    FAILING_MID_TRAIN,
    FAR_GUARD,
    HOLDOUT_FRAMES,
    band_of_frame,
    build_seed_summary,
    build_summary,
    split_of_frame,
)
import d2_legibility_report as LR  # noqa: E402

# --------------------------------------------------------------------------- fixed protocol
D3A_DIR = ROOT / "results/temporal/scale_multiplex/D3a_strict/d3as_const_s2024"
OLDLOGIC_DIR = ROOT / "results/temporal/scale_multiplex/D2/oldlogic"
DEFAULT_OUTDIR = ROOT / "results/temporal/scale_multiplex/oc_route/stage_a"
FRAMES = tuple(range(270, 307))
EVAL_SEEDS = (0, 1, 2, 3, 4)
FAR_FRAMES = (270, 271, 272, 273, 274, 275, 276, 281, 282, 283, 284, 285)
MID_FRAMES = (286, 287, 288, 289, 290, 295, 296, 297, 298, 299, 300)
NEAR_FRAMES = (301, 302, 303, 304, 305, 306)

ANCHOR_SPECS: Dict[str, dict] = {
    "B0": dict(round=250, role="primary",
               sha="47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2",
               path=D3A_DIR / "round250/_unit.npy",
               note="primary far anchor (D3a strict const/seed2024 r250)"),
    "R140": dict(round=140, role="onset_user",
                 sha="8d879dc3f1132d1459d4a5715f37886bc5619d05c807ee3bcff9386bacb63cff",
                 path=D3A_DIR / "round140/_unit.npy",
                 note="user-requested far-onset anchor; not selected by the far-preserved rule"),
    "R200": dict(round=200, role="baseline_check",
                 sha="ddda9a24e6df864c0a11a2ff84c9481434ea01727bdfcf029e61269fcaa35edc",
                 path=D3A_DIR / "round200/_unit.npy",
                 note="first absolute far-guard checkpoint on the single-seed curve; rule baseline"),
    "R210": dict(round=210, role="early_far_preserving",
                 sha="0bb526b598bd88ff6016c01d544e6941a5627bc534e3d071782a6de733ad5746",
                 path=D3A_DIR / "round210/_unit.npy",
                 note="provisional earliest full far-preserved checkpoint; five-seed confirmed in Stage A"),
}
CONTROL_SPECS: Dict[str, dict] = {
    "H_r060": dict(path=OLDLOGIC_DIR / "oldlogic_H_hinge/round060/_unit.npy",
                   note="old-logic far-safe/mid-effective control (not retrained)"),
    "P_r060": dict(path=OLDLOGIC_DIR / "oldlogic_P_parent/round060/_unit.npy",
                   note="old-logic far-leaking control (not retrained)"),
}
PROJECT_ANCHORS = ("B0", "R140", "R210")
UNPROJECTED_LABELS = (("B0", "VSTRIPE-2"), ("B0", "VSTRIPE-4"))

# B0 five-seed CRN parity values (archived Route 1b report; shown only to validate the harness).
B0_EXPECTED = {
    ("train", "far", "c03"): (1.0000, 0.010),
    ("train", "far", "mean"): (0.43585958, 0.005),
    ("train", "far", "min"): (0.31214102, 0.010),
    ("train", "mid", "c03"): (0.72727273, 0.010),
    ("train", "mid", "mean"): (0.34050169, 0.005),
    ("train", "overall", "c03"): (0.89655172, 0.010),
    ("train", "overall", "mean"): (0.43768811, 0.005),
    ("holdout", "overall", "c03"): (0.75000000, 0.020),
}
H_EXPECTED = {
    ("train", "far", "c03"): (1.0000, 0.010),
    ("train", "far", "mean"): (0.44713874, 0.005),
    ("train", "far", "min"): (0.32467419, 0.010),
    ("train", "mid", "c03"): (0.90909091, 0.010),
    ("train", "mid", "mean"): (0.48290097, 0.005),
    ("train", "overall", "c03"): (0.96551724, 0.010),
    ("train", "overall", "mean"): (0.49921704, 0.005),
}
P_EXPECTED = {
    ("train", "far", "c03"): (0.91666667, 0.010),
    ("train", "far", "mean"): (0.43378924, 0.005),
    ("train", "far", "min"): (0.27697816, 0.010),
    ("train", "mid", "c03"): (0.90909091, 0.010),
    ("train", "mid", "mean"): (0.49151863, 0.005),
    ("train", "overall", "c03"): (0.93103448, 0.010),
    ("train", "overall", "mean"): (0.49928806, 0.005),
}


# --------------------------------------------------------------------------- small IO
def write_csv(path: Path, cols: Sequence[str], rows: Sequence[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cols), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = {}
            for k in cols:
                v = r.get(k, "")
                if isinstance(v, (np.floating, np.integer)):
                    v = v.item()
                if isinstance(v, float):
                    if math.isnan(v):
                        v = ""
                    else:
                        v = f"{v:.8g}"
                if isinstance(v, (list, tuple)):
                    v = json.dumps(v)
                out[k] = v
            w.writerow(out)


def read_csv(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def safe_label(s: str) -> str:
    return "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(s))


def git_rev() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- anchors/units
def load_anchor_units(strict_sha: bool = True) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for label, spec in ANCHOR_SPECS.items():
        p = Path(spec["path"])
        if not p.exists():
            raise FileNotFoundError(f"anchor {label} missing: {p}")
        sha = OC.sha256_file(p)
        if strict_sha and sha.lower() != spec["sha"].lower():
            raise ValueError(f"anchor {label} SHA mismatch: expected {spec['sha']}, got {sha}")
        u = OC.load_unit(p)
        err = OC.anchor_block_constant_error(u)
        if err > 1e-5:
            raise ValueError(f"anchor {label} is not 8x9 block-constant: err={err:.3e}")
        out[label] = dict(unit=u, path=p, sha=sha, **{k: spec[k] for k in ("round", "role", "note")})
    return out


def load_control_units() -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for label, spec in CONTROL_SPECS.items():
        p = Path(spec["path"])
        if not p.exists():
            print(f"[warn] control {label} missing: {p} (skipped)", flush=True)
            continue
        u = OC.load_unit(p)
        out[label] = dict(unit=u, path=p, sha=OC.sha256_file(p), round=60,
                          role="control", note=spec["note"])
    return out


# --------------------------------------------------------------------------- clarity/contact
def clarity_row(label: str, unit: np.ndarray, meta: Mapping) -> dict:
    m = LR._clarity_for_unit(np.asarray(unit, dtype=np.float64))
    g0, b1, ff = m["g0"], m["b1"], m["full"]
    row = dict(label=label, **{k: meta.get(k, "") for k in ("group", "anchor", "target", "setting", "role")})
    row.update({
        "g0_same_adj": g0["same_adj"], "g0_midtone_frac": g0["midtone_frac"],
        "g0_std": g0["std"], "g0_tone_share": g0["tone_share"],
        "b1_same_adj": b1["same_adj"], "b1_midtone_frac": b1["midtone_frac"], "b1_std": b1["std"],
        "full_same_adj": ff["same_adj"], "full_midtone_frac": ff["midtone_frac"],
        "full_std": ff["std"], "full_tone_share": ff["tone_share"],
        "full_extreme_frac": ff["extreme_frac"], "full_edge_density": ff["edge_density"],
        "full_hf_share": ff["hf_share"], "full_g0_energy_share": ff.get("g0_energy_share", float("nan")),
        "full_g1_energy_share": ff.get("g1_energy_share", float("nan")),
        "bright_components": ff["bright_components"], "dark_components": ff["dark_components"],
        "bright_largest_frac": ff["bright_largest_frac"], "dark_largest_frac": ff["dark_largest_frac"],
    })
    return row


CLARITY_COLS = [
    "label", "group", "anchor", "target", "setting", "role",
    "g0_same_adj", "g0_midtone_frac", "g0_std", "g0_tone_share",
    "b1_same_adj", "b1_midtone_frac", "b1_std",
    "full_same_adj", "full_midtone_frac", "full_std", "full_tone_share",
    "full_extreme_frac", "full_edge_density", "full_hf_share",
    "full_g0_energy_share", "full_g1_energy_share",
    "bright_components", "dark_components", "bright_largest_frac", "dark_largest_frac",
]


def write_contact_sheet(label: str, unit: np.ndarray, out_path: Path, board_path: Path,
                        clarity: Mapping[str, Mapping[str, float]], title_prefix: str = "Stage A") -> None:
    from PIL import Image, ImageDraw, ImageFont

    nearest = getattr(Image, "Resampling", Image).NEAREST

    def _u8(x):
        return np.clip((np.asarray(x, dtype=np.float64) + 0.5) * 255.0, 0, 255).astype(np.uint8)

    def _fit(x, target_h=256):
        img = Image.fromarray(_u8(x), mode="L")
        w = max(1, int(round(img.width * target_h / float(img.height))))
        return img.resize((w, target_h), nearest)

    import utils.d2_grid as G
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
    draw.text((margin, 8), f"{title_prefix}: {label}", fill=10, font=font)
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


# --------------------------------------------------------------------------- D3a curve stats
def d3a_effect_stats(round_idx: int) -> Dict[str, object]:
    p = D3A_DIR / "effect.csv"
    rows = read_csv(p)
    vals: Dict[int, dict] = {}
    for r in rows:
        if int(float(r["round"])) != int(round_idx):
            continue
        vals[int(float(r["frame"]))] = r
    if not vals:
        return {}
    out: Dict[str, object] = {}
    for split_name, pred in (("train", lambda f: split_of_frame(f) == "train"),
                             ("all", lambda f: True)):
        for band, frames in (("overall", FRAMES), ("far", FAR_FRAMES), ("mid", MID_FRAMES),
                             ("near", NEAR_FRAMES)):
            fr = [f for f in frames if f in vals and pred(f)]
            if not fr:
                continue
            sup = np.array([float(vals[f]["suppression"]) for f in fr], dtype=np.float64)
            out[f"{split_name}_{band}_c03"] = float((sup >= 0.30).mean())
            out[f"{split_name}_{band}_mean"] = float(sup.mean())
            out[f"{split_name}_{band}_min"] = float(sup.min())
    return out


# --------------------------------------------------------------------------- anchor audit
def mode_anchor_audit(args) -> int:
    outdir = Path(args.outdir) / "anchor_audit"
    outdir.mkdir(parents=True, exist_ok=True)
    units = load_anchor_units(strict_sha=True)
    controls = load_control_units()
    rows = []
    clarity_rows = []
    for label, item in list(units.items()) + list(controls.items()):
        u = item["unit"]
        m = LR._clarity_for_unit(u)
        group = "anchor" if label in units else "control"
        role = item.get("role", "")
        cr = clarity_row(label, u, dict(group=group, role=role))
        clarity_rows.append(cr)
        row = dict(label=label, group=group, role=role, round=item.get("round", ""), sha=item["sha"],
                   path=str(item["path"]), note=item.get("note", ""),
                   block_constant_err=OC.anchor_block_constant_error(u),
                   unit_min=float(u.min()), unit_max=float(u.max()), unit_std=float(u.std()),
                   g0_same_adj=m["g0"]["same_adj"], g0_midtone_frac=m["g0"]["midtone_frac"],
                   g0_std=m["g0"]["std"], full_same_adj=m["full"]["same_adj"],
                   full_midtone_frac=m["full"]["midtone_frac"], full_edge_density=m["full"]["edge_density"],
                   full_hf_share=m["full"]["hf_share"])
        if group == "anchor":
            row.update(d3a_effect_stats(int(item["round"])))
        rows.append(row)
        write_contact_sheet(label, u, outdir / "contact_sheets" / f"{safe_label(label)}.png",
                            outdir / "boards" / f"{safe_label(label)}_full.png", m,
                            title_prefix="Stage A anchor")
    # Combined B0 / R140 / R210 comparison sheet for visual review.
    try:
        from PIL import Image
        labels_cmp = ["B0", "R140", "R210"]
        paths_cmp = [outdir / "contact_sheets" / f"{safe_label(k)}.png" for k in labels_cmp]
        if all(p.exists() for p in paths_cmp):
            imgs = [Image.open(p).convert("L") for p in paths_cmp]
            w = max(i.width for i in imgs)
            h = sum(i.height for i in imgs)
            cmp_img = Image.new("L", (w, h), 255)
            y = 0
            for im in imgs:
                cmp_img.paste(im, (0, y))
                y += im.height
            cmp_img.save(outdir / "contact_sheets" / "ANCHOR_COMPARISON_B0_R140_R210.png")
    except Exception as exc:
        print(f"[warn] could not build anchor comparison sheet: {exc}", flush=True)
    cols = [
        "label", "group", "role", "round", "sha", "path", "note", "block_constant_err",
        "unit_min", "unit_max", "unit_std",
        "g0_same_adj", "g0_midtone_frac", "g0_std",
        "full_same_adj", "full_midtone_frac", "full_edge_density", "full_hf_share",
        "train_far_c03", "train_far_mean", "train_far_min",
        "train_mid_c03", "train_mid_mean", "train_overall_c03", "train_overall_mean",
        "all_far_c03", "all_far_mean", "all_far_min",
        "all_mid_c03", "all_mid_mean", "all_overall_c03", "all_overall_mean",
    ]
    write_csv(outdir / "anchor_audit.csv", cols, rows)
    write_csv(outdir / "clarity_audit.csv", CLARITY_COLS, clarity_rows)
    lines = [
        "Scale-multiplex Stage A — anchor image-space audit (no victim evaluation)",
        "=" * 88,
        "This is a local, forward-free anchor audit: clarity panels / contact sheets and the",
        "D3a single-seed effect.csv curve. Five-seed CRN victim metrics and the far-observation",
        "operator audit are produced by the server Stage A prepare/eval/report flow.",
        "",
        "label    role                  round  far c03/mean/min (train)   mid c03/mean (train)   overall c03/mean (train)  G0 same/mid   full edge/hf",
        "-" * 150,
    ]
    for r in rows:
        if r["group"] != "anchor":
            continue
        def _f(k):
            v = r.get(k, "")
            try:
                return float(v)
            except Exception:
                return float("nan")
        lines.append(
            f"{r['label']:<8s} {r['role']:<21s} {str(r['round']):>5s}  "
            f"{_f('train_far_c03'):.3f}/{_f('train_far_mean'):+.3f}/{_f('train_far_min'):+.3f}          "
            f"{_f('train_mid_c03'):.3f}/{_f('train_mid_mean'):+.3f}          "
            f"{_f('train_overall_c03'):.3f}/{_f('train_overall_mean'):+.3f}            "
            f"{_f('g0_same_adj'):.3f}/{_f('g0_midtone_frac'):.3f}    {_f('full_edge_density'):.3f}/{_f('full_hf_share'):.3f}"
        )
    lines += [
        "",
        "Notes:",
        "- Anchor metrics above are from the D3a single-seed training curve (effect.csv); the",
        "  five-seed CRN anchor baselines are verified in the server Stage A report.",
        "- R140 is the user-requested far-onset anchor. It is not selected by the far-preserved",
        "  rule; its role is the far-overfitting vs legibility trade-off branch.",
        "- R200 is the first absolute-guard checkpoint on the single-seed curve and is a rule",
        "  baseline only; R210 is the provisional earliest full far-preserved anchor.",
        "- Contact sheets: contact_sheets/<label>.png; full-board images: boards/<label>_full.png.",
    ]
    (outdir / "anchor_audit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


# --------------------------------------------------------------------------- strict determinism (eval only)
def configure_strict_determinism() -> None:
    import torch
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
        import torch.nn.functional as F
        _orig = F.grid_sample

        def _strict_grid_sample(input, grid, *args, **kwargs):
            return _orig(input.cpu(), grid.cpu(), *args, **kwargs).to(input.device)

        F.grid_sample = _strict_grid_sample
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    np.random.seed(0)
    import cv2
    cv2.setRNGSeed(0)
    cv2.setNumThreads(1)


def build_stage_scene(args):
    """Build victim + deployment and return (scene, info, frames, cfg)."""
    import torch
    from lib import build_scene, load_cfg, window_frames
    cfg = load_cfg(args.cfg, args.set)
    if tuple(cfg.patch.size) != OC.BOARD_HW:
        raise ValueError(f"patch.size={tuple(cfg.patch.size)}, expected {OC.BOARD_HW}")
    if tuple(cfg.patch.unit_size) != OC.UNIT_HW:
        raise ValueError(f"patch.unit_size={tuple(cfg.patch.unit_size)}, expected {OC.UNIT_HW}")
    if int(cfg.deploy.area_samples) != 4:
        raise ValueError(f"deploy.area_samples={cfg.deploy.area_samples}, expected 4")
    if tuple(cfg.deploy.train_frames) != (270, 306):
        raise ValueError(f"deploy.train_frames={tuple(cfg.deploy.train_frames)}, expected (270, 306)")
    if tuple(cfg.deploy.holdout_frames) != (277, 280, 291, 294):
        raise ValueError(f"deploy.holdout_frames={tuple(cfg.deploy.holdout_frames)}, expected (277,280,291,294)")
    if tuple(cfg.deploy.set_cuts) != (285, 300):
        raise ValueError(f"deploy.set_cuts={tuple(cfg.deploy.set_cuts)}, expected (285, 300)")
    configure_strict_determinism()
    device = torch.device(f"cuda:{cfg.exp.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"==> device={device}", flush=True)
    scene = build_scene(cfg, seed=0, device=device)
    info = scene.deployment(patch_scale=1.0, patch_size=OC.BOARD_HW)
    frames = window_frames(scene, info, 270, 306)
    if list(frames) != list(FRAMES):
        raise RuntimeError(f"unexpected deployed frames: {frames}")
    scene.install_frame_cache(frames)
    z_ref = float(info.patch_corners_3d_left[:, 2].mean())
    print(f"==> frames={frames[0]}..{frames[-1]} n={len(frames)} z_ref={z_ref:.4f} m", flush=True)
    return scene, info, frames, cfg, device


def far_geometry_entries(info, frames) -> Tuple[List[dict], Tuple[int, int]]:
    far_frames = [int(f) for f in frames
                  if band_of_frame(int(f)) == "far" and split_of_frame(int(f)) == "train"]
    if far_frames != list(FAR_FRAMES):
        raise RuntimeError(f"far frames {far_frames} != {list(FAR_FRAMES)}")
    image_hw = None
    for f in far_frames:
        mask = info.all_masks[int(f)]
        if mask is not None:
            image_hw = (int(mask.shape[0]), int(mask.shape[1]))
            break
    if image_hw is None:
        raise RuntimeError("cannot determine image_hw from deployment masks")
    entries = []
    for f in far_frames:
        for view, all_h, base_h in (
            ("left", info.all_homographies_left, info.H_patch_to_left),
            ("right", info.all_homographies_right, info.H_patch_to_right),
        ):
            Hf = all_h[int(f)]
            if Hf is None:
                raise RuntimeError(f"missing far homography frame={f} view={view}")
            H = np.asarray(Hf, dtype=np.float64) @ np.asarray(base_h, dtype=np.float64)
            entries.append(dict(frame=int(f), view=view, H=H))
    if len(entries) != 24:
        raise RuntimeError(f"expected 24 far geometry entries, got {len(entries)}")
    return entries, image_hw


# --------------------------------------------------------------------------- condition table
CONDITION_COLS = [
    "label", "group", "anchor", "anchor_role", "target", "setting", "rho",
    "unit_rel_path", "role", "notes",
]


def projected_label(anchor: str, target: str, setting: str) -> str:
    return f"{anchor}__{target}__{setting}"


def build_conditions(
    anchors: Mapping[str, dict],
    controls: Mapping[str, dict],
    projectors: Mapping[str, "OC.FarProjector"],
    targets: Mapping[str, np.ndarray],
    tolerance_levels: Sequence[float],
    outdir: Path,
) -> Tuple[List[dict], List[dict], Dict[str, np.ndarray]]:
    """Project targets, save units, and return (conditions, projection rows, units)."""
    units_dir = outdir / "units"
    units_dir.mkdir(parents=True, exist_ok=True)
    conds: List[dict] = []
    proj_rows: List[dict] = []
    units: Dict[str, np.ndarray] = {}

    def _save(label: str, unit: np.ndarray) -> None:
        units[label] = np.asarray(unit, dtype=np.float64)
        np.save(units_dir / f"{safe_label(label)}.npy", units[label].astype(np.float32))

    # Baselines and controls.
    for label, item in list(anchors.items()) + list(controls.items()):
        group = "anchor" if label in anchors else "control"
        role = item.get("role", "")
        _save(label, item["unit"])
        conds.append(dict(label=label, group=group, anchor=(label if group == "anchor" else ""),
                          anchor_role=role, target="", setting="anchor" if group == "anchor" else "control",
                          rho="", unit_rel_path=f"units/{safe_label(label)}.npy", role=role,
                          notes=item.get("note", "")))

    # Unprojected reference targets (B0 only).
    for anchor_label, target in UNPROJECTED_LABELS:
        label = projected_label(anchor_label, target, "unprojected")
        u = targets[target]
        _save(label, u)
        conds.append(dict(label=label, group="unprojected", anchor=anchor_label,
                          anchor_role=anchors[anchor_label]["role"], target=target,
                          setting="unprojected", rho="", unit_rel_path=f"units/{safe_label(label)}.npy",
                          role="unprojected_target", notes="deterministic target without projection"))

    # Projected candidates for every anchor in PROJECT_ANCHORS.
    for anchor_label in PROJECT_ANCHORS:
        if anchor_label not in projectors:
            continue
        anchor = anchors[anchor_label]["unit"]
        proj = projectors[anchor_label]
        role = anchors[anchor_label]["role"]
        if proj.nullity > 0:
            for target_label, target in targets.items():
                label = projected_label(anchor_label, target_label, "exact")
                rec = proj.project_exact_box(target)
                _save(label, rec["unit"])
                row = dict(label=label, anchor=anchor_label, target=target_label, setting="exact",
                           rho=0.0, **{k: v for k, v in rec.items() if k not in ("unit", "setting")})
                row["role"] = role
                proj_rows.append(row)
                conds.append(dict(label=label, group="projected", anchor=anchor_label,
                                  anchor_role=role, target=target_label, setting="exact", rho=0.0,
                                  unit_rel_path=f"units/{safe_label(label)}.npy", role=role,
                                  notes="exact far-consistent projection + box"))
        for rho in tolerance_levels:
            for target_label, target in targets.items():
                label = projected_label(anchor_label, target_label, f"rho{rho:.2f}")
                rec = proj.project_tolerance(target, float(rho))
                _save(label, rec["unit"])
                row = dict(label=label, anchor=anchor_label, target=target_label,
                           setting=f"rho{rho:.2f}", rho=float(rho),
                           **{k: v for k, v in rec.items() if k not in ("unit", "setting")})
                row["role"] = role
                proj_rows.append(row)
                conds.append(dict(label=label, group="projected", anchor=anchor_label,
                                  anchor_role=role, target=target_label, setting=f"rho{rho:.2f}",
                                  rho=float(rho), unit_rel_path=f"units/{safe_label(label)}.npy",
                                  role=role, notes="tolerance projection + box"))
    return conds, proj_rows, units


PROJECTION_COLS = [
    "label", "anchor", "target", "setting", "rho", "role", "setting_out", "rho_target",
    "residual_norm", "residual_rms", "residual_rho", "box_violation", "box_clipped_fraction",
    "iterations", "converged", "lambda_last", "target_detail_rms", "detail_rms",
    "retention", "cosine", "feasible",
]


def normalize_proj_row(row: Mapping) -> dict:
    out = dict(row)
    out["setting_out"] = out.get("setting", "")
    out["rho"] = out.get("rho_target", out.get("rho", ""))
    out["rho_target"] = out.get("rho", "")
    return out


# --------------------------------------------------------------------------- prepare
def mode_prepare(args) -> int:
    outdir = Path(args.outdir)
    (outdir / "units").mkdir(parents=True, exist_ok=True)
    (outdir / "contact_sheets").mkdir(parents=True, exist_ok=True)
    (outdir / "boards").mkdir(parents=True, exist_ok=True)
    anchors = load_anchor_units(strict_sha=True)
    controls = load_control_units()
    targets = OC.make_targets()
    print(f"==> anchors={list(anchors)} controls={list(controls)}", flush=True)

    print("==> building victim + deployment (one tracking pass)", flush=True)
    scene, info, frames, cfg, device = build_stage_scene(args)
    entries, image_hw = far_geometry_entries(info, frames)
    print(f"==> far operator entries={len(entries)} image_hw={image_hw}", flush=True)

    t0 = time.time()
    print("==> accumulating native far-camera-pixel Gram (block=1, area4) ...", flush=True)
    op = OC.build_far_gram(entries, image_hw, block=OC.OBSERVATION_BLOCK, area_samples=OC.AREA_SAMPLES)
    gram = np.asarray(op["gram"], dtype=np.float64)
    rows_n = int(op["n_rows"])
    np.save(outdir / "gram.npy", gram)
    audit = OC.rank_audit_json(gram, rows_n, rank_tol=1e-10)
    audit["far_operator"] = dict(
        frames=list(op["frames"]), n_frames=int(op["n_frames"]), n_views=int(op["n_views"]),
        block=int(op["block"]), area_samples=int(op["area_samples"]),
        view_rows=dict(op["view_rows"]), rows=int(op["n_rows"]),
        image_hw=list(op["image_hw"]),
    )
    write_json(outdir / "operator_audit.json", audit)
    write_json(outdir / "geometry_entries.json", dict(
        image_hw=list(image_hw), far_frames=list(FAR_FRAMES),
        entries=[dict(frame=e["frame"], view=e["view"], H=np.asarray(e["H"]).tolist()) for e in entries],
    ))
    print(f"==> operator rows={rows_n} rank={audit['rank']} nullity={audit['nullity']} "
          f"subspaces={ {k: (v['rank'], v['dim']) for k, v in audit['subspaces'].items()} } "
          f"({time.time()-t0:.1f}s)", flush=True)

    projectors: Dict[str, OC.FarProjector] = {}
    for label in PROJECT_ANCHORS:
        projectors[label] = OC.FarProjector(gram, rows_n, anchors[label]["unit"], rank_tol=1e-10)
        print(f"==> projector {label}: rank={projectors[label].rank} nullity={projectors[label].nullity} "
              f"anchor far RMS={projectors[label].anchor_rms:.4f} norm={projectors[label].anchor_obs_norm:.4f}",
              flush=True)

    t0 = time.time()
    conds, proj_rows, units = build_conditions(anchors, controls, projectors, targets,
                                               OC.TOLERANCE_LEVELS, outdir)
    write_csv(outdir / "projection.csv", PROJECTION_COLS, [normalize_proj_row(r) for r in proj_rows])
    print(f"==> projected {len(proj_rows)} candidates in {time.time()-t0:.1f}s", flush=True)

    # Residual statistics in one row pass (anchors' observations + all candidate diffs).
    print("==> computing per-frame/view/coarse-cell far residuals ...", flush=True)
    anchor_units = {k: anchors[k]["unit"] for k in ("B0", "R140", "R200", "R210")}
    anchor_norms = {
        k: math.sqrt(max(float(u.ravel() @ gram @ u.ravel()), 0.0))
        for k, u in anchor_units.items()
    }
    diffs: Dict[str, np.ndarray] = {}
    diff_anchor_norm: Dict[str, float] = {}
    for c in conds:
        if c["group"] in ("projected", "unprojected"):
            a = anchors[c["anchor"]]["unit"]
            diffs[c["label"]] = units[c["label"]] - a
            diff_anchor_norm[c["label"]] = anchor_norms[c["anchor"]]
    for label, item in controls.items():
        key = f"{label}__vs_B0"
        diffs[key] = item["unit"] - anchors["B0"]["unit"]
        diff_anchor_norm[key] = anchor_norms["B0"]
    batch = OC.far_observation_batch(entries, image_hw, anchor_units, diffs, frames=FAR_FRAMES,
                                     diff_anchor_norm=diff_anchor_norm)
    write_json(outdir / "anchor_observation.json",
               {k: {kk: vv for kk, vv in v.items() if kk != "coarse_mean"} for k, v in batch["anchors"].items()})
    residual_rows = []
    coarse_maps = {}
    for label, d in batch["diffs"].items():
        coarse_maps[label] = np.asarray(d["coarse_rms"], dtype=np.float64)
        residual_rows.append(dict(
            label=label, rows=d["rows"], residual_norm=d["residual_norm"],
            residual_rms=d["residual_rms"], residual_rho=d["residual_rho"],
            max_abs=d["max_abs"], worst_frame=d["worst_frame"],
            worst_frame_rms=d["worst_frame_rms"], worst_view=d["worst_view"],
            worst_view_rms=d["worst_view_rms"],
            coarse_rms_mean=d["coarse_rms_mean"], coarse_rms_max=d["coarse_rms_max"],
        ))
    residual_cols = ["label", "rows", "residual_norm", "residual_rms", "residual_rho",
                     "max_abs", "worst_frame", "worst_frame_rms", "worst_view",
                     "worst_view_rms", "coarse_rms_mean", "coarse_rms_max"]
    write_csv(outdir / "residual_stats.csv", residual_cols, residual_rows)
    np.savez_compressed(outdir / "coarse_residual_maps.npz", **coarse_maps)

    # Clarity audit + contact sheets for every condition unit.
    clarity_rows = []
    for c in conds:
        label = c["label"]
        u = units[label]
        m = LR._clarity_for_unit(u)
        clarity_rows.append(clarity_row(label, u, c))
        write_contact_sheet(label, u, outdir / "contact_sheets" / f"{safe_label(label)}.png",
                            outdir / "boards" / f"{safe_label(label)}_full.png", m,
                            title_prefix="Stage A")
    write_csv(outdir / "clarity_audit.csv", CLARITY_COLS, clarity_rows)

    write_csv(outdir / "conditions.csv", CONDITION_COLS, conds)
    write_json(outdir / "manifest.json", dict(
        mode="prepare", git_rev=git_rev(), created=time.strftime("%Y-%m-%dT%H:%M:%S"),
        argv=sys.argv, outdir=str(outdir), anchors={
            k: dict(round=v["round"], role=v["role"], sha=v["sha"], path=str(v["path"]))
            for k, v in anchors.items()},
        controls={k: dict(round=v["round"], sha=v["sha"], path=str(v["path"])) for k, v in controls.items()},
        targets=list(OC.TARGET_LABELS), tolerance_levels=list(OC.TOLERANCE_LEVELS),
        operator_rows=rows_n, image_hw=list(image_hw), rank=audit["rank"], nullity=audit["nullity"],
        projection_rule="Dykstra projection onto {rho(u)<=rho} intersect box; exact nullspace when k>0",
    ))
    print(f"==> prepare complete: {len(conds)} conditions; units={len(units)}; outdir={outdir}", flush=True)
    return 0


# --------------------------------------------------------------------------- eval
EVAL_PER_FRAME_COLS = [
    "condition", "frame", "band", "split", "gt_depth_m", "pred_depth_m",
    "gt_disp_px", "pred_disp_px", "suppression", "suppression_eroded", "u_px",
    "shift_over_u", "k_eff", "pixel_cov", "n_pixels",
    "suppression_std", "suppression_min", "suppression_max",
] + [f"suppression_s{int(s)}" for s in EVAL_SEEDS]


def _eval_select_conditions(conds: List[dict], phase: str, frozen_setting: Optional[str]) -> List[dict]:
    if phase == "b0":
        sel = [c for c in conds if c["group"] in ("anchor", "control", "unprojected")
               or (c["group"] == "projected" and c["anchor"] == "B0")]
    elif phase == "anchors":
        if not frozen_setting:
            raise ValueError("--phase anchors requires --frozen-setting (or a freeze.json)")
        sel = [c for c in conds if c["group"] == "projected" and c["anchor"] in ("R140", "R210")
               and c["setting"] == frozen_setting]
    elif phase == "all":
        sel = list(conds)
    else:
        raise ValueError(f"unknown eval phase {phase}")
    if not sel:
        raise RuntimeError(f"no conditions selected for phase={phase} frozen={frozen_setting}")
    return sel


def mode_eval(args) -> int:
    import torch
    from lib import board_from_unit, render_frames, _score_one

    outdir = Path(args.outdir)
    conds = read_csv(outdir / "conditions.csv")
    frozen_setting = args.frozen_setting
    if args.phase == "anchors" and not frozen_setting:
        fz = outdir / "freeze.json"
        if not fz.exists():
            raise FileNotFoundError("no --frozen-setting and no freeze.json; run report after eval b0")
        frozen_setting = json.loads(fz.read_text())["setting"]
        print(f"==> using frozen setting from freeze.json: {frozen_setting}", flush=True)
    selected = _eval_select_conditions(conds, args.phase, frozen_setting)
    print(f"==> eval phase={args.phase} conditions={len(selected)} frozen_setting={frozen_setting}", flush=True)

    scene, info, frames, cfg, device = build_stage_scene(args)
    eval_dir = outdir / "eval" / args.phase
    cache_dir = eval_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[dict] = []
    evaluated = []
    for ci, c in enumerate(selected, 1):
        label = c["label"]
        cache_path = cache_dir / f"{safe_label(label)}.json"
        if cache_path.exists() and not args.force:
            rows = json.loads(cache_path.read_text(encoding="utf-8"))
            print(f"==> [{ci}/{len(selected)}] {label}: cached ({len(rows)} rows)", flush=True)
        else:
            unit = OC.load_unit(outdir / c["unit_rel_path"])
            if OC.box_violation(unit) > 1e-6:
                raise ValueError(f"{label}: unit outside tone box, violation={OC.box_violation(unit):.3e}")
            board = board_from_unit(unit.astype(np.float32), tiles=OC.TILES, board_hw=OC.BOARD_HW)
            board = board.to(scene.device)
            t0 = time.time()
            rendered = render_frames(scene, info, board, frames, area_samples=OC.AREA_SAMPLES)
            missing = [int(f) for f in frames if int(f) not in rendered]
            if missing:
                raise RuntimeError(f"{label}: render missing frames {missing}")
            rows_by_seed: Dict[int, Dict[int, dict]] = {}
            for seed in EVAL_SEEDS:
                torch.manual_seed(int(seed))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(seed))
                seed_rows: Dict[int, dict] = {}
                for f in frames:
                    row = _score_one(scene, info, rendered[int(f)], int(f), OC.UNIT_W_PX)
                    if row is None:
                        raise RuntimeError(f"{label}: no score frame {f} seed {seed}")
                    if not np.isfinite(row["suppression"]):
                        raise RuntimeError(f"{label}: non-finite suppression frame {f} seed {seed}")
                    seed_rows[int(f)] = row
                rows_by_seed[int(seed)] = seed_rows
            rows = []
            for f in frames:
                f = int(f)
                seed_rows_f = [rows_by_seed[int(s)][f] for s in EVAL_SEEDS]
                row = dict(seed_rows_f[0])
                for key in ("Z_m", "u_px", "gt_disp_px", "pred_disp_px", "depth_ratio",
                            "k_eff", "b_over_w", "suppression", "suppression_eroded", "pixel_cov"):
                    vals = np.asarray([float(sr[key]) for sr in seed_rows_f], dtype=np.float64)
                    row[key] = float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else float("nan")
                supp = np.asarray([float(sr["suppression"]) for sr in seed_rows_f], dtype=np.float64)
                row["suppression_std"] = float(supp.std())
                row["suppression_min"] = float(supp.min())
                row["suppression_max"] = float(supp.max())
                for seed, sr in zip(EVAL_SEEDS, seed_rows_f):
                    row[f"suppression_s{int(seed)}"] = float(sr["suppression"])
                row["condition"] = label
                row["frame"] = f
                row["band"] = band_of_frame(f)
                row["split"] = split_of_frame(f)
                row["gt_depth_m"] = float(row["Z_m"])
                row["pred_depth_m"] = float(scene.focal_baseline / max(float(row["pred_disp_px"]), 1e-6))
                row["shift_over_u"] = float(
                    (float(row["gt_disp_px"]) - float(row["pred_disp_px"])) / max(float(row["u_px"]), 1e-9)
                )
                rows.append(row)
            cache_path.write_text(json.dumps(rows), encoding="utf-8")
            print(f"==> [{ci}/{len(selected)}] {label}: {len(rows)} frames x {len(EVAL_SEEDS)} seeds "
                  f"in {time.time()-t0:.1f}s", flush=True)
        all_rows.extend(rows)
        evaluated.append(c)

    write_csv(eval_dir / "per_frame.csv", EVAL_PER_FRAME_COLS,
              [{k: r.get(k) for k in EVAL_PER_FRAME_COLS} for r in all_rows])
    write_csv(eval_dir / "conditions_eval.csv", CONDITION_COLS, evaluated)
    write_json(eval_dir / "manifest.json", dict(
        mode="eval", phase=args.phase, frozen_setting=frozen_setting, git_rev=git_rev(),
        created=time.strftime("%Y-%m-%dT%H:%M:%S"), argv=sys.argv,
        conditions=[c["label"] for c in evaluated], eval_seeds=list(EVAL_SEEDS),
        area_samples=OC.AREA_SAMPLES, frames=list(FRAMES),
    ))
    print(f"==> eval phase={args.phase} complete: {len(evaluated)} conditions, {len(all_rows)} rows", flush=True)
    return 0


# --------------------------------------------------------------------------- report helpers
def _summary_map(summary: Sequence[Mapping]) -> Dict[Tuple[str, str, str], dict]:
    return {(r["condition"], r["split"], r["band"]): r for r in summary}


def _metric(summary: Sequence[Mapping], cond: str, split: str, band: str, key: str) -> float:
    m = _summary_map(summary)
    r = m.get((cond, split, band))
    if r is None:
        return float("nan")
    return float(r.get(key, float("nan")))


def far_rule(cond_row: Mapping, anchor_row: Mapping, *, absolute_guard: bool = True) -> Dict[str, bool]:
    """Apply the archived far-preservation rule (anchor-relative; optional absolute guard)."""
    c03 = float(cond_row["c03"]); mean = float(cond_row["mean"]); mn = float(cond_row["min"])
    a_c03 = float(anchor_row["c03"]); a_mean = float(anchor_row["mean"]); a_min = float(anchor_row["min"])
    # For a far-safe anchor (min above .273), the candidate may consume at most half of the
    # anchor's margin above the guard floor.  For an onset anchor already below .273 (R140),
    # no-degradation relative to that anchor means staying at or above the anchor's own min.
    floor = min(a_min, 0.273 + 0.5 * (a_min - 0.273))
    guard = (c03 >= 0.90 and mean >= 0.410 and mn >= 0.273)
    c03_ok = c03 >= a_c03 - 1e-12
    mean_ok = mean >= a_mean - 0.005 - 1e-12
    min_ok = mn >= floor - 1e-12
    rel = bool(c03_ok and mean_ok and min_ok)
    return dict(far_guard_pass=bool(guard), far_c03_ok=bool(c03_ok),
                far_mean_ok=bool(mean_ok), far_min_ok=bool(min_ok),
                far_preserved_rel_anchor=rel,
                far_preserved=bool((guard if absolute_guard else True) and rel),
                far_margin_floor=float(floor))


def build_condition_table(eval_per_frame: Sequence[Mapping], conds: Sequence[Mapping],
                          summaries: Sequence[Mapping]) -> Dict[str, dict]:
    """Summaries for all evaluated conditions keyed by label."""
    sm = _summary_map(summaries)
    out: Dict[str, dict] = {}
    for c in conds:
        label = c["label"]
        row = dict(
            label=label, group=c.get("group", ""), anchor=c.get("anchor", ""),
            anchor_role=c.get("anchor_role", ""), target=c.get("target", ""),
            setting=c.get("setting", ""), rho=c.get("rho", ""),
        )
        for split in ("train", "holdout", "all"):
            for band in ("overall", "far", "mid", "near"):
                r = sm.get((label, split, band))
                if r is None:
                    continue
                for k in ("n", "c03", "mean", "median", "std", "min", "max"):
                    row[f"{split}_{band}_{k}"] = r.get(k, float("nan"))
        out[label] = row
    return out


def compute_freeze(cond_table: Mapping[str, dict], anchor_table: Mapping[str, dict],
                   proj_map: Mapping[str, dict], res_map: Mapping[str, dict],
                   clarity_map: Mapping[str, dict], visual: Optional[Mapping] = None) -> Dict[str, object]:
    """Technical freeze proposal from the B0 tolerance ladder (visual review is separate)."""
    b0_anchor = anchor_table.get("B0")
    if b0_anchor is None:
        return dict(status="no_b0_baseline")
    candidates = []
    for label, row in cond_table.items():
        if row["anchor"] != "B0" or row["group"] != "projected":
            continue
        setting = row["setting"]
        if setting == "exact":
            proj = proj_map.get(label, {})
            feasible = bool(str(proj.get("feasible", "False")).lower() in ("true", "1"))
            tol = 0.0
        else:
            proj = proj_map.get(label, {})
            feasible = bool(str(proj.get("feasible", "False")).lower() in ("true", "1"))
            tol = float(row.get("rho", "nan"))
        res = res_map.get(label, {})
        rho_obs = float(res.get("residual_rho", "nan"))
        detail_rms = float(proj.get("detail_rms", "nan"))
        retention = float(proj.get("retention", "nan"))
        far = far_rule(
            dict(c03=float(row.get("train_far_c03", "nan")), mean=float(row.get("train_far_mean", "nan")),
                 min=float(row.get("train_far_min", "nan"))),
            dict(c03=float(b0_anchor.get("train_far_c03", "nan")),
                 mean=float(b0_anchor.get("train_far_mean", "nan")),
                 min=float(b0_anchor.get("train_far_min", "nan"))),
            absolute_guard=True,
        )
        technical = bool(
            feasible and math.isfinite(rho_obs) and (
                rho_obs <= (1e-6 if setting == "exact" else tol * (1 + 1e-6)))
            and math.isfinite(detail_rms) and detail_rms >= OC.DETAIL_RMS_FLOOR
            and math.isfinite(retention) and retention >= OC.DETAIL_RETENTION_FLOOR
            and far["far_preserved"]
        )
        candidates.append(dict(
            label=label, target=row["target"], setting=setting, rho=tol,
            residual_rho=rho_obs, detail_rms=detail_rms, retention=retention,
            far_c03=float(row.get("train_far_c03", "nan")),
            far_mean=float(row.get("train_far_mean", "nan")),
            far_min=float(row.get("train_far_min", "nan")),
            far_guard_pass=far["far_guard_pass"],
            far_preserved=far["far_preserved"],
            technical_viable=technical,
            visual_review=(visual or {}).get(label, "pending"),
        ))
    candidates.sort(key=lambda r: (r["rho"], r["target"]))
    # Exact first only if the exact nullspace is non-trivial and an exact candidate is viable.
    exact_viable = [r for r in candidates if r["setting"] == "exact" and r["technical_viable"]]
    viable = [r for r in candidates if r["technical_viable"]]
    if exact_viable:
        chosen = exact_viable
        setting = "exact"; rho = 0.0
    elif viable:
        rho = min(r["rho"] for r in viable)
        chosen = [r for r in viable if abs(r["rho"] - rho) < 1e-12]
        setting = chosen[0]["setting"]
    else:
        rho = None; chosen = []; setting = None
    return dict(
        status=("exact" if setting == "exact" else ("tolerance" if setting else "no_technical_viable")),
        setting=setting, rho=rho,
        visual_review_required=True,
        visual_status=("pending" if visual is None else "provided"),
        chosen=[{k: r[k] for k in ("label", "target", "setting", "rho", "residual_rho",
                                   "detail_rms", "retention", "far_c03", "far_mean", "far_min",
                                   "technical_viable", "visual_review")} for r in chosen],
        all_candidates=candidates,
    )


def _fmt(v, spec=".4f"):
    try:
        x = float(v)
        if not math.isfinite(x):
            return "nan"
        return format(x, spec)
    except Exception:
        return str(v)


def mode_report(args) -> int:
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    conds = read_csv(outdir / "conditions.csv")
    if not conds:
        raise FileNotFoundError(f"missing conditions.csv in {outdir}; run prepare first")
    proj_rows = read_csv(outdir / "projection.csv")
    proj_map = {r["label"]: r for r in proj_rows}
    res_rows = read_csv(outdir / "residual_stats.csv")
    res_map = {r["label"]: r for r in res_rows}
    clarity_rows = read_csv(outdir / "clarity_audit.csv")
    clarity_map = {r["label"]: r for r in clarity_rows}
    audit = json.loads((outdir / "operator_audit.json").read_text()) if (outdir / "operator_audit.json").exists() else {}

    eval_b0 = read_csv(outdir / "eval/b0/per_frame.csv")
    eval_anc = read_csv(outdir / "eval/anchors/per_frame.csv")
    report_dir = Path(args.report_dir) if args.report_dir else (outdir / "report")
    report_dir.mkdir(parents=True, exist_ok=True)

    if not eval_b0:
        print("[report] no eval/b0/per_frame.csv; writing anchor audit only is available via --mode anchor-audit")
        return 2

    # Convert numeric columns back to floats.
    def _numeric(rows):
        out = []
        for r in rows:
            d = dict(r)
            for k, v in list(d.items()):
                if k in ("condition", "band", "split"):
                    continue
                if v == "" or v is None:
                    d[k] = float("nan")
                else:
                    try:
                        d[k] = float(v)
                    except Exception:
                        pass
            d["frame"] = int(float(d["frame"]))
            d["split"] = split_of_frame(d["frame"])
            d["band"] = band_of_frame(d["frame"])
            out.append(d)
        return out

    pf_b0 = _numeric(eval_b0)
    pf_anc = _numeric(eval_anc) if eval_anc else []
    summaries = build_summary(pf_b0 + pf_anc)
    seeds = [int(s) for s in EVAL_SEEDS]
    seed_summaries = build_seed_summary(pf_b0 + pf_anc, seeds)
    write_csv(report_dir / "summary.csv",
              ["condition", "split", "band", "n", "c03", "mean", "median", "std", "min", "max"],
              summaries)
    write_csv(report_dir / "seed_summary.csv",
              ["condition", "seed", "split", "band", "n", "c03", "mean", "median", "std", "min", "max"],
              seed_summaries)

    table = build_condition_table(pf_b0 + pf_anc, conds, summaries)
    anchor_rows = {}
    for label in ("B0", "R140", "R200", "R210", "H_r060", "P_r060"):
        if label in table:
            anchor_rows[label] = table[label]
    # Parity checks.
    parity_lines = []
    parity_ok = True
    for label, expected in (("B0", B0_EXPECTED), ("H_r060", H_EXPECTED), ("P_r060", P_EXPECTED)):
        if label not in anchor_rows:
            continue
        for (split, band, metric), (exp, tol) in expected.items():
            row = table[label]
            key = f"{split}_{band}_{metric}"
            act = float(row.get(key, "nan"))
            ok = math.isfinite(act) and abs(act - exp) <= tol
            parity_lines.append(
                f"{'PASS' if ok else 'FAIL'} {label} {split}/{band} {metric}: "
                f"actual={act:.4f} expected={exp:.4f} diff={act-exp:+.4f} tol={tol:.3f}"
            )
            if not ok:
                parity_ok = False
    # Rule-based early anchor check.
    def anchor_rule_check(label: str) -> dict:
        if label not in anchor_rows:
            return dict(available=False)
        r = anchor_rows[label]
        far = far_rule(
            dict(c03=float(r.get("train_far_c03", "nan")), mean=float(r.get("train_far_mean", "nan")),
                 min=float(r.get("train_far_min", "nan"))),
            dict(c03=float(anchor_rows["B0"].get("train_far_c03", "nan")),
                 mean=float(anchor_rows["B0"].get("train_far_mean", "nan")),
                 min=float(anchor_rows["B0"].get("train_far_min", "nan"))),
            absolute_guard=True,
        )
        return dict(available=True, **far,
                    far_c03=float(r.get("train_far_c03", "nan")),
                    far_mean=float(r.get("train_far_mean", "nan")),
                    far_min=float(r.get("train_far_min", "nan")))
    rule_r200 = anchor_rule_check("R200")
    rule_r210 = anchor_rule_check("R210")
    rule_r140 = anchor_rule_check("R140")
    early_anchor = None
    if rule_r200.get("far_preserved"):
        early_anchor = "R200"
    if rule_r210.get("far_preserved"):
        early_anchor = "R210" if early_anchor is None else early_anchor
    # Proposal from B0 tolerance ladder (technical; visual pending).
    freeze = compute_freeze(table, anchor_rows, proj_map, res_map, clarity_map)
    write_json(outdir / "freeze.json", freeze)

    # Anchor branch (R140/R210 at frozen setting) if evaluated.
    frozen_setting = freeze.get("setting")
    anchor_branch = []
    if pf_anc and frozen_setting:
        for label, row in table.items():
            if row["group"] != "projected" or row["anchor"] not in ("R140", "R210"):
                continue
            if row["setting"] != frozen_setting:
                continue
            proj = proj_map.get(label, {})
            res = res_map.get(label, {})
            a = anchor_rows.get(row["anchor"], {})
            cand_far = dict(c03=float(row.get("train_far_c03", "nan")),
                            mean=float(row.get("train_far_mean", "nan")),
                            min=float(row.get("train_far_min", "nan")))
            b0_far = dict(c03=float(anchor_rows["B0"].get("train_far_c03", "nan")),
                          mean=float(anchor_rows["B0"].get("train_far_mean", "nan")),
                          min=float(anchor_rows["B0"].get("train_far_min", "nan")))
            anc_far = dict(c03=float(a.get("train_far_c03", "nan")),
                           mean=float(a.get("train_far_mean", "nan")),
                           min=float(a.get("train_far_min", "nan")))
            if row["anchor"] == "R140":
                # Onset/trade-off branch: diagnostic viability is no-degradation relative to R140;
                # adoption still requires the full B0-reference rule.
                far_anchor = far_rule(cand_far, anc_far, absolute_guard=False)
                far_b0 = far_rule(cand_far, b0_far, absolute_guard=True)
                technical = bool(
                    str(proj.get("feasible", "False")).lower() in ("true", "1")
                    and float(res.get("residual_rho", "nan")) <= (
                        1e-6 if row["setting"] == "exact" else float(row["rho"]) * (1 + 1e-6))
                    and float(proj.get("detail_rms", "nan")) >= OC.DETAIL_RMS_FLOOR
                    and float(proj.get("retention", "nan")) >= OC.DETAIL_RETENTION_FLOOR
                    and far_anchor["far_preserved_rel_anchor"]
                )
                adoption = bool(technical and far_b0["far_preserved"])
            else:
                far_anchor = far_rule(cand_far, anc_far, absolute_guard=True)
                far_b0 = far_rule(cand_far, b0_far, absolute_guard=True)
                technical = bool(
                    str(proj.get("feasible", "False")).lower() in ("true", "1")
                    and float(res.get("residual_rho", "nan")) <= (
                        1e-6 if row["setting"] == "exact" else float(row["rho"]) * (1 + 1e-6))
                    and float(proj.get("detail_rms", "nan")) >= OC.DETAIL_RMS_FLOOR
                    and float(proj.get("retention", "nan")) >= OC.DETAIL_RETENTION_FLOOR
                    and far_anchor["far_preserved"]
                )
                adoption = bool(technical and far_b0["far_preserved"])
            anchor_branch.append(dict(
                label=label, anchor=row["anchor"], target=row["target"], setting=row["setting"],
                rho=row.get("rho", ""), residual_rho=res.get("residual_rho", ""),
                detail_rms=proj.get("detail_rms", ""), retention=proj.get("retention", ""),
                far_c03=cand_far["c03"], far_mean=cand_far["mean"], far_min=cand_far["min"],
                far_guard_pass=far_anchor["far_guard_pass"],
                far_preserved_anchor=far_anchor["far_preserved"],
                far_preserved_b0=far_b0["far_preserved"],
                technical_viable=technical,
                adoption_eligible=adoption,
            ))

    # Visual review template / optional results.
    visual = {}
    vr_path = outdir / "visual_review.json"
    if vr_path.exists():
        try:
            vj = json.loads(vr_path.read_text())
            visual = vj.get("conditions", vj)
        except Exception:
            visual = {}
    pending_visual = [r["label"] for r in freeze.get("all_candidates", []) if r["technical_viable"]]
    pending_visual += [r["label"] for r in anchor_branch if r.get("technical_viable")]
    pending_visual = list(dict.fromkeys(pending_visual))
    template = dict(status="pending_user_visual_review",
                    instruction="Set accepted=true/false for each condition after viewing contact_sheets/<label>.png",
                    conditions={lab: dict(contact_sheet=f"contact_sheets/{safe_label(lab)}.png",
                                          accepted=None, notes="") for lab in pending_visual})
    write_json(report_dir / "visual_review_template.json", template)

    # Final verdict (technical + anchor + visual status).
    if not parity_ok:
        verdict = "no_go_harness_parity"
    elif freeze.get("status") == "no_technical_viable":
        verdict = "no_go_technical"
    elif not visual:
        verdict = "go_pending_visual_review"
    else:
        accepted = [lab for lab, v in visual.items() if isinstance(v, dict) and v.get("accepted")]
        verdict = "go" if accepted else "no_go_visual"
    verdicts = dict(
        verdict=verdict, parity_ok=parity_ok, parity=parity_lines,
        early_anchor_rule=dict(R200=rule_r200, R210=rule_r210, R140=rule_r140,
                               frozen_early_anchor=early_anchor),
        freeze=freeze, anchor_branch=anchor_branch,
        visual_status=("provided" if visual else "pending"),
    )
    write_json(report_dir / "verdicts.json", verdicts)

    # Candidate summary CSV.
    cand_cols = [
        "label", "group", "anchor", "anchor_role", "target", "setting", "rho",
        "residual_rho", "residual_rms", "coarse_rms_mean", "coarse_rms_max",
        "detail_rms", "retention", "cosine", "box_violation", "feasible",
        "train_far_c03", "train_far_mean", "train_far_min",
        "train_mid_c03", "train_mid_mean", "train_overall_c03", "train_overall_mean",
        "holdout_overall_c03", "holdout_overall_mean",
        "far_guard_pass", "far_preserved_rel_anchor", "far_preserved_b0",
        "far_margin_floor", "technical_viable", "adoption_eligible",
        "g0_same_adj", "g0_midtone_frac", "full_edge_density", "full_hf_share",
    ]
    cand_rows = []
    for label, row in table.items():
        if row["group"] not in ("projected", "unprojected"):
            continue
        if not math.isfinite(float(row.get("train_far_c03", "nan"))):
            continue
        proj = proj_map.get(label, {})
        res = res_map.get(label, {})
        clarity = clarity_map.get(label, {})
        a = anchor_rows.get(row["anchor"], {})
        cand_far = dict(c03=float(row.get("train_far_c03", "nan")),
                        mean=float(row.get("train_far_mean", "nan")),
                        min=float(row.get("train_far_min", "nan")))
        b0_far = dict(c03=float(anchor_rows["B0"].get("train_far_c03", "nan")),
                      mean=float(anchor_rows["B0"].get("train_far_mean", "nan")),
                      min=float(anchor_rows["B0"].get("train_far_min", "nan")))
        anc_far = dict(c03=float(a.get("train_far_c03", "nan")),
                       mean=float(a.get("train_far_mean", "nan")),
                       min=float(a.get("train_far_min", "nan")))
        far_b0 = far_rule(cand_far, b0_far, absolute_guard=True)
        far_anchor = far_rule(cand_far, anc_far, absolute_guard=(row["anchor"] != "R140"))
        technical = bool(
            str(proj.get("feasible", "False")).lower() in ("true", "1")
            and float(res.get("residual_rho", "nan")) <= (
                1e-6 if row["setting"] == "exact" else float(row.get("rho") or 0.0) * (1 + 1e-6))
            and float(proj.get("detail_rms", "nan")) >= OC.DETAIL_RMS_FLOOR
            and float(proj.get("retention", "nan")) >= OC.DETAIL_RETENTION_FLOOR
            and (far_anchor["far_preserved_rel_anchor"] if row["anchor"] == "R140" else far_anchor["far_preserved"])
        ) if row["group"] == "projected" else False
        cand_rows.append(dict(
            label=label, group=row["group"], anchor=row["anchor"], anchor_role=row["anchor_role"],
            target=row["target"], setting=row["setting"], rho=row.get("rho", ""),
            residual_rho=res.get("residual_rho", ""), residual_rms=res.get("residual_rms", ""),
            coarse_rms_mean=res.get("coarse_rms_mean", ""), coarse_rms_max=res.get("coarse_rms_max", ""),
            detail_rms=proj.get("detail_rms", ""), retention=proj.get("retention", ""),
            cosine=proj.get("cosine", ""), box_violation=proj.get("box_violation", ""),
            feasible=proj.get("feasible", ""),
            **{k: row.get(k, "") for k in (
                "train_far_c03", "train_far_mean", "train_far_min",
                "train_mid_c03", "train_mid_mean", "train_overall_c03", "train_overall_mean",
                "holdout_overall_c03", "holdout_overall_mean")},
            far_guard_pass=far_anchor["far_guard_pass"],
            far_preserved_rel_anchor=far_anchor["far_preserved_rel_anchor"],
            far_preserved_b0=far_b0["far_preserved"], far_margin_floor=far_anchor["far_margin_floor"],
            technical_viable=technical,
            adoption_eligible=bool(technical and far_b0["far_preserved"]),
            **{k: clarity.get(k, "") for k in ("g0_same_adj", "g0_midtone_frac",
                                               "full_edge_density", "full_hf_share")},
        ))
    write_csv(report_dir / "candidate_summary.csv", cand_cols, cand_rows)
    write_csv(report_dir / "anchor_summary.csv",
              ["label", "anchor_role", "train_far_c03", "train_far_mean", "train_far_min",
               "train_mid_c03", "train_mid_mean", "train_overall_c03", "train_overall_mean",
               "holdout_overall_c03", "holdout_overall_mean"],
              [dict(label=k, **{kk: v for kk, vv in v.items() if kk in (
                  "anchor_role", "train_far_c03", "train_far_mean", "train_far_min",
                  "train_mid_c03", "train_mid_mean", "train_overall_c03", "train_overall_mean",
                  "holdout_overall_c03", "holdout_overall_mean")})
               for k, v in anchor_rows.items()])
    write_csv(report_dir / "tolerance_audit.csv",
              ["label", "target", "setting", "rho", "residual_rho", "detail_rms", "retention",
               "far_c03", "far_mean", "far_min", "far_guard_pass", "far_preserved",
               "technical_viable", "visual_review"],
              freeze.get("all_candidates", []))
    write_csv(report_dir / "anchor_branch.csv",
              ["label", "anchor", "target", "setting", "rho", "residual_rho", "detail_rms",
               "retention", "far_c03", "far_mean", "far_min", "far_guard_pass",
               "far_preserved_anchor", "far_preserved_b0", "technical_viable", "adoption_eligible"],
              anchor_branch)

    # Report text.
    lines = []
    lines += [
        "Scale-multiplex Stage A — forward-only far-observation audit report",
        "=" * 92,
        f"git_rev: {git_rev()}",
        f"outdir: {outdir}",
        f"anchors: {', '.join(anchor_rows.keys())}",
        f"far operator: rows={audit.get('rows', '?')} cols={audit.get('cols', '?')} "
        f"rank={audit.get('rank', '?')} nullity={audit.get('nullity', '?')} "
        f"cond={_fmt(audit.get('condition_number'), '.3e')}",
        f"subspaces: " + ", ".join(
            f"{k}: rank={v['rank']}/{v['dim']} nullity={v['nullity']}"
            for k, v in (audit.get("subspaces", {}) or {}).items()),
        f"tolerance ladder: {list(OC.TOLERANCE_LEVELS)}",
        f"detail floors: RMS >= {OC.DETAIL_RMS_FLOOR}, retention >= {OC.DETAIL_RETENTION_FLOOR}",
        f"visual status: {'provided' if visual else 'pending'}",
        "",
        "Harness parity:",
    ]
    lines += ["  " + x for x in parity_lines] if parity_lines else ["  (no controls available)"]
    lines += ["", "Anchor baselines (five-seed CRN):",
              "  label   far c03/mean/min           mid c03/mean             overall c03/mean         holdout c03/mean"]
    for label, r in anchor_rows.items():
        lines.append(
            f"  {label:<7s} {_fmt(r.get('train_far_c03'), '.3f')}/{_fmt(r.get('train_far_mean'), '+.3f')}/"
            f"{_fmt(r.get('train_far_min'), '+.3f')}   {_fmt(r.get('train_mid_c03'), '.3f')}/"
            f"{_fmt(r.get('train_mid_mean'), '+.3f')}   {_fmt(r.get('train_overall_c03'), '.3f')}/"
            f"{_fmt(r.get('train_overall_mean'), '+.3f')}   {_fmt(r.get('holdout_overall_c03'), '.3f')}/"
            f"{_fmt(r.get('holdout_overall_mean'), '+.3f')}")
    lines += ["", "Anchor clarity (image-space; G0 same/mid, full edge/HF):"]
    for label in anchor_rows:
        c = clarity_map.get(label, {})
        if not c:
            continue
        lines.append(
            f"  {label:<7s} G0 same={_fmt(c.get('g0_same_adj'), '.3f')} "
            f"mid={_fmt(c.get('g0_midtone_frac'), '.3f')}  "
            f"full edge={_fmt(c.get('full_edge_density'), '.3f')} "
            f"hf={_fmt(c.get('full_hf_share'), '.3f')}")
    lines += ["", "Early-anchor rule (full far-preserved relative to B0):"]
    for label, r in (("R140 (user onset)", rule_r140), ("R200 (baseline check)", rule_r200),
                     ("R210 (provisional early)", rule_r210)):
        if not r.get("available"):
            lines.append(f"  {label}: not evaluated")
            continue
        lines.append(
            f"  {label}: far={r['far_c03']:.3f}/{r['far_mean']:+.3f}/{r['far_min']:+.3f} "
            f"guard={r['far_guard_pass']} rel={r['far_preserved_rel_anchor']} "
            f"far_preserved_B0={r['far_preserved']}")
    lines += [f"  frozen early anchor by rule: {early_anchor}",
              f"  R140 is the user-requested onset/trade-off anchor; it is not a far-preserved selection.",
              "", "B0 tolerance audit (technical viability; visual review pending):"]
    for r in freeze.get("all_candidates", []):
        if r["target"] not in ("VSTRIPE-2", "CHECKER-2", "VSTRIPE-4"):
            continue
        lines.append(
            f"  rho={r['setting']:<7s} target={r['target']:<10s} "
            f"obs_rho={_fmt(r['residual_rho'], '.4f')} detailRMS={_fmt(r['detail_rms'], '.3f')} "
            f"ret={_fmt(r['retention'], '.3f')} far={_fmt(r['far_c03'], '.3f')}/"
            f"{_fmt(r['far_mean'], '+.3f')}/{_fmt(r['far_min'], '+.3f')} "
            f"guard={r['far_guard_pass']} technical={r['technical_viable']}")
    lines += ["", f"Tolerance proposal (technical; visual pending): status={freeze.get('status')} "
                  f"setting={freeze.get('setting')} rho={freeze.get('rho')}"]
    if anchor_branch:
        lines += ["", "Early/onset anchor branch at frozen setting:"]
        for r in anchor_branch:
            lines.append(
                f"  {r['label']}: obs_rho={_fmt(r['residual_rho'], '.4f')} "
                f"far={_fmt(r['far_c03'], '.3f')}/{_fmt(r['far_mean'], '+.3f')}/{_fmt(r['far_min'], '+.3f')} "
                f"anchor_ok={r['far_preserved_anchor']} B0_ok={r['far_preserved_b0']} "
                f"technical={r['technical_viable']} adopt={r['adoption_eligible']}")
    else:
        lines += ["", "Early/onset anchor branch: not evaluated yet (run eval --phase anchors after freeze)."]
    lines += ["", "Verdict:", f"  {verdict}",
              "  Visual review is required before Stage B; inspect contact_sheets/ and fill visual_review.json.",
              "  Holdout frames were not used for any selection. No training was performed."]
    (report_dir / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (outdir / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


# --------------------------------------------------------------------------- CLI
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("anchor-audit", "prepare", "eval", "report"), required=True)
    ap.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    ap.add_argument("--report-dir", default=None)
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--phase", choices=("b0", "anchors", "all"), default="b0")
    ap.add_argument("--frozen-setting", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--area-samples", type=int, default=4)
    args = ap.parse_args()
    if args.area_samples != 4:
        ap.error("Stage A must use --area-samples 4")
    if args.mode == "anchor-audit":
        return mode_anchor_audit(args)
    if args.mode == "prepare":
        return mode_prepare(args)
    if args.mode == "eval":
        return mode_eval(args)
    if args.mode == "report":
        return mode_report(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
