#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""High-legibility scale multiplex — Stage 0 forward-only audit and K-tone tests.

Protocol: docs/scale_multiplex/d2/legibility_stage0_route1_protocol.md (v1)

Stage 0 compares, under the SAME faithful evaluator as H/P (area4, strict deterministic
DeepPruner, five CRN evaluation seeds):

  originals:  B0_zero, H r040, H r060, P r060
  transforms: B0-G0-K2, B0-G0-K3, H-B1-K2, H-B1-K3   (deterministic cell-level 1D k-means)

It writes a clarity audit (G0 8x9, B1 16x18, full 32x45), contact sheets for visual review,
and attack summaries/flags relative to B0.  No training is performed.

Three-stage server use (two idle GPUs):
    # CPU prepare (units, clarity audit, contact sheets)
    python experiments/probes/scale_multiplex/d2_scale_multiplex/d2_legibility_stage0.py \
        --mode prepare --outdir results/temporal/scale_multiplex/D2/legibility_stage0
    # one GPU shard per device (example: shard 0 on GPU 3, shard 1 on GPU 5)
    CUDA_VISIBLE_DEVICES=3 python .../d2_legibility_stage0.py --mode eval --shard-index 0 --num-shards 2 ...
    CUDA_VISIBLE_DEVICES=5 python .../d2_legibility_stage0.py --mode eval --shard-index 1 --num-shards 2 ...
    # CPU report (merge shards)
    python .../d2_legibility_stage0.py --mode report --outdir ...

The launcher `launch_d2_stage0.sh` wraps these three steps for two GPUs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("DPA_STRICT_GRID_SAMPLE_CPU", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
for _p in (ROOT / "src", ROOT / "experiments", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from utils import d2_grid as G  # noqa: E402

# --------------------------------------------------------------------------- fixed protocol
UNIT_HW = (32, 45)
TILES = (4, 4)
BOARD_HW = (128, 181)
UNIT_W_PX = 45
AREA_SAMPLES = 4
SEEDS = (0, 1, 2, 3, 4)

UNIT_H, UNIT_W = UNIT_HW
G0_H, G0_W = 8, 9
G1_H, G1_W = 16, 18

D2_ANCHOR_SHA256 = "47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2"
DEFAULT_ANCHOR = str(
    ROOT / "results/temporal/scale_multiplex/D3a_strict/d3as_const_s2024/round250/_unit.npy"
)
DEFAULT_H_RUN = str(ROOT / "results/temporal/scale_multiplex/D2/oldlogic/oldlogic_H_hinge")
DEFAULT_P_RUN = str(ROOT / "results/temporal/scale_multiplex/D2/oldlogic/oldlogic_P_parent")
DEFAULT_OUT = str(ROOT / "results/temporal/scale_multiplex/D2/legibility_stage0")

TRANSFORM_LABELS = ("B0_G0_K2", "B0_G0_K3", "H_B1_K2", "H_B1_K3")
CONDITION_ORDER = ("B0_zero", "H_r040", "H_r060", "P_r060") + TRANSFORM_LABELS

# B0_zero expected values for the report-only parity check (same as H/P report).
B0_PARITY = (
    ("B0_zero", "train", "overall", "c03", 0.8966, 0.010),
    ("B0_zero", "train", "overall", "mean", 0.4374, 0.005),
    ("B0_zero", "train", "far", "c03", 1.0000, 0.010),
    ("B0_zero", "train", "far", "mean", 0.4369, 0.005),
    ("B0_zero", "train", "far", "min", 0.3014, 0.010),
    ("B0_zero", "train", "mid", "c03", 0.7273, 0.010),
    ("B0_zero", "all", "overall", "c03", 0.8649, 0.010),
    ("B0_zero", "all", "overall", "mean", 0.4187, 0.005),
    ("B0_zero", "holdout", "overall", "c03", 0.7500, 0.020),
)

CLARITY_COLS = [
    "condition", "group", "level", "shape_h", "shape_w",
    "std", "min", "max", "tone_share", "midtone_frac", "extreme_frac",
    "otsu_t", "bright_frac", "same_adj", "edge_density",
    "bright_components", "dark_components", "bright_largest_frac", "dark_largest_frac",
    "hf_share", "g0_energy_share", "g1_energy_share",
]

STAGE0_COLS = [
    "condition", "group", "source", "note",
    "train_overall_c03", "train_overall_mean",
    "train_far_c03", "train_far_mean", "train_far_min",
    "train_mid_c03", "train_mid_mean", "train_near_c03",
    "all_overall_c03", "all_overall_mean",
    "holdout_overall_c03", "holdout_overall_mean",
    "far_preserved", "overall_ok", "feasible",
    "mid_mean_gain", "mid_c03_gain_frames", "max_failing_mid_gain",
    "mid_mean_ok", "mid_coverage_ok", "failing_frame_ok",
    "positive", "partial", "attack_verdict",
    "g0_same_adj", "g0_midtone_frac", "g0_std",
    "b1_same_adj", "b1_midtone_frac", "b1_std",
    "full_same_adj", "full_midtone_frac", "full_std",
    "full_edge_density", "full_hf_share", "g1_energy_share",
    "clear_candidate_attack_ok", "clear_g0_far_safe", "visual_review",
]


# --------------------------------------------------------------------------- small IO helpers
def _git_rev() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(arr, dtype=np.float32).tobytes()).hexdigest()


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, ensure_ascii=False, allow_nan=False)
                    + "\n", encoding="utf-8")


def _write_csv(path: Path, cols: Sequence[str], rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            out = []
            for c in cols:
                v = r.get(c, "")
                if isinstance(v, (float, np.floating)):
                    v = f"{float(v):.8g}"
                elif isinstance(v, (np.integer,)):
                    v = int(v)
                elif v is None:
                    v = ""
                out.append(str(v))
            w.writerow(out)


def _load_unit(path: Path, label: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"{label}: missing unit {path}")
    a = np.load(path).astype(np.float64)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.shape != UNIT_HW:
        raise ValueError(f"{label}: shape {a.shape}, expected {UNIT_HW}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{label}: non-finite values")
    if a.min() < -0.5 - 1e-5 or a.max() > 0.5 + 1e-5:
        raise ValueError(f"{label}: outside [-0.5,0.5]: [{a.min():.6f},{a.max():.6f}]")
    return a


def _load_round_unit(run_dir: Path, round_idx: int, label: str) -> np.ndarray:
    return _load_unit(Path(run_dir) / f"round{int(round_idx):03d}" / "_unit.npy", label)


# --------------------------------------------------------------------------- pure clarity helpers
def _otsu_threshold(x: np.ndarray) -> float:
    v = np.asarray(x, dtype=np.float64).ravel()
    if v.size == 0:
        return 0.0
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-12:
        return lo
    # Deterministic search over the observed values; maximize between-class variance.
    cand = np.unique(v)
    best_t, best_score = float(cand[0]), -1.0
    for t in cand[:-1]:
        a = v > t
        w = float(a.mean())
        if w <= 0.0 or w >= 1.0:
            continue
        score = w * (1.0 - w) * (float(v[a].mean()) - float(v[~a].mean())) ** 2
        if score > best_score:
            best_score, best_t = score, float(t)
    return best_t


def _components(mask: np.ndarray) -> Tuple[int, float]:
    h, w = mask.shape
    seen = np.zeros((h, w), dtype=bool)
    sizes: List[int] = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            stack = [(y, x)]
            seen[y, x] = True
            n = 0
            while stack:
                cy, cx = stack.pop()
                n += 1
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            sizes.append(n)
    if not sizes:
        return 0, 0.0
    return len(sizes), float(max(sizes) / float(mask.size))


def _hf_share(x: np.ndarray) -> float:
    """Fraction of mean-removed power above half the grid Nyquist frequency."""
    v = np.asarray(x, dtype=np.float64)
    v = v - v.mean()
    total = float(np.sum(v * v))
    if total <= 1e-18:
        return 0.0
    h, w = v.shape
    spec = np.abs(np.fft.fft2(v)) ** 2
    fy = np.fft.fftfreq(h)[:, None] / 0.5
    fx = np.fft.fftfreq(w)[None, :] / 0.5
    radius = np.sqrt(fy * fy + fx * fx)
    return float(spec[radius > 0.5].sum() / spec.sum())


def _clarity_metrics(x: np.ndarray) -> Dict[str, float]:
    v = np.asarray(x, dtype=np.float64)
    h, w = v.shape
    t = _otsu_threshold(v)
    mask = v > t
    same = float(((mask[:, 1:] == mask[:, :-1]).mean() if w > 1 else 1.0)
                 + ((mask[1:, :] == mask[:-1, :]).mean() if h > 1 else 1.0)) / 2.0
    gx = np.abs(np.diff(v, axis=1)) if w > 1 else np.zeros((h, 1))
    gy = np.abs(np.diff(v, axis=0)) if h > 1 else np.zeros((1, w))
    edge = float(((gx > 0.25).mean() if w > 1 else 0.0)
                 + ((gy > 0.25).mean() if h > 1 else 0.0)) / 2.0
    bc, bl = _components(mask)
    dc, dl = _components(~mask)
    return dict(
        shape_h=int(h), shape_w=int(w),
        std=float(v.std()), min=float(v.min()), max=float(v.max()),
        tone_share=float((np.abs(v) > 0.25).mean()),
        midtone_frac=float((np.abs(v) < 0.15).mean()),
        extreme_frac=float((np.abs(v) > 0.40).mean()),
        otsu_t=float(t), bright_frac=float(mask.mean()),
        same_adj=float(same), edge_density=float(edge),
        bright_components=int(bc), dark_components=int(dc),
        bright_largest_frac=float(bl), dark_largest_frac=float(dl),
        hf_share=float(_hf_share(v)),
    )


def _full_clarity_metrics(unit: np.ndarray) -> Dict[str, float]:
    m = _clarity_metrics(unit)
    g0 = G.b0_from_unit(unit)
    g0_lift = G.unit_from_b0(g0)
    var = float(((unit - unit.mean()) ** 2).mean())
    if var <= 1e-18:
        m["g0_energy_share"] = 1.0
        m["g1_energy_share"] = 0.0
    else:
        m["g0_energy_share"] = float(((g0_lift - g0_lift.mean()) ** 2).mean() / var)
        m["g1_energy_share"] = float(((unit - g0_lift) ** 2).mean() / var)
    return m


def _kmeans_1d(values: np.ndarray, k: int, max_iter: int = 200) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic 1D k-means with quantile initialization.

    Returns (centers sorted ascending, labels) with labels indexing sorted centers.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    if k < 1:
        raise ValueError("k must be >= 1")
    probs = (np.arange(k, dtype=np.float64) + 0.5) / float(k)
    centers = np.quantile(v, probs).astype(np.float64)
    centers = np.sort(centers)
    for _ in range(max_iter):
        dist = np.abs(v[:, None] - centers[None, :])
        labels = np.argmin(dist, axis=1)
        new = centers.copy()
        for j in range(k):
            sel = labels == j
            if np.any(sel):
                new[j] = float(v[sel].mean())
        new = np.sort(new)
        if np.max(np.abs(new - centers)) < 1e-12:
            centers = new
            break
        centers = new
    labels = np.argmin(np.abs(v[:, None] - centers[None, :]), axis=1)
    return centers, labels.astype(np.int64)


def _quantize_cells(cells: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    centers, labels = _kmeans_1d(cells, k)
    q = centers[labels].reshape(cells.shape)
    return q, centers, labels.reshape(cells.shape)


# --------------------------------------------------------------------------- conditions & contact sheets
def _load_inputs(args) -> Tuple[Path, np.ndarray, Path, np.ndarray, Path, np.ndarray]:
    anchor_path = Path(args.anchor)
    if args.anchor_sha256:
        actual = _sha256_file(anchor_path)
        if actual.lower() != args.anchor_sha256.lower():
            raise ValueError(
                f"anchor SHA mismatch: expected {args.anchor_sha256}, got {actual} ({anchor_path})"
            )
    anchor = _load_unit(anchor_path, "B0")
    err = float(G.anchor_block_constant_error(anchor))
    if err > 1e-5:
        raise ValueError(f"B0 is not piecewise constant on G0 8x9: err={err:.3e}")
    h_run = Path(args.h_run)
    p_run = Path(args.p_run)
    h40 = _load_round_unit(h_run, args.h_r040, "H_r040")
    h60 = _load_round_unit(h_run, args.h_r060, "H_r060")
    p60 = _load_round_unit(p_run, args.p_r060, "P_r060")
    return anchor_path, anchor, h_run, h40, h60, p_run, p60


def _build_conditions(args) -> Tuple[List[dict], Dict[str, dict]]:
    anchor_path, anchor, h_run, h40, h60, p_run, p60 = _load_inputs(args)
    b0_g0 = G.b0_from_unit(anchor)
    h_b1 = G.coarsen2(h60)

    b0_k2, b0_k2_c, _ = _quantize_cells(b0_g0, 2)
    b0_k3, b0_k3_c, _ = _quantize_cells(b0_g0, 3)
    h_k2, h_k2_c, _ = _quantize_cells(h_b1, 2)
    h_k3, h_k3_c, _ = _quantize_cells(h_b1, 3)

    units = {
        "B0_zero": np.asarray(anchor, dtype=np.float64),
        "H_r040": np.asarray(h40, dtype=np.float64),
        "H_r060": np.asarray(h60, dtype=np.float64),
        "P_r060": np.asarray(p60, dtype=np.float64),
        "B0_G0_K2": G.unit_from_b0(b0_k2),
        "B0_G0_K3": G.unit_from_b0(b0_k3),
        "H_B1_K2": G.lift2(h_k2),
        "H_B1_K3": G.lift2(h_k3),
    }
    meta_base = {
        "B0_zero": dict(group="reference", source="B0", round=0,
                        note="frozen r250 B0 anchor (G0 8x9 only)"),
        "H_r040": dict(group="hinge", source="H", round=int(args.h_r040),
                       note="H far-hinge checkpoint r040 (control)"),
        "H_r060": dict(group="hinge", source="H", round=int(args.h_r060),
                       note="H far-hinge checkpoint r060 (current upper bound; source of H-B1 transforms)"),
        "P_r060": dict(group="parent_only", source="P", round=int(args.p_r060),
                       note="P parent-only checkpoint r060 (far-leak control)"),
        "B0_G0_K2": dict(group="transform", source="B0-G0-K2", round=0,
                         note="B0 G0 8x9 cell values quantized to 2 tones (deterministic k-means)"),
        "B0_G0_K3": dict(group="transform", source="B0-G0-K3", round=0,
                         note="B0 G0 8x9 cell values quantized to 3 tones (deterministic k-means)"),
        "H_B1_K2": dict(group="transform", source="H-B1-K2", round=int(args.h_r060),
                        note="H r060 B1 16x18 cell values quantized to 2 tones (may change G0 means)"),
        "H_B1_K3": dict(group="transform", source="H-B1-K3", round=int(args.h_r060),
                        note="H r060 B1 16x18 cell values quantized to 3 tones (may change G0 means)"),
    }
    transform_info = {
        "B0_G0_K2": dict(level="G0", k=2, centers=[float(x) for x in b0_k2_c]),
        "B0_G0_K3": dict(level="G0", k=3, centers=[float(x) for x in b0_k3_c]),
        "H_B1_K2": dict(level="B1", k=2, centers=[float(x) for x in h_k2_c]),
        "H_B1_K3": dict(level="B1", k=3, centers=[float(x) for x in h_k3_c]),
    }
    conds: List[dict] = []
    meta: Dict[str, dict] = {}
    for label in CONDITION_ORDER:
        u = units[label]
        if u.shape != UNIT_HW:
            raise ValueError(f"{label}: bad unit shape {u.shape}")
        cond = dict(
            label=label, group=meta_base[label]["group"], source=meta_base[label]["source"],
            level=meta_base[label]["group"], scale=None, note=meta_base[label]["note"],
            unit=np.asarray(u, dtype=np.float64), tiles=TILES, unit_w_px=UNIT_W_PX,
        )
        conds.append(cond)
        m = dict(meta_base[label])
        m.update(
            label=label, unit_sha256=_sha256_array(u), unit_min=float(u.min()),
            unit_max=float(u.max()), unit_hw=list(UNIT_HW), tiles=list(TILES),
            unit_w_px=UNIT_W_PX,
        )
        if label in transform_info:
            m["transform"] = transform_info[label]
        meta[label] = m
    meta["_inputs"] = dict(
        anchor=str(anchor_path), anchor_sha256=_sha256_file(anchor_path),
        h_run=str(h_run), p_run=str(p_run), h_r040=int(args.h_r040),
        h_r060=int(args.h_r060), p_r060=int(args.p_r060),
    )
    return conds, meta


def _check_condition_tiles(conds: Sequence[dict], meta: Dict[str, dict]) -> None:
    """Validate that every prepared condition carries the frozen 4x4 tile layout."""
    got = tuple(tuple(meta[c["label"]]["tiles"]) for c in conds)
    want = (tuple(TILES),) * len(conds)
    if got != want:
        raise RuntimeError(f"condition tiles mismatch: got {got}, want {want}")


def _contact_sheet(label: str, unit: np.ndarray, out_path: Path, board_path: Path,
                   clarity: Dict[str, Dict[str, float]]) -> None:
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
    full = np.tile(unit, (4, 4))  # 128 x 180 usable board

    panels = [
        ("G0 8x9 coarse cells", _fit(g0)),
        ("B1 16x18 cells", _fit(b1)),
        ("full board (4x4 tiles)", _fit(full)),
    ]
    try:
        font = ImageFont.load_default(size=15)
        font_small = ImageFont.load_default(size=12)
    except TypeError:
        font = ImageFont.load_default()
        font_small = font

    margin = 18
    title_h = 48
    footer_h = 48
    panel_h = 256
    panel_w = 360
    width = margin + len(panels) * (panel_w + margin)
    height = title_h + panel_h + footer_h + margin
    sheet = Image.new("L", (width, height), 245)
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 8), f"Stage 0: {label}", fill=10, font=font)
    for i, (title, img) in enumerate(panels):
        x0 = margin + i * (panel_w + margin)
        y0 = title_h
        draw.text((x0, y0 - 18), title, fill=10, font=font_small)
        # centre the fitted panel inside its slot
        px = x0 + (panel_w - img.width) // 2
        sheet.paste(img, (px, y0))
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


def _prepare(args) -> None:
    out = Path(args.outdir)
    (out / "units").mkdir(parents=True, exist_ok=True)
    (out / "contact_sheets").mkdir(parents=True, exist_ok=True)
    (out / "boards").mkdir(parents=True, exist_ok=True)
    conds, meta = _build_conditions(args)

    clarity_rows: List[dict] = []
    clarity_by_cond: Dict[str, Dict[str, Dict[str, float]]] = {}
    for c in conds:
        label = c["label"]
        u = c["unit"]
        np.save(out / "units" / f"{label}.npy", u.astype(np.float32))
        g0 = G.b0_from_unit(u)
        b1 = G.coarsen2(u)
        m = dict(g0=_clarity_metrics(g0), b1=_clarity_metrics(b1), full=_full_clarity_metrics(u))
        clarity_by_cond[label] = m
        for level in ("g0", "b1", "full"):
            row = dict(condition=label, group=c["group"], level=level, **m[level])
            clarity_rows.append(row)
        _contact_sheet(
            label, u, out / "contact_sheets" / f"{label}.png",
            out / "boards" / f"{label}_full.png", m,
        )
        print(f"==> prepared {label}: G0 same={m['g0']['same_adj']:.3f} "
              f"mid={m['g0']['midtone_frac']:.3f}; B1 same={m['b1']['same_adj']:.3f} "
              f"mid={m['b1']['midtone_frac']:.3f}; full same={m['full']['same_adj']:.3f} "
              f"mid={m['full']['midtone_frac']:.3f}", flush=True)

    _write_csv(out / "clarity_audit.csv", CLARITY_COLS, clarity_rows)
    _write_json(out / "conditions.json", dict(
        protocol="legibility_stage0_v1", geometry=dict(
            unit_hw=list(UNIT_HW), tiles=list(TILES), board_hw=list(BOARD_HW),
            g0_hw=[G0_H, G0_W], g1_hw=[G1_H, G1_W], area_samples=AREA_SAMPLES,
            unit_w_px=UNIT_W_PX),
        conditions=[meta[l] for l in CONDITION_ORDER],
        inputs=meta["_inputs"],
        clarity=clarity_by_cond,
        contact_sheets={l: str(out / "contact_sheets" / f"{l}.png") for l in CONDITION_ORDER},
        boards={l: str(out / "boards" / f"{l}_full.png") for l in CONDITION_ORDER},
    ))

    lines = [
        "Stage 0 prepare — forward-only clarity audit and K-tone transforms",
        "=" * 78,
        f"protocol: legibility_stage0_v1; git_rev: {_git_rev()}",
        f"anchor: {meta['_inputs']['anchor']}",
        f"anchor_sha256: {meta['_inputs']['anchor_sha256']}",
        f"H run: {meta['_inputs']['h_run']} (r040/r060); P run: {meta['_inputs']['p_run']} (r060)",
        f"geometry: unit {UNIT_HW}, tiles {TILES}, board {BOARD_HW}, area_samples={AREA_SAMPLES}",
        "",
        "Conditions (order is fixed; eval shards use this order):",
    ]
    for i, label in enumerate(CONDITION_ORDER):
        info = meta[label]
        extra = ""
        if "transform" in info:
            extra = f" centers={info['transform']['centers']}"
        lines.append(f"  [{i}] {label:10s} {info['group']:12s} {info['note']}{extra}")
    lines += ["", "Clarity proxy panel (visual review is primary; do not gate on a single number):",
              "  condition    level  same_adj  midtone  std    edge   hf     brightC darkC  G1energy"]
    for label in CONDITION_ORDER:
        for level in ("g0", "b1", "full"):
            m = clarity_by_cond[label][level]
            lines.append(
                f"  {label:11s} {level:5s}  {m['same_adj']:.3f}     {m['midtone_frac']:.3f}   "
                f"{m['std']:.3f}  {m['edge_density']:.3f}  {m['hf_share']:.3f}  "
                f"{m['bright_components']:5d} {m['dark_components']:5d}  "
                f"{m.get('g1_energy_share', float('nan')):.3f}"
            )
    lines += ["", "Contact sheets (review these before interpreting the attack table):"]
    lines += [f"  {label}: {out / 'contact_sheets' / (label + '.png')}" for label in CONDITION_ORDER]
    lines += ["", "No training was run. Next: eval shards (two GPUs), then --mode report."]
    (out / "prepare_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"==> prepare written: {out}", flush=True)


# --------------------------------------------------------------------------- GPU eval
def _eval(args) -> None:
    # Heavy imports only in eval mode; prepare/report stay torch-free.
    import torch
    from lib import (  # noqa: F401
        BOARD_HW as LIB_BOARD_HW,
        build_scene,
        load_cfg,
        window_frames,
        write_manifest,
        write_rows,
    )
    from d2_stage1_probe import (
        configure_strict_determinism,
        per_frame_cols,
        score_conditions,
    )

    if args.area_samples != AREA_SAMPLES:
        raise ValueError(f"Stage 0 requires area_samples={AREA_SAMPLES}, got {args.area_samples}")
    seeds = [int(s) for s in args.seeds]
    if sorted(seeds) != list(SEEDS):
        raise ValueError(f"Stage 0 requires --seeds 0 1 2 3 4 exactly, got {seeds}")
    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise ValueError("invalid shard index/count")
    out = Path(args.outdir)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    if not (out / "conditions.json").exists():
        raise FileNotFoundError(f"missing {out/'conditions.json'}; run --mode prepare first")

    conds_all, meta = _build_conditions(args)
    _check_condition_tiles(conds_all, meta)
    conds = [c for i, c in enumerate(conds_all) if i % args.num_shards == args.shard_index]
    if not conds:
        raise RuntimeError(f"shard {args.shard_index}/{args.num_shards} has no conditions")

    cfg = load_cfg(args.cfg, args.set)
    if tuple(cfg.patch.size) != BOARD_HW:
        raise ValueError(f"patch.size must be {BOARD_HW}, got {tuple(cfg.patch.size)}; "
                         "use patch.size=128,181")
    if tuple(cfg.patch.unit_size) != UNIT_HW:
        raise ValueError(f"patch.unit_size must be {UNIT_HW}, got {tuple(cfg.patch.unit_size)}; "
                         "use patch.unit_size=32,45")
    configure_strict_determinism()
    device = torch.device(args.device) if args.device else torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"==> Stage 0 eval shard {args.shard_index}/{args.num_shards} "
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
        protocol="legibility_stage0_v1", shard_index=args.shard_index,
        num_shards=args.num_shards, conditions=[c["label"] for c in conds],
        seeds=seeds, area_samples=int(args.area_samples), device=str(device),
        frames=[int(f) for f in frames], elapsed_seconds=float(elapsed),
        git_rev=_git_rev(), argv=sys.argv,
    ))
    print(f"==> shard {args.shard_index} done in {elapsed:.1f}s -> {shard_csv}", flush=True)


# --------------------------------------------------------------------------- report (CPU)
def _read_per_frame(path: Path) -> List[dict]:
    rows: List[dict] = []
    with open(path, newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            r = dict(raw)
            if "frame" in r:
                r["frame"] = int(float(r["frame"]))
            for k in list(r.keys()):
                if k in ("condition", "band", "split", "frame"):
                    continue
                if isinstance(r[k], str) and r[k] != "":
                    try:
                        r[k] = float(r[k])
                    except ValueError:
                        pass
            rows.append(r)
    return rows


def _b0_parity(summary_rows: Sequence[dict]) -> Tuple[bool, List[str]]:
    idx = {(r["condition"], r["split"], r["band"]): r for r in summary_rows}
    lines, ok = [], True
    for cond, split, band, key, expected, tol in B0_PARITY:
        row = idx.get((cond, split, band))
        if row is None:
            lines.append(f"  MISSING {cond} {split}/{band}")
            ok = False
            continue
        actual = float(row.get(key, float("nan")))
        delta = actual - float(expected)
        passed = np.isfinite(actual) and abs(delta) <= float(tol)
        ok = ok and passed
        lines.append(f"  {'PASS' if passed else 'WARN'} {cond} {split}/{band} {key}: "
                     f"actual={actual:.4f} expected={expected:.4f} diff={delta:+.4f} tol={tol:.3f}")
    return ok, lines


def _report(args) -> None:
    from utils.d2_stage1_analysis import (
        build_condition_summaries,
        build_seed_summary,
        build_summary,
        summary_for_seed,
    )
    from utils import d2_oldlogic as O

    out = Path(args.outdir)
    if not (out / "conditions.json").exists():
        raise FileNotFoundError(f"missing {out/'conditions.json'}; run --mode prepare first")
    shard_files = sorted((out / "shards").glob("shard_*_per_frame.csv"))
    if not shard_files:
        raise FileNotFoundError(f"no shard CSVs in {out/'shards'}; run --mode eval first")

    per_frame: List[dict] = []
    seen: Dict[int, str] = {}
    for p in shard_files:
        for r in _read_per_frame(p):
            cond = r["condition"]
            f = int(r["frame"])
            if (cond, f) in seen:
                raise RuntimeError(f"duplicate condition/frame {cond}/{f}")
            seen[(cond, f)] = p.name
            per_frame.append(r)
    labels = sorted({r["condition"] for r in per_frame})
    expected = set(CONDITION_ORDER)
    missing = expected - set(labels)
    extra = set(labels) - expected
    if missing or extra:
        raise RuntimeError(f"condition mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    per_frame.sort(key=lambda r: (CONDITION_ORDER.index(r["condition"]), int(r["frame"])))

    summary_rows = build_summary(per_frame)
    seed_rows = build_seed_summary(per_frame, SEEDS)
    cond_summaries = build_condition_summaries(per_frame, summary_rows)
    b0 = next(r for r in cond_summaries if r["condition"] == "B0_zero")
    b0_for_sel = dict(train_mid_mean=b0["train_mid_mean"], train_mid_c03=b0["train_mid_c03"])
    b0_parity_ok, parity_lines = _b0_parity(summary_for_seed(seed_rows, 0))

    prep = json.loads((out / "conditions.json").read_text(encoding="utf-8"))
    meta = {c["label"]: c for c in prep["conditions"]}
    clarity = prep.get("clarity", {})

    records: List[dict] = []
    for r in cond_summaries:
        label = r["condition"]
        rec = dict(r)
        info = meta[label]
        rec.update(
            group=info["group"], source=info["source"], note=info["note"],
            unit_sha256=info["unit_sha256"],
        )
        if label != "B0_zero":
            cls = O.classify_selected(rec, b0_for_sel)
            rec.update(
                feasible=int(cls["feasible"]),
                mid_mean_ok=int(cls["mid_mean_ok"]),
                mid_coverage_ok=int(cls["mid_coverage_ok"]),
                failing_frame_ok=int(cls["failing_frame_ok"]),
                positive=int(cls["positive"]),
                partial=int(cls["partial"]),
                mid_c03_gain_frames=int(cls["mid_c03_gain_frames"]),
                attack_verdict=cls["verdict"],
            )
        else:
            rec.update(
                feasible=1, mid_mean_ok=0, mid_coverage_ok=0, failing_frame_ok=0,
                positive=0, partial=0, mid_c03_gain_frames=0,
                attack_verdict="reference (B0_zero)",
            )
        m = clarity.get(label, {})
        for level, prefix in (("g0", "g0_"), ("b1", "b1_"), ("full", "full_")):
            mm = m.get(level, {})
            for key in ("same_adj", "midtone_frac", "std", "edge_density", "hf_share",
                        "g1_energy_share"):
                rec[prefix + key] = mm.get(key, float("nan"))
        rec["clear_candidate_attack_ok"] = int(
            label in ("H_B1_K2", "H_B1_K3") and rec["positive"] == 1
        )
        rec["clear_g0_far_safe"] = int(
            label in ("B0_G0_K2", "B0_G0_K3")
            and rec.get("far_preserved", 0) == 1 and rec.get("overall_ok", 0) == 1
        )
        rec["visual_review"] = "pending_user_visual_review"
        records.append(rec)
    records.sort(key=lambda r: CONDITION_ORDER.index(r["condition"]))

    _write_csv(out / "per_frame.csv",
               ["condition", "frame", "band", "split", "suppression", "suppression_std",
                "u_px", "shift_over_u", "gt_depth_m", "pred_depth_m"]
               + [f"suppression_s{s}" for s in SEEDS], per_frame)
    _write_csv(out / "summary.csv",
               ["condition", "split", "band", "n", "c03", "mean", "median", "std", "min", "max"],
               summary_rows)
    _write_csv(out / "seed_summary.csv",
               ["condition", "seed", "split", "band", "n", "c03", "mean", "median", "std",
                "min", "max"], seed_rows)
    _write_csv(out / "stage0_summary.csv", STAGE0_COLS, records)

    def f(v, spec=".4f"):
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            return "n/a"
        return format(v, spec)

    lines = [
        "Stage 0 — forward-only clarity audit and K-tone tests (protocol v1)",
        "=" * 78,
        f"git_rev: {_git_rev()}",
        f"inputs: anchor={prep['inputs']['anchor']}",
        f"anchor_sha256: {prep['inputs']['anchor_sha256']}",
        f"H run: {prep['inputs']['h_run']} (r{prep['inputs']['h_r040']:03d}/r{prep['inputs']['h_r060']:03d}); "
        f"P run: {prep['inputs']['p_run']} (r{prep['inputs']['p_r060']:03d})",
        f"eval: area_samples={AREA_SAMPLES}, five-seed CRN 0..4, frames 270..306 (37), DeepPruner; no training",
        "",
        "B0_zero parity against Stage 1 expected values (seed-0, report-only):",
        *parity_lines,
        "",
        "Clarity panel (G0 8x9 / B1 16x18 / full 32x45; visual review is primary):",
        "  condition    level  same_adj  midtone  std    edge   hf     brightC darkC  G1energy",
    ]
    for label in CONDITION_ORDER:
        for level in ("g0", "b1", "full"):
            mm = clarity.get(label, {}).get(level, {})
            lines.append(
                f"  {label:11s} {level:5s}  {f(mm.get('same_adj'), '.3f'):>7s}  "
                f"{f(mm.get('midtone_frac'), '.3f'):>7s}  {f(mm.get('std'), '.3f'):>5s}  "
                f"{f(mm.get('edge_density'), '.3f'):>5s}  {f(mm.get('hf_share'), '.3f'):>5s}  "
                f"{int(mm.get('bright_components', 0)):5d} {int(mm.get('dark_components', 0)):5d}  "
                f"{f(mm.get('g1_energy_share'), '.3f'):>7s}"
            )
    lines += ["", "Attack (five-seed CRN means; flags relative to B0_zero):",
              "  condition    far c03/mean/min       mid c03/mean     near c03  overall c03/mean  holdout c03/mean  farP ovl far_clean mid_gain  mid_c03+ failmax  positive"]
    for rec in records:
        lines.append(
            f"  {rec['condition']:11s}  {rec['train_far_c03']:.3f}/{rec['train_far_mean']:+.3f}/{rec['train_far_min']:+.3f}  "
            f"  {rec['train_mid_c03']:.3f}/{rec['train_mid_mean']:+.3f}    "
            f"{rec['train_near_c03']:.3f}     "
            f"{rec['train_overall_c03']:.3f}/{rec['train_overall_mean']:+.3f}     "
            f"{rec['holdout_overall_c03']:.3f}/{rec['holdout_overall_mean']:+.3f}     "
            f"{int(rec.get('far_preserved', 0))}    {int(rec.get('overall_ok', 0))}   "
            f"{int(rec.get('far_clean', 0))}       {rec['mid_mean_gain']:+.4f}   "
            f"{rec['mid_c03_gain_frames']:+d}      {rec['max_failing_mid_gain']:+.4f}   "
            f"{int(rec.get('positive', 0))}"
        )
    lines += ["", "Stage 0 candidate flags (attack-only; clarity still needs user visual review):"]
    for rec in records:
        if rec["condition"] in ("H_B1_K2", "H_B1_K3", "B0_G0_K2", "B0_G0_K3"):
            lines.append(
                f"  {rec['condition']}: clear_candidate_attack_ok={rec['clear_candidate_attack_ok']} "
                f"clear_g0_far_safe={rec['clear_g0_far_safe']} "
                f"attack_verdict={rec['attack_verdict']} visual_review=pending"
            )
    lines += [
        "",
        "Decision guide (protocol v1):",
        "  - H_B1_K*: if visually acceptable AND far/overall/mid positive, record as a clear far/mid witness;",
        "    route 1b is still useful to improve mid and measure tradeoffs.",
        "  - B0_G0_K*: if visually acceptable AND far-safe, record that a clear coarse far anchor exists;",
        "    best such board is the S6 initialization candidate (default R1b still starts from B0).",
        "  - If clear transforms lose far/mid, current effect depends on continuous tone; proceed with soft clarity.",
        "  - No training was run. Review contact sheets before interpreting clarity; do not use a single proxy.",
        "",
        "Contact sheets:",
        *[f"  {l}: {prep['contact_sheets'][l]}" for l in CONDITION_ORDER],
        "",
        "Files: clarity_audit.csv, stage0_summary.csv, summary.csv, seed_summary.csv, per_frame.csv,",
        "       conditions.json, shards/, units/, contact_sheets/, boards/",
    ]
    (out / "stage0_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    verdicts = dict(
        protocol="legibility_stage0_v1",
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
        conditions=[{
            k: rec[k] for k in (
                "condition", "group", "source", "note", "far_preserved", "overall_ok",
                "feasible", "mid_mean_gain", "mid_c03_gain_frames", "max_failing_mid_gain",
                "positive", "partial", "attack_verdict", "clear_candidate_attack_ok",
                "clear_g0_far_safe", "visual_review",
            ) if k in rec
        } for rec in records],
    )
    _write_json(out / "verdicts.json", verdicts)
    _write_json(out / "manifest.json", dict(
        protocol="legibility_stage0_v1", created=time.strftime("%Y-%m-%dT%H:%M:%S"),
        git_rev=_git_rev(), argv=sys.argv,
        inputs=prep["inputs"], geometry=prep["geometry"],
        conditions=[c["label"] for c in prep["conditions"]],
        transform_centers={c["label"]: c.get("transform", {}).get("centers")
                           for c in prep["conditions"] if "transform" in c},
        seeds=list(SEEDS), area_samples=AREA_SAMPLES, frames=[int(x) for x in range(270, 307)],
        shards=[p.name for p in shard_files], b0_parity_ok=bool(b0_parity_ok),
        notes="Stage 0 forward-only; no training; clarity visual review required; "
              "five-seed CRN; flags are relative to B0_zero",
    ))
    print(f"==> report written: {out / 'stage0_report.txt'}", flush=True)
    print(f"==> visual review: {out / 'contact_sheets'}", flush=True)


# --------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("prepare", "eval", "report", "all"),
                    default="prepare")
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--anchor", default=DEFAULT_ANCHOR)
    ap.add_argument("--anchor-sha256", default=D2_ANCHOR_SHA256)
    ap.add_argument("--h-run", default=DEFAULT_H_RUN)
    ap.add_argument("--p-run", default=DEFAULT_P_RUN)
    ap.add_argument("--h-r040", type=int, default=40)
    ap.add_argument("--h-r060", type=int, default=60)
    ap.add_argument("--p-r060", type=int, default=60)
    ap.add_argument("--outdir", default=DEFAULT_OUT)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--area-samples", type=int, default=AREA_SAMPLES)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    if args.area_samples != AREA_SAMPLES:
        ap.error(f"Stage 0 requires --area-samples {AREA_SAMPLES}")
    if sorted(set(args.seeds)) != list(SEEDS):
        ap.error("Stage 0 requires --seeds 0 1 2 3 4 exactly")
    if args.num_shards < 1:
        ap.error("--num-shards must be >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        ap.error("--shard-index must be in [0, num-shards)")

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
