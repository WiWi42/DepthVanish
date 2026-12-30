#!/usr/bin/env python3
"""Build slide-ready tables and figures for report section 2:

  1. Which spatial scale carries the far effect?  (geometry + D0)
  2. What can a single legal coarse texture do?   (D1 / D1b + CAP81)

Figures are intentionally data-dense with minimal annotation; settings and caveats live
in README.md for spoken delivery.  All numbers are read from archived results.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

D0_DIR = ROOT / "results/temporal/scale_frontier/20261211-151846"
D1_DIR = ROOT / "results/temporal/scale_multiplex/D1"
D1B_DIR = ROOT / "results/temporal/scale_multiplex/D1b"

Z_REF = 5.5932  # m, D0 environment
CELL_COLORS = {
    "EQDP": "#3B5B92",
    "CAP81": "#C94C5B",
    "FAR1": "#E59B34",
    "FULL1": "#0E8A8C",
}
FAR = "#C94C5B"
MID = "#0E8A8C"
NEAR = "#3B5B92"
INK = "#172033"
MUTED = "#5B6676"
GRID = "#E3E7ED"
CARD = "#F7F9FC"
EDGE = "#DDE3EB"
BG = "#FFFFFF"

FONT_BODY = "/System/Library/Fonts/Hiragino Sans GB.ttc"
FONT_BOLD = "/System/Library/Fonts/STHeiti Medium.ttc"


def font_body(size):
    return ImageFont.truetype(FONT_BODY, size=size)


def font_bold(size):
    return ImageFont.truetype(FONT_BOLD, size=size, index=1)


def text(dr, xy, s, size=22, bold=False, fill=INK, anchor="la", **kwargs):
    f = font_bold(size) if bold else font_body(size)
    dr.text(xy, s, font=f, fill=fill, anchor=anchor, **kwargs)


def rounded(dr, box, radius=14, fill=CARD, outline=EDGE, width=2):
    dr.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def fmt(v, nd=3):
    return f"{v:.{nd}f}"


def read_d0():
    rows = list(csv.DictReader((D0_DIR / "summary.csv").open()))
    data = {}
    for r in rows:
        data[(r["subject"], r["cond"], r["band"])] = {
            "mean": float(r["supp_mean"]),
            "cov": float(r["cover"]),
        }
    frontier = list(csv.DictReader((D0_DIR / "frontier.csv").open()))
    return data, frontier


def band_stats(effect_path, round_idx):
    rows = [
        r for r in csv.DictReader(Path(effect_path).open())
        if int(r["round"]) == int(round_idx)
    ]
    out = {}
    for band, frames in (
        ("far", range(270, 286)),
        ("mid", range(286, 301)),
        ("near", range(301, 307)),
    ):
        vals = [float(r["suppression"]) for r in rows if int(r["frame"]) in frames]
        out[band] = {
            "mean": float(np.mean(vals)),
            "cov": float(np.mean([v >= 0.3 for v in vals])),
        }
    return out


def trajectory(effect_path):
    rows = list(csv.DictReader(Path(effect_path).open()))
    rounds = sorted({int(r["round"]) for r in rows})
    out = []
    for rd in rounds:
        st = band_stats(effect_path, rd)
        out.append({
            "round": rd,
            "far_c03": st["far"]["cov"], "far_mean": st["far"]["mean"],
            "mid_c03": st["mid"]["cov"], "mid_mean": st["mid"]["mean"],
            "near_c03": st["near"]["cov"],
        })
    return out


def write_csv(name, cols, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r])


# --------------------------------------------------------------------------- tables
def build_tables(d0, frontier):
    # Table 7: D0 full / envelope / detail.
    rows = []
    md = [
        "# D0：full / envelope / detail 的 far / mid / near 表现",
        "",
        "area4；全 37 帧；每格 `mean / coverage@0.3`。envelope cell ≈ 2.67 board px；detail 为残差。",
        "",
        "| board | component | far mean / c03 | mid mean / c03 | near mean / c03 |",
        "|---|---|---|---|---|",
    ]
    for subj in ("EQDP", "CAP81", "FAR1", "FULL1"):
        for comp in ("full", "envelope", "detail"):
            cells = []
            vals = []
            for band in ("far", "mid", "near"):
                d = d0[(subj, comp, band)]
                cells.append(f"{fmt(d['mean'])} / {fmt(d['cov'])}")
                vals += [d["mean"], d["cov"]]
            md.append(f"| {subj} | {comp} | " + " | ".join(cells) + " |")
            rows.append([subj, comp] + vals)
    md += ["", "注：detail-only far coverage 四块板均为 0；near 基本 content-free；mid 的下降程度 board-dependent。"]
    (OUT / "table_07_d0_components.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    write_csv(
        "table_07_d0_components.csv",
        ["board", "component", "far_mean", "far_c03", "mid_mean", "mid_c03", "near_mean", "near_c03"],
        rows,
    )

    # Table 8: D1 / D1b arms + reference.
    entries = []
    for name, path, rd in (
        ("D1 N5 k=1 (A1) r300", D1_DIR / "d1_N5_k1/effect.csv", 300),
        ("D1 N5 k=0 (A2) r300", D1_DIR / "d1_N5_k0/effect.csv", 300),
        ("D1 N4 k=1 (A3) r300", D1_DIR / "d1_N4_k1/effect.csv", 300),
        ("D1 N4 k=0 (A4) r300", D1_DIR / "d1_N4_k0/effect.csv", 300),
        ("D1b B1 all-frame r210", D1B_DIR / "d1b_allframe/effect.csv", 210),
        ("D1b B1 all-frame r300", D1B_DIR / "d1b_allframe/effect.csv", 300),
        ("D1b B2 far-protect r300", D1B_DIR / "d1b_farprotect/effect.csv", 300),
    ):
        entries.append((name, band_stats(path, rd)))
    entries.append(("CAP81 leaf ref (D0 area4)", {
        band: d0[("CAP81", "full", band)] for band in ("far", "mid", "near")
    }))

    rows = []
    md = [
        "# 单一合法粗粒度板：D1 / D1b arm 与 CAP81 参考",
        "",
        "全 37 帧；coverage@0.3；每格 `mean / c03`。",
        "",
        "| board / arm | far mean / c03 | mid mean / c03 | near mean / c03 |",
        "|---|---|---|---|",
    ]
    for name, st in entries:
        md.append(
            f"| {name} | {fmt(st['far']['mean'])} / {fmt(st['far']['cov'])} | "
            f"{fmt(st['mid']['mean'])} / {fmt(st['mid']['cov'])} | "
            f"{fmt(st['near']['mean'])} / {fmt(st['near']['cov'])} |"
        )
        rows.append([
            name,
            st["far"]["mean"], st["far"]["cov"],
            st["mid"]["mean"], st["mid"]["cov"],
            st["near"]["mean"], st["near"]["cov"],
        ])
    md += [
        "",
        "注：D1/D1b 为探索性单次 run；B1 r210 是较平衡的 checkpoint，r300 是 final（不是最优 mid）；",
        "B2 far-protect 在 phase 1 就发生 far collapse，phase 2 无法恢复；CAP81 是更早的 leaf-capped 参考。",
    ]
    (OUT / "table_08_d1_arms.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    write_csv(
        "table_08_d1_arms.csv",
        ["arm", "far_mean", "far_c03", "mid_mean", "mid_c03", "near_mean", "near_c03"],
        rows,
    )

    # Table 9: geometry projections.
    cells = [1, 2, 3, 4, 5, 6, 8, 10]
    dists = [3.1, 4.5, 5.6, 7.0, 10.0, 14.5, 15.0]
    rows = []
    md = [
        "# 几何：一个 cell 在不同距离下的投影像素大小",
        "",
        "`r(Z) = c · z_ref / Z`，`z_ref = 5.5932 m`；单位 image px per cell。",
        "",
        "| cell (board px) | " + " | ".join(f"{z:.1f} m" for z in dists) + " |",
        "|---:|" + "---:|" * len(dists),
    ]
    for c in cells:
        vals = [c * Z_REF / z for z in dists]
        rows.append([c] + vals)
        md.append(f"| {c} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    md += [
        "",
        "注：`r_min` 尚未由 P0 校准，D0/设计文档把它暂定在 1.5–2 image px；",
        "far band 距离约 8.57–14.48 m，mid 4.56–8.29 m，near 3.08–4.32 m。",
    ]
    (OUT / "table_09_geometry_projection.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    write_csv(
        "table_09_geometry_projection.csv",
        ["cell_board_px"] + [f"Z_{z:.1f}m" for z in dists],
        rows,
    )

    # Table 10: D1 A3 / D1b B1 trajectories (CSV appendix).
    traj_a3 = trajectory(D1_DIR / "d1_N4_k1/effect.csv")
    traj_b1 = trajectory(D1B_DIR / "d1b_allframe/effect.csv")
    rows = []
    for a, b in zip(traj_a3, traj_b1):
        rows.append([
            a["round"], a["far_c03"], a["mid_c03"], a["near_c03"],
            b["far_c03"], b["mid_c03"], b["near_c03"],
        ])
    write_csv(
        "table_10_d1_trajectory.csv",
        ["round",
         "A3_far_c03", "A3_mid_c03", "A3_near_c03",
         "B1_far_c03", "B1_mid_c03", "B1_near_c03"],
        rows,
    )


# --------------------------------------------------------------------------- figures
def build_geometry_figure():
    W, H = 1720, 860
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    text(dr, (46, 30), "距离如何映射到 cell 尺度", 40, True)
    text(dr, (48, 92), "r = c · z_ref / Z,  z_ref = 5.5932 m", 22, False, MUTED)
    left, right, top, bottom = 130, 1580, 170, 750
    xmin, xmax, ymin, ymax = 3.0, 15.0, 0.0, 4.0
    def xmap(x): return left + (x - xmin) / (xmax - xmin) * (right - left)
    def ymap(y): return bottom - (y - ymin) / (ymax - ymin) * (bottom - top)
    # far band shading
    dr.rectangle((xmap(8.5712), top, xmap(14.4827), bottom), fill="#FBF0EF")
    text(dr, ((xmap(8.5712) + xmap(14.4827)) / 2, top + 10), "far band", 18, False, FAR, anchor="ma")
    for val in (0, 1, 2, 3, 4):
        yy = ymap(val)
        dr.line((left, yy, right, yy), fill=GRID, width=2)
        text(dr, (left - 14, yy), str(val), 17, False, MUTED, anchor="rm")
    for tick in (3, 5, 7, 9, 11, 13, 15):
        xx = xmap(tick)
        dr.line((xx, bottom, xx, bottom + 8), fill=MUTED, width=2)
        text(dr, (xx, bottom + 20), str(tick), 17, False, MUTED, anchor="ma")
    text(dr, ((left + right) / 2, bottom + 58), "distance Z (m)", 20, False, MUTED, anchor="ma")
    text(dr, (left, top - 26), "image px per cell", 19, False, MUTED)
    # r_min reference lines
    for val, lab in ((1.5, "1.5 px"), (2.0, "2.0 px")):
        yy = ymap(val)
        dr.line((left, yy, right, yy), fill="#8E98A6", width=2)
        text(dr, (right - 6, yy - 8), lab, 16, False, MUTED, anchor="rb")
    # curves
    colors = {2: "#9AA4B2", 4: "#C94C5B", 5: "#E59B34", 6: "#0E8A8C", 8: "#3B5B92"}
    zs = np.linspace(3.0, 15.0, 81)
    markers_z = [3.1, 4.5, 5.6, 7.0, 10.0, 14.5]
    for c, color in colors.items():
        ys = [c * Z_REF / z for z in zs]
        dr.line([(xmap(z), ymap(v)) for z, v in zip(zs, ys)], fill=color, width=4, joint="curve")
        for z in markers_z:
            v = c * Z_REF / z
            px, py = xmap(z), ymap(v)
            dr.ellipse((px - 5, py - 5, px + 5, py + 5), fill=color, outline="white", width=1)
    # highlight 4 px at 14.5 m
    vh = 4 * Z_REF / 14.5
    px, py = xmap(14.5), ymap(vh)
    dr.ellipse((px - 8, py - 8, px + 8, py + 8), outline="#C94C5B", width=3)
    # legend
    lx, ly = 1180, 118
    for c, color in colors.items():
        dr.line((lx, ly, lx + 34, ly), fill=color, width=5)
        text(dr, (lx + 42, ly), f"{c} px", 18, False, INK, anchor="lm")
        lx += 100
    im.save(OUT / "fig_05_geometry_projection.png")


def _line_panel(dr, box, title, frontier, band, ylabel="coverage@0.3"):
    x0, y0, x1, y1 = box
    rounded(dr, box, radius=16)
    text(dr, (x0 + 22, y0 + 16), title, 26, True)
    left, right, top, bottom = x0 + 78, x1 - 22, y0 + 76, y1 - 78
    xmin, xmax, ymin, ymax = 2.0, 10.0, 0.0, 1.0
    def xmap(x): return left + (x - xmin) / (xmax - xmin) * (right - left)
    def ymap(y): return bottom - (y - ymin) / (ymax - ymin) * (bottom - top)
    for val in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        yy = ymap(val)
        dr.line((left, yy, right, yy), fill=GRID, width=2)
        text(dr, (left - 12, yy), f"{val:.1f}", 15, False, MUTED, anchor="rm")
    for tick in (2, 4, 6, 8, 10):
        xx = xmap(tick)
        dr.line((xx, bottom, xx, bottom + 7), fill=MUTED, width=2)
        text(dr, (xx, bottom + 18), str(tick), 15, False, MUTED, anchor="ma")
    text(dr, (left, top - 24), ylabel, 16, False, MUTED)
    text(dr, ((left + right) / 2, bottom + 46), "min cell size (board px)", 17, False, MUTED, anchor="ma")
    # vertical 4 px frontier
    xx4 = xmap(4.0)
    dr.line((xx4, top, xx4, bottom), fill="#9AA4B2", width=2)
    text(dr, (xx4 + 5, top + 3), "4 px", 14, False, MUTED)
    # lines & envelope markers
    for subj in ("EQDP", "CAP81", "FAR1", "FULL1"):
        pts = []
        for r in frontier:
            if r["subject"] == subj and r["band"] == band and r["cond"].startswith("cell"):
                pts.append((float(r["min_cell_px"]), float(r["cover"])))
        pts.sort()
        color = CELL_COLORS[subj]
        dr.line([(xmap(x), ymap(y)) for x, y in pts], fill=color, width=3)
        for x, y in pts:
            px, py = xmap(x), ymap(y)
            dr.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color, outline="white", width=1)
        env = next(r for r in frontier if r["subject"] == subj and r["band"] == band and r["cond"] == "envelope")
        ex, ey = float(env["min_cell_px"]), float(env["cover"])
        px, py = xmap(ex), ymap(ey)
        dr.polygon([(px, py - 8), (px + 8, py), (px, py + 8), (px - 8, py)], fill="white", outline=color, width=3)


def build_d0_figure(d0, frontier):
    W, H = 2120, 900
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    text(dr, (40, 28), "D0：尺度 frontier 与 full / envelope / detail 分解", 38, True)
    # shared board legend
    lx, ly = 1180, 60
    for subj in ("EQDP", "CAP81", "FAR1", "FULL1"):
        dr.line((lx, ly, lx + 30, ly), fill=CELL_COLORS[subj], width=5)
        text(dr, (lx + 38, ly), subj, 17, False, INK, anchor="lm")
        lx += 125
    dr.polygon([(lx, ly - 7), (lx + 7, ly), (lx, ly + 7), (lx - 7, ly)], fill="white", outline=INK, width=2)
    text(dr, (lx + 14, ly), "envelope", 17, False, INK, anchor="lm")
    _line_panel(dr, (30, 130, 700, 875), "far coverage", frontier, "far")
    _line_panel(dr, (720, 130, 1390, 875), "mid coverage", frontier, "mid")
    # Panel C: components by band
    panel = (1410, 130, 2090, 875)
    rounded(dr, panel, radius=16)
    x0, y0, x1, y1 = panel
    text(dr, (x0 + 22, y0 + 16), "band coverage", 26, True)
    left, right, top, bottom = x0 + 74, x1 - 20, y0 + 76, y1 - 78
    ymax = 1.0
    def ymap(y): return bottom - y / ymax * (bottom - top)
    for val in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        yy = ymap(val)
        dr.line((left, yy, right, yy), fill=GRID, width=2)
        text(dr, (left - 12, yy), f"{val:.1f}", 15, False, MUTED, anchor="rm")
    bands = ["far", "mid", "near"]
    comps = [("full", "#3B5B92"), ("envelope", "#E59B34"), ("detail", "#8A94A6")]
    group_w = (right - left) / 3
    bar_w = 32
    gap = 8
    total = 3 * bar_w + 2 * gap
    rng = np.random.default_rng(7)
    for gi, band in enumerate(bands):
        gx = left + gi * group_w + (group_w - total) / 2
        for ci, (comp, color) in enumerate(comps):
            vals = [d0[(subj, comp, band)]["cov"] for subj in ("EQDP", "CAP81", "FAR1", "FULL1")]
            v = float(np.mean(vals))
            bx0 = gx + ci * (bar_w + gap)
            by = ymap(v)
            dr.rounded_rectangle((bx0, by, bx0 + bar_w, bottom), radius=4, fill=color)
            text(dr, (bx0 + bar_w / 2, by - 5), f"{v:.2f}", 13, False, INK, anchor="mb")
            for j, dv in enumerate(vals):
                px = bx0 + bar_w / 2 + rng.uniform(-9, 9)
                py = ymap(dv)
                dr.ellipse((px - 3, py - 3, px + 3, py + 3), fill=INK, outline="white", width=1)
        text(dr, (left + gi * group_w + group_w / 2, bottom + 18), band, 18, False, MUTED, anchor="ma")
    # component legend (top right of panel, aligned with title)
    lx, ly = x0 + 350, y0 + 30
    for comp, color in comps:
        dr.rounded_rectangle((lx, ly - 8, lx + 20, ly + 8), radius=4, fill=color)
        text(dr, (lx + 27, ly), comp, 15, False, INK, anchor="lm")
        lx += 98
    text(dr, (46, 878), "area4 · 4 boards · 37 frames", 17, False, MUTED)
    im.save(OUT / "fig_06_d0_scale_carrier.png")


def build_d1_arms_figure(d0):
    # data: D1 arms final, B1 r210/r300, B2 final, CAP81
    entries = [
        ("D1\nN5 k=1", band_stats(D1_DIR / "d1_N5_k1/effect.csv", 300)),
        ("D1\nN5 k=0", band_stats(D1_DIR / "d1_N5_k0/effect.csv", 300)),
        ("D1\nN4 k=1", band_stats(D1_DIR / "d1_N4_k1/effect.csv", 300)),
        ("D1\nN4 k=0", band_stats(D1_DIR / "d1_N4_k0/effect.csv", 300)),
        ("D1b B1\nr210", band_stats(D1B_DIR / "d1b_allframe/effect.csv", 210)),
        ("D1b B1\nr300", band_stats(D1B_DIR / "d1b_allframe/effect.csv", 300)),
        ("D1b B2\nr300", band_stats(D1B_DIR / "d1b_farprotect/effect.csv", 300)),
        ("CAP81\nref", {band: d0[("CAP81", "full", band)] for band in ("far", "mid", "near")}),
    ]
    W, H = 1900, 880
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    text(dr, (44, 30), "单一合法粗粒度板：far / mid / near coverage", 38, True)
    text(dr, (46, 92), "coverage@0.3 · 37 frames · D1/D1b final r300; B1 r210 balanced; CAP81 ref",
         20, False, MUTED)
    panel = (40, 150, 1860, 830)
    rounded(dr, panel, radius=16)
    x0, y0, x1, y1 = panel
    left, right, top, bottom = x0 + 88, x1 - 36, y0 + 82, y1 - 112
    ymax = 1.0
    def ymap(y): return bottom - y / ymax * (bottom - top)
    for val in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        yy = ymap(val)
        dr.line((left, yy, right, yy), fill=GRID, width=2)
        text(dr, (left - 14, yy), f"{val:.1f}", 17, False, MUTED, anchor="rm")
    text(dr, (x0 + 26, top - 28), "coverage@0.3", 17, False, MUTED)
    # legend
    lx, ly = x1 - 360, y0 + 34
    for band, color in (("far", FAR), ("mid", MID), ("near", NEAR)):
        dr.rounded_rectangle((lx, ly - 9, lx + 22, ly + 9), radius=4, fill=color)
        text(dr, (lx + 30, ly), band, 17, False, INK, anchor="lm")
        lx += 100
    n = len(entries)
    group_w = (right - left) / n
    bar_w, gap = 24, 6
    total = 3 * bar_w + 2 * gap
    for gi, (label, st) in enumerate(entries):
        gx = left + gi * group_w + (group_w - total) / 2
        for si, (band, color) in enumerate((("far", FAR), ("mid", MID), ("near", NEAR))):
            v = st[band]["cov"]
            bx0 = gx + si * (bar_w + gap)
            by = ymap(v)
            dr.rounded_rectangle((bx0, by, bx0 + bar_w, bottom), radius=4, fill=color)
            text(dr, (bx0 + bar_w / 2, by - 5), f"{v:.2f}", 12, False, INK, anchor="mb")
        text(dr, (left + gi * group_w + group_w / 2, bottom + 16), label, 15, False, MUTED, anchor="ma", spacing=4)
    # group separators
    for idx in (4, 7):
        xx = left + idx * group_w
        dr.line((xx, top, xx, bottom), fill="#C8D0DA", width=2)
    text(dr, (left + 2 * group_w, y1 - 42), "D1 final r300", 17, False, MUTED, anchor="ma")
    text(dr, (left + 5.5 * group_w, y1 - 42), "D1b", 17, False, MUTED, anchor="ma")
    text(dr, (left + 7.5 * group_w, y1 - 42), "ref", 17, False, MUTED, anchor="ma")
    im.save(OUT / "fig_07_d1_single_scale_arms.png")


def build_trajectory_figure(d0):
    a3 = trajectory(D1_DIR / "d1_N4_k1/effect.csv")
    b1 = trajectory(D1B_DIR / "d1b_allframe/effect.csv")
    W, H = 1720, 900
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    text(dr, (44, 30), "D1 A3 vs D1b B1：训练过程中的 far / mid coverage", 36, True)
    text(dr, (46, 90), "all 37 frames · coverage@0.3 · A3 far-first→all-frame; B1 all-frame; CAP81 reference lines",
         19, False, MUTED)
    left, right, top, bottom = 120, 1490, 160, 760
    xmin, xmax, ymin, ymax = 0.0, 300.0, 0.0, 1.0
    def xmap(x): return left + (x - xmin) / (xmax - xmin) * (right - left)
    def ymap(y): return bottom - (y - ymin) / (ymax - ymin) * (bottom - top)
    for val in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        yy = ymap(val)
        dr.line((left, yy, right, yy), fill=GRID, width=2)
        text(dr, (left - 14, yy), f"{val:.1f}", 17, False, MUTED, anchor="rm")
    for tick in (0, 50, 100, 150, 200, 250, 300):
        xx = xmap(tick)
        dr.line((xx, bottom, xx, bottom + 8), fill=MUTED, width=2)
        text(dr, (xx, bottom + 20), str(tick), 17, False, MUTED, anchor="ma")
    text(dr, ((left + right) / 2, bottom + 58), "round", 20, False, MUTED, anchor="ma")
    text(dr, (left, top - 28), "coverage@0.3", 19, False, MUTED)
    # CAP81 reference lines
    cap_far, cap_mid = 0.75, 0.866667
    dr.line((left, ymap(cap_far), right, ymap(cap_far)), fill="#9AA4B2", width=2)
    text(dr, (right - 6, ymap(cap_far) - 6), "CAP81 far .75", 16, False, MUTED, anchor="rb")
    dr.line((left, ymap(cap_mid), right, ymap(cap_mid)), fill="#9AA4B2", width=2)
    text(dr, (right - 6, ymap(cap_mid) - 6), "CAP81 mid .87", 16, False, MUTED, anchor="rb")
    # vertical marks
    for rd in (210, 300):
        xx = xmap(rd)
        dr.line((xx, top, xx, bottom), fill="#D4DAE3", width=2)
        text(dr, (xx, top - 4), f"r{rd}", 15, False, MUTED, anchor="ma")
    # lines
    series = [
        ("A3 far", a3, "far_c03", "#C94C5B", True),
        ("A3 mid", a3, "mid_c03", "#E59B34", True),
        ("B1 far", b1, "far_c03", "#3B5B92", False),
        ("B1 mid", b1, "mid_c03", "#0E8A8C", False),
    ]
    for name, tr, key, color, dashed in series:
        pts = [(xmap(r["round"]), ymap(r[key])) for r in tr]
        if dashed:
            # manual dashed line
            for i in range(len(pts) - 1):
                x0, y0 = pts[i]; x1, y1 = pts[i + 1]
                steps = max(1, int(math.hypot(x1 - x0, y1 - y0) // 12))
                for k in range(0, steps, 2):
                    t0, t1 = k / steps, min(1, (k + 1) / steps)
                    dr.line((x0 + t0 * (x1 - x0), y0 + t0 * (y1 - y0),
                             x0 + t1 * (x1 - x0), y0 + t1 * (y1 - y0)), fill=color, width=3)
        else:
            dr.line(pts, fill=color, width=4, joint="curve")
        for px, py in pts[::2]:
            dr.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color, outline="white", width=1)
    # legend
    lx, ly = 1040, 120
    for name, _tr, _key, color, dashed in series:
        if dashed:
            for k in range(0, 30, 12):
                dr.line((lx + k, ly, lx + k + 6, ly), fill=color, width=4)
        else:
            dr.line((lx, ly, lx + 28, ly), fill=color, width=5)
        text(dr, (lx + 36, ly), name, 17, False, INK, anchor="lm")
        lx += 110
    # mark B1 r210 / r300 (values in table_08 / README)
    b1_by_rd = {r["round"]: r for r in b1}
    for rd in (210, 300):
        r = b1_by_rd[rd]
        px, py = xmap(rd), ymap(r["mid_c03"])
        dr.ellipse((px - 7, py - 7, px + 7, py + 7), outline=INK, width=2)
    im.save(OUT / "fig_08_d1b_trajectory.png")


def build_readme():
    md = """# 汇报第二节 — 尺度承载与单一合法粗粒度纹理：slide-ready materials

本目录对应两个问题：
1. 远端效果到底由什么尺度承载（几何投影 + D0 envelope/detail/frontier）；
2. 单一合法粗粒度纹理到底能做到什么（D1/D1b + CAP81）。

图按“数据更密、图上文字更少”的风格制作：设置、口径和 caveats 放在本 README，slide 上主要放图和少量标题/坐标/图例，由你口头补充设定。

---

## 对两个标题的判断与建议

你的两个标题**方向是合理的，逻辑上构成递进**：先问 far 由什么尺度承载，再问单一合法粗粒度能做到什么。建议做以下小调整：

### 标题 1：`确定远端效果到底由什么尺度承载`

- **合理**：对应 D0 的 frontier + envelope/detail；这是第二节的起点。
- **建议**：
  - 去掉“确定”（听起来像任务而不是发现），用问句或结论句：
    - 问句：`远端效果由什么尺度承载？`
    - 结论句：`远端效果由合法粗粒度承载，而非 1-px 细节`
  - “尺度”最好明确为 **cell 尺度 / 纹理内部尺度**，因为 slide 还会出现 tile period/w；听众容易混淆。
  - 建议在标题下放一句答案副标题：`~4 board px 的合法粗粒度；detail-only far = 0；更粗 (≥5 px) 会坍塌`。

### 标题 2：`单一合法粗粒度纹理到底能做到什么？`

- **合理**：对应 D1/D1b/CAP81；是第二节的核心问题。
- **建议**：
  - 标题只问“能做到什么”，但实验同样重要的是“做不到什么”：far 可以到 .75–.88，mid 仍只有 .40–.60（CAP81 参考 .87），且不同 checkpoint/schedule 会移动 far–mid 平衡。建议改为：
    - `单一合法粗粒度纹理能做到什么、做不到什么？`
    - 或 `单一合法粗粒度板的能力边界：far 可行，mid 仍差一截`
  - 把“单一合法粗粒度纹理”明确为 **single-scale legal coarse board（N=4, k=1, leaf 8×9）**，避免被理解成“某一个固定 board”；CAP81 也是 coarse leaf 参考，mid 却有 .87，说明不能把“single-scale”简单说成“不能做 mid”。
  - 副标题可写：`far .75–.88；mid .40–.60 vs CAP81 .87；差距部分来自 schedule/optimization，尚未证明是表示上限`。
  - D1b 的 schedule/checkpoint 内容可以在这一页作为第二组数据，也可以单独加一页：`同样的 single-scale 板，换 schedule/checkpoint 能补多少 mid？`

### 是否需要单独一页几何？

你目前两个标题里没有显式写“解析式几何/距离映射”。如果听众需要看到“为什么距离改变有效尺度”，建议：
- 把 `fig_05_geometry_projection.png` 作为标题 1 的左侧/上半页，和 D0 frontier 放同一页；或
- 在标题 1 前加一页过渡：`距离如何映射到有效尺度？`（只放 fig_05 + table_09）。

如果时间有限，两页结构可以保持：Slide 2.1 用 geometry + D0；Slide 2.2 用 D1/D1b。

---

## 建议的 slide 用件

### Slide 2.1 — 远端效果由什么尺度承载？

**主图**：`fig_06_d0_scale_carrier.png`
**几何图（可选/同页）**：`fig_05_geometry_projection.png`
**精确表**：`table_07_d0_components.md`；几何值见 `table_09_geometry_projection.md`

**图上关键事实**：
- D0 far frontier：4 board px 左右仍可用；≥5 board px 后 coverage 快速下降；10 px 基本归零；
- detail-only far coverage 四个 board 都是 0；envelope 保留 full far coverage 的 50–100%；
- near 基本 content-free；mid 的下降程度 board-dependent（EQDP/FULL1 需要 fine detail，CAP81/FAR1 的 envelope 自己较高）。
- 几何映射：3.1/7/15 m 时一个相机像素分别覆盖约 0.55/1.25/2.68 board px；4 board px cell 在 15 m 约 1.5 image px。

### Slide 2.2 — 单一合法粗粒度纹理能做到什么、做不到什么？

**主图**：`fig_07_d1_single_scale_arms.png`
**轨迹图（可选/同页）**：`fig_08_d1b_trajectory.png`
**精确表**：`table_08_d1_arms.md`；轨迹 CSV 见 `table_10_d1_trajectory.csv`

**图上关键事实**：
- D1：N=4 k=1（A3）final far .750 / mid .400 / near 1.000；N=5 k=1（A1）far .375 / mid .400 / near .833；k=0 两个 arm far=0；说明 N=4、k=1 是重要选择；
- D1b B1 all-frame r300：far .875 / mid .600；r210：far .8125 / mid .733；B2 far-protect：far .125 / mid .333；
- CAP81 参考：far .750 / mid .867；
- 结论：单一合法粗粒度板**能把 far 做到 .75–.88**，但 mid 仍只有 .40–.60（除 CAP81 的 .87）；mid 差距部分来自 schedule/checkpoint，没有被证明是 single-scale representation limit。

### 可选独立页 — 同样的单尺度板，调度/checkpoint 影响多大？

用 `fig_08_d1b_trajectory.png` + `table_08_d1_arms.md` 的 B1 r210/r300、B2 即可。
D1 A3 的 far-only→all-frame 与 D1b B1 的 all-frame 轨迹对比，B1 r210 mid .733 vs r300 .60，CAP81 mid .87 作为参考线。

---

## 口径与 caveats（供口头补充）

- D0 的 `area4` 是 faithful forward；`full`、`envelope`、`detail` 都是 post-hoc 分解/coarsening，不是重新训练；
  frontier 是 trained fine solution 的后处理 coarsening，lower-bound reference；D1 才是 retrained coarse-class reachability。
- D0 frontier 图里的 `cell2..cell10` 是 post-hoc coarsening；`envelope` cell ≈2.67 board px 是单独构造；两条不是同一条曲线。
- D1/D1b 是探索性单次 run；后续可复现性实验发现 far 成功对 seed/run 敏感；D1b B1 最终结果不是稳定 recipe。
- B1 r210 与 r300 的差异（far .81/mid .73 vs far .88/mid .60）是 checkpoint 选择问题；D1b final r300 是 pre-registered primary，但 r210 是 balanced checkpoint，二者不能混着引用。
- D1/D1b 的 mid gap 没有被证明是 single-scale representation limit；D1b 明确把它部分归因于 schedule/optimization。
- 几何表里 `r_min` 尚未由 P0 校准，1.5–2 px 只是设计暂定值；far/mid/near 距离分为 8.57–14.48 / 4.56–8.29 / 3.08–4.32 m。

---

## 文件清单

| 文件 | 类型 | 用途 |
|---|---|---|
| `fig_05_geometry_projection.png` | 图 | 距离 → cell 投影像素尺度；可作 Slide 2.1 左图或独立几何页 |
| `fig_06_d0_scale_carrier.png` | 图 | D0 far/mid frontier（4 boards + envelope）与 full/envelope/detail band profile |
| `fig_07_d1_single_scale_arms.png` | 图 | D1/D1b arms + CAP81 的 far/mid/near coverage |
| `fig_08_d1b_trajectory.png` | 图 | D1 A3 vs D1b B1 训练轨迹（far/mid coverage + CAP81 参考线） |
| `table_07_d0_components.md` / `.csv` | 表 | full/envelope/detail × 4 boards × 3 bands 精确 mean/c03 |
| `table_08_d1_arms.md` / `.csv` | 表 | D1/D1b/CAP81 各 arm 的 far/mid/near mean/c03 |
| `table_09_geometry_projection.md` / `.csv` | 表 | cell × distance 的投影像素值 |
| `table_10_d1_trajectory.csv` | 表 | A3/B1 每 10 round 的 far/mid/near coverage |
| `build_assets.py` | 脚本 | 从 archived results 重新生成以上所有图表 |
"""
    (OUT / "README.md").write_text(md, encoding="utf-8")


def main():
    d0, frontier = read_d0()
    build_tables(d0, frontier)
    build_geometry_figure()
    build_d0_figure(d0, frontier)
    build_d1_arms_figure(d0)
    build_trajectory_figure(d0)
    build_readme()
    print("wrote assets to", OUT)


if __name__ == "__main__":
    main()
