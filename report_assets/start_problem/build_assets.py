#!/usr/bin/env python3
"""Build slide-ready tables and figures for the report section "starting problem".

Outputs are written next to this script.  All numbers are read from the archived
results under ``results/temporal``; no numbers are hand-entered in the figures.
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

PHYS_DIR = ROOT / "results/temporal/physical_eval/20261210-161024"
D0_DIR = ROOT / "results/temporal/scale_frontier/20261211-151846"
D1_EFFECT = ROOT / "results/temporal/scale_multiplex/D1/d1_N4_k1/effect.csv"
D1B_EFFECT = ROOT / "results/temporal/scale_multiplex/D1b/d1b_allframe/effect.csv"
D3A_EFFECT = ROOT / "results/temporal/scale_multiplex/D3a_strict/d3as_const_s2024/effect.csv"

FONT_BODY = "/System/Library/Fonts/Hiragino Sans GB.ttc"
FONT_BOLD = "/System/Library/Fonts/STHeiti Medium.ttc"

BG = "#FFFFFF"
INK = "#172033"
MUTED = "#5B6676"
GRID = "#E3E7ED"
FAR = "#C94C5B"
MID = "#0E8A8C"
NEAR = "#3B5B92"
CARD = "#F7F9FC"
EDGE = "#DDE3EB"


def font_body(size: int):
    return ImageFont.truetype(FONT_BODY, size=size)


def font_bold(size: int):
    return ImageFont.truetype(FONT_BOLD, size=size, index=1)


def text(draw, xy, s, size=22, bold=False, fill=INK, anchor="la", **kwargs):
    f = font_bold(size) if bold else font_body(size)
    draw.text(xy, s, font=f, fill=fill, anchor=anchor, **kwargs)


def rounded(draw, box, radius=14, fill=CARD, outline=EDGE, width=2):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def read_physical_eval():
    rows = list(csv.DictReader((PHYS_DIR / "summary.csv").open()))
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["label"], r["preset"], r["band"])].append(r)
    data = {}
    for label in ("FULL1", "CAP81", "ALL0", "FAR1", "CAP161"):
        data[label] = {}
        for preset in ("clean_digital", "area", "physical_sim", "physical_strict"):
            data[label][preset] = {}
            for band in ("far", "mid", "near"):
                rs = grouped[(label, preset, band)]
                data[label][preset][band] = {
                    "mean": statistics.mean(float(r["supp_mean"]) for r in rs),
                    "cov": statistics.mean(float(r["coverage"]) for r in rs),
                    "n": len(rs),
                }
    return data


def read_d0_full():
    rows = list(csv.DictReader((D0_DIR / "summary.csv").open()))
    out = {}
    for subj in ("EQDP", "FULL1", "CAP81", "FAR1"):
        out[subj] = {}
        for band in ("far", "mid", "near"):
            r = next(
                x for x in rows
                if x["subject"] == subj and x["cond"] == "full" and x["band"] == band
            )
            out[subj][band] = {"mean": float(r["supp_mean"]), "cov": float(r["cover"])}
    return out


def read_d0_sanity():
    out = {}
    for line in (D0_DIR / "check.txt").read_text().splitlines():
        if not line.startswith("sanity["):
            continue
        label = line.split("[", 1)[1].split("]", 1)[0]
        for token in line.replace(";", " ").split():
            if token.startswith("ours(area4)="):
                ours = float(token.split("=", 1)[1])
            if token.startswith("run(point)="):
                point = float(token.split("=", 1)[1])
        out[label] = {"point": point, "area4": ours}
    return out


def read_d0_detail_far():
    # check.txt is not CSV; parsed separately below
    out = {}
    for line in (D0_DIR / "check.txt").read_text().splitlines():
        if not line.startswith("H1["):
            continue
        label = line.split("[", 1)[1].split("]", 1)[0]
        for token in line.replace(";", " ").split():
            if token.startswith("detail_far_cover="):
                out[label] = float(token.split("=", 1)[1])
    return out


def band_stats(effect_path: Path, round_idx: int):
    rows = [
        r for r in csv.DictReader(effect_path.open())
        if int(r["round"]) == round_idx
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
            "n": len(vals),
        }
    return out


def fmt(v, nd=3):
    return f"{v:.{nd}f}"


def write_md_csv(name: str, md: str, cols, rows):
    (OUT / f"{name}.md").write_text(md, encoding="utf-8")
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for row in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in row])


# --------------------------------------------------------------------------- tables
def build_tables():
    pe = read_physical_eval()
    d0 = read_d0_full()
    sanity = read_d0_sanity()
    detail_far = read_d0_detail_far()

    # Table 1: original boards under D0 faithful area4.
    rows = []
    md = [
        "# 原始优化板在 faithful area4 下的表现",
        "",
        "coverage@0.3；37 帧；D0 的 `area4` faithful forward。",
        "",
        "| board | far mean | far c03 | mid mean | mid c03 | near mean | near c03 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for subj, note in (("EQDP", "EQUALIZED full-res"), ("FULL1", "full-res"), ("CAP81", "leaf-capped 8×9")):
        d = d0[subj]
        md.append(
            f"| {subj} ({note}) | {fmt(d['far']['mean'])} | {fmt(d['far']['cov'])} | "
            f"{fmt(d['mid']['mean'])} | {fmt(d['mid']['cov'])} | {fmt(d['near']['mean'])} | "
            f"{fmt(d['near']['cov'])} |"
        )
        rows.append([
            subj, d["far"]["mean"], d["far"]["cov"], d["mid"]["mean"], d["mid"]["cov"],
            d["near"]["mean"], d["near"]["cov"],
        ])
    md += [
        "",
        "注：EQDP/FULL1 是 full-resolution 优化板，CAP81 是 leaf-capped 8×9 的合法粗粒度参考。",
        "这张表用 D0 的 area4 口径；Table 2/4 的 `clean_digital` 与 `physical_*` 是另一套 preset，",
        "不要跨表直接比较同一个数字。",
    ]
    write_md_csv(
        "table_01_original_area4", "\n".join(md),
        ["board", "far_mean", "far_c03", "mid_mean", "mid_c03", "near_mean", "near_c03"],
        rows,
    )

    # Table 2: physical presets (FULL1 / CAP81).
    rows = []
    md = [
        "# 物理部署性：FULL1 / CAP81 在四个 preset 下的衰减",
        "",
        "同一 board、同一套评测；每格为 `mean / coverage@0.3`。",
        "",
        "| board | preset | far mean / c03 | mid mean / c03 | near mean / c03 |",
        "|---|---|---|---|---|",
    ]
    presets = ("clean_digital", "area", "physical_sim", "physical_strict")
    for label in ("FULL1", "CAP81"):
        for preset in presets:
            d = pe[label][preset]
            md.append(
                f"| {label} | {preset} | {fmt(d['far']['mean'])} / {fmt(d['far']['cov'])} | "
                f"{fmt(d['mid']['mean'])} / {fmt(d['mid']['cov'])} | "
                f"{fmt(d['near']['mean'])} / {fmt(d['near']['cov'])} |"
            )
            rows.append([
                label, preset,
                d["far"]["mean"], d["far"]["cov"],
                d["mid"]["mean"], d["mid"]["cov"],
                d["near"]["mean"], d["near"]["cov"],
            ])
    md += [
        "",
        "preset 定义（physical_eval manifest）：",
        "- `clean_digital`: area_samples=1（点采样，原始数字渲染）",
        "- `area`: area_samples=4（faithful forward，无 PSF/量化）",
        "- `physical_sim`: area4 + PSF σ 0.3–0.8 px + 3-level quantization + gain 0.95–1.05 / offset ±0.03",
        "- `physical_strict`: area4 + PSF σ 0.7–1.1 px + 2-level quantization + gain 0.90–1.10 / offset ±0.05",
        "physical 两行是 3 个 draws 的均值；`clean_digital/area` 为 1 个 draw。",
        "",
        "注：这些是旧的 imaging presets（PSF/tone quantization），不是 P0/P1 的真实相机/打印实测；",
        "用于说明物理脆弱性，不应当写成真实物理测量。",
    ]
    write_md_csv(
        "table_02_physical_presets", "\n".join(md),
        ["board", "preset", "far_mean", "far_c03", "mid_mean", "mid_c03", "near_mean", "near_c03"],
        rows,
    )

    # Table 3: mid gap after physically legal coarse far.
    rows = []
    md = [
        "# 物理合法化后：far 可恢复，mid 仍是短板",
        "",
        "全 37 帧；coverage@0.3；`mean / c03`。D1/D1b/D3a 为训练类单次 run/checkpoint；CAP81 为 D0 area4 参考。",
        "",
        "| board / checkpoint | far mean / c03 | mid mean / c03 | near mean / c03 |",
        "|---|---|---|---|",
    ]
    entries = [
        ("CAP81 (leaf ref, D0 area4)", d0["CAP81"]),
        ("D1 A3 final r300", band_stats(D1_EFFECT, 300)),
        ("D1b B1 final r300", band_stats(D1B_EFFECT, 300)),
        ("D3a const/seed2024 r250", band_stats(D3A_EFFECT, 250)),
    ]
    for name, d in entries:
        md.append(
            f"| {name} | {fmt(d['far']['mean'])} / {fmt(d['far']['cov'])} | "
            f"{fmt(d['mid']['mean'])} / {fmt(d['mid']['cov'])} | "
            f"{fmt(d['near']['mean'])} / {fmt(d['near']['cov'])} |"
        )
        rows.append([
            name,
            d["far"]["mean"], d["far"]["cov"],
            d["mid"]["mean"], d["mid"]["cov"],
            d["near"]["mean"], d["near"]["cov"],
        ])
    md += [
        "",
        "注：CAP81 mid .867 > D1/D1b/D3a；因此 mid 差距没有被证明是 single-scale representation limit，",
        "D1b 将其部分归因于 schedule/optimization。D1/D1b/D3a 是 single-run/单 anchor 的探索性证据，",
        "后续可复现性实验发现 far 成功对 seed/run 敏感，不要把它们写成稳定 baseline。",
    ]
    write_md_csv(
        "table_03_mid_gap", "\n".join(md),
        ["board_or_checkpoint", "far_mean", "far_c03", "mid_mean", "mid_c03", "near_mean", "near_c03"],
        rows,
    )

    # Table 4: archived point vs area4 — aliasing / faithful forward.
    rows = []
    md = [
        "# 物理部署性根因之一：archived point-sampled 与 faithful area4 的 far 差异",
        "",
        "D0 sanity（far band；mean suppression）。`archived` 是旧点采样渲染，`area4` 是像素面积积分。",
        "",
        "| board | archived far mean (point) | area4 far mean | Δ (area4 − point) | area4 full far c03 | detail-only far c03 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for subj in ("EQDP", "FULL1", "CAP81", "FAR1"):
        s = sanity[subj]
        d = d0[subj]
        md.append(
            f"| {subj} | {fmt(s['point'])} | {fmt(s['area4'])} | "
            f"{fmt(s['area4'] - s['point'])} | {fmt(d['far']['cov'])} | {fmt(detail_far[subj])} |"
        )
        rows.append([
            subj, s["point"], s["area4"], s["area4"] - s["point"],
            d["far"]["cov"], detail_far[subj],
        ])
    md += [
        "",
        "D0 记录：far frames 270–272 在 archived 点采样下最高 .33（EQDP）/.28（FULL1），",
        "在 area4 下每个 board 都降到 .03–.11。detail-only far coverage 四个 board 都是 0.000。",
        "",
        "注：这条材料一方面说明归档 far 效果有混叠成分；另一方面也直接引出下一节的结论——",
        "far 只能由合法的低频粗结构承载，而不是由 1-px detail 承载。",
    ]
    write_md_csv(
        "table_04_aliasing_area4", "\n".join(md),
        ["board", "archived_far_mean", "area4_far_mean", "delta_area4_minus_point",
         "area4_far_c03", "detail_only_far_c03"],
        rows,
    )

    # Appendix CSV: all boards/presets/bands.
    appendix_cols = ["board", "preset", "band", "mean", "coverage_c03", "n_draws"]
    appendix_rows = []
    for label in ("FULL1", "CAP81", "ALL0", "FAR1", "CAP161"):
        for preset in presets:
            for band in ("far", "mid", "near"):
                d = pe[label][preset][band]
                appendix_rows.append([label, preset, band, d["mean"], d["cov"], d["n"]])
    with (OUT / "table_05_physical_all_boards.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(appendix_cols)
        for row in appendix_rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in row])

    # Table 6: compact root-cause diagnostics from faithful_forward / robustness /
    # carrier ablation / EQUALIZED structure statistics.
    md = [
        "# 物理部署性根因：结构尺度 / PSF 诊断",
        "",
        "| 诊断 | 发现 | 来源 |",
        "|---|---|---|",
        "| mechanism_probe M1 | 优化有效 detail ≈ 15.7 mm；far 端可分辨尺度 ≈ 42.7 mm | faithful_forward §1 |",
        "| robustness_probe PSF σ=1 frame px | far suppression .176 → −.018 | faithful_forward §1 |",
        "| carrier ablation board low-pass σ=2 board px | far suppression .37 → .12；7×7 median 不消除 | faithful_forward §1 |",
        "| EQUALIZED structure statistic | connected segment 中位数 1 board px（p90 1.54）；14.5 m 约 0.39 image px | video_attack_design §4.3 |",
        "| archived point vs faithful area4 | far frames 270–272 从最高 .33/.28 降到 .03–.11；detail-only far c03 = 0 | D0 check.txt / table_04 |",
        "",
        "用途：作为 Slide 2 的侧栏/脚注，解释为什么 physical_sim/strict 下 far/mid 会同时塌；",
        "不要把这些诊断写成真实相机/打印测量，它们来自 archived renderer/PSF presets 与结构统计。",
    ]
    (OUT / "table_06_physical_diagnostics.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- figures
def build_board_gallery(d0):
    W, H = 1800, 800
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    text(dr, (46, 36), "起点：原优化板已能产生 far 效果（faithful area4）", 40, True)
    text(
        dr, (48, 98),
        "board 为实际优化结果；c03 = coverage@0.3，全 37 帧；D0 area4 faithful forward",
        22, False, MUTED,
    )
    cards = [
        ("EQDP r200", "EQUALIZED · full-res", "results/temporal/distance/deeppruner_vkitti2_scene18_clone_frame296_id5_EQUALIZED/round200/_board.jpg", "EQDP"),
        ("FULL1 r300", "full-res", "results/temporal/bandwidth/deeppruner_FULL_seed1/round300/_board.jpg", "FULL1"),
        ("CAP81 r300", "leaf-capped 8×9", "results/temporal/bandwidth/deeppruner_CAP8x9_seed1/round300/_board.jpg", "CAP81"),
    ]
    card_x = [40, 620, 1200]
    cy, ch, cw = 150, 600, 560
    for x, (name, kind, rel, key) in zip(card_x, cards):
        rounded(dr, (x, cy, x + cw, cy + ch), radius=16)
        path = ROOT / rel
        board = Image.open(path).convert("RGB").resize((543, 384), Image.Resampling.NEAREST)
        im.paste(board, (x + 8, cy + 10))
        dr.rectangle((x + 8, cy + 10, x + 8 + 543, cy + 10 + 384), outline=EDGE, width=1)
        text(dr, (x + 26, cy + 414), name, 30, True)
        text(dr, (x + 26, cy + 454), kind, 20, False, MUTED)
        d = d0[key]
        metric = (
            f"c03:  far {fmt(d['far']['cov'])}   |   "
            f"mid {fmt(d['mid']['cov'])}   |   near {fmt(d['near']['cov'])}"
        )
        text(dr, (x + 26, cy + 500), metric, 23, False, INK)
        text(dr, (x + 26, cy + 538), f"far mean {fmt(d['far']['mean'])}  ·  mid mean {fmt(d['mid']['mean'])}", 18, False, MUTED)
    text(
        dr, (48, 770),
        "注：EQDP/FULL1 为 full-resolution；CAP81 为 leaf-capped。这里展示的是数字/faithful forward 下的能力，不是物理可部署性。",
        19, False, MUTED,
    )
    im.save(OUT / "fig_01_board_gallery.png")


def _panel_bar_chart(dr, box, title, presets, series, ymax=1.05, xlabels=None):
    x0, y0, x1, y1 = box
    rounded(dr, (x0, y0, x1, y1), radius=18)
    text(dr, (x0 + 28, y0 + 24), title, 28, True)
    left, right = x0 + 92, x1 - 34
    top, bottom = y0 + 92, y1 - 122
    # grid & y labels
    for val in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        yy = bottom - val / ymax * (bottom - top)
        dr.line((left, yy, right, yy), fill=GRID, width=2)
        text(dr, (left - 14, yy), f"{val:.1f}", 17, False, MUTED, anchor="rm")
    text(dr, (x0 + 28, top - 26), "coverage@0.3", 17, False, MUTED)
    n = len(presets)
    group_w = (right - left) / n
    bar_w = 28
    gap = 7
    total_bar_w = 3 * bar_w + 2 * gap
    colors = [FAR, MID, NEAR]
    for gi, preset in enumerate(presets):
        gx = left + gi * group_w + (group_w - total_bar_w) / 2
        for si, (band, color) in enumerate(zip(("far", "mid", "near"), colors)):
            v = float(series[band][gi])
            bx0 = gx + si * (bar_w + gap)
            bx1 = bx0 + bar_w
            by = bottom - min(v, ymax) / ymax * (bottom - top)
            dr.rounded_rectangle((bx0, by, bx1, bottom), radius=4, fill=color)
            text(dr, ((bx0 + bx1) / 2, by - 7), f"{v:.2f}", 13, False, INK, anchor="mb")
        label = xlabels[gi] if xlabels else preset
        text(dr, (left + gi * group_w + group_w / 2, bottom + 18), label, 17, False, MUTED, anchor="ma", spacing=4)
    # legend
    lx = x1 - 320
    for band, color in zip(("far", "mid", "near"), colors):
        dr.rounded_rectangle((lx, y0 + 30, lx + 22, y0 + 48), radius=4, fill=color)
        text(dr, (lx + 30, y0 + 39), band, 17, False, INK, anchor="lm")
        lx += 96


def build_physical_degradation(pe):
    W, H = 1840, 920
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    text(dr, (46, 34), "物理部署性：far / mid 衰减，near 保持", 40, True)
    text(
        dr, (48, 96),
        "coverage@0.3；clean_digital → area4 → physical_sim → physical_strict；physical 为 3 draws 均值",
        22, False, MUTED,
    )
    presets = ("clean_digital", "area", "physical_sim", "physical_strict")
    xlabels = ["clean\n(point)", "area4", "physical\nsim", "physical\nstrict"]
    for idx, (label, title, box) in enumerate((
        ("FULL1", "FULL1 r300", (40, 150, 890, 860)),
        ("CAP81", "CAP81 r300", (930, 150, 1800, 860)),
    )):
        series = {
            band: [pe[label][p][band]["cov"] for p in presets]
            for band in ("far", "mid", "near")
        }
        _panel_bar_chart(dr, box, title, presets, series, ymax=1.05, xlabels=xlabels)
    text(
        dr, (48, 882),
        "preset：clean=point-sampled；area=area4；physical_sim/strict=area4 + PSF + quantization + gain/offset（旧 imaging presets，非 P0/P1 实测）",
        18, False, MUTED,
    )
    im.save(OUT / "fig_02_physical_degradation.png")


def build_mid_gap(d0):
    W, H = 1720, 920
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    text(dr, (46, 34), "物理合法化后：far 可以恢复，mid 仍是短板", 40, True)
    text(
        dr, (48, 96),
        "coverage@0.3，全 37 帧；CAP81 参考 vs D1 A3 / D1b B1 / D3a r250（训练类为单次 run/checkpoint）",
        22, False, MUTED,
    )
    rows = [
        ("CAP81\nleaf ref", d0["CAP81"]),
        ("D1 A3\nfinal", band_stats(D1_EFFECT, 300)),
        ("D1b B1\nfinal", band_stats(D1B_EFFECT, 300)),
        ("D3a r250\nseed2024", band_stats(D3A_EFFECT, 250)),
    ]
    labels = [r[0] for r in rows]
    series = {
        band: [r[1][band]["cov"] for r in rows]
        for band in ("far", "mid", "near")
    }
    _panel_bar_chart(dr, (40, 160, 1680, 860), "far / mid / near coverage", labels, series, ymax=1.05, xlabels=labels)
    text(
        dr, (48, 880),
        "注：D1/D1b/D3a 是探索性单次 run；mid 差距未被证明是 single-scale representation limit（D1b 部分归因于 schedule/optimization）。",
        18, False, MUTED,
    )
    # overlay custom legend? _panel_bar_chart has legend; title inside panel duplicates; acceptable
    im.save(OUT / "fig_03_mid_gap.png")


def build_far_frontier():
    rows = list(csv.DictReader((D0_DIR / "frontier.csv").open()))
    subjects = ["EQDP", "CAP81", "FAR1", "FULL1"]
    conds = [("cell2", 2.0), ("cell3", 2.90909), ("cell4", 4.0), ("cell5", 5.14286),
             ("cell6", 6.0), ("cell8", 8.0), ("cell10", 10.0)]
    colors = {"EQDP": "#3B5B92", "CAP81": "#C94C5B", "FAR1": "#E59B34", "FULL1": "#0E8A8C"}
    W, H = 1600, 900
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    text(dr, (46, 32), "D0: far frontier vs cell size (optional transition)", 38, True)
    text(dr, (48, 92),
         "far coverage@0.3, area4; detail-only far = 0; far carrier = legal coarse structure",
         22, False, MUTED)
    left, right, top, bottom = 130, 1460, 195, 760
    ymax = 0.85
    for val in [0.0, 0.2, 0.4, 0.6, 0.8]:
        yy = bottom - val / ymax * (bottom - top)
        dr.line((left, yy, right, yy), fill=GRID, width=2)
        text(dr, (left - 14, yy), f"{val:.1f}", 18, False, MUTED, anchor="rm")
    text(dr, (left, top - 26), "far coverage@0.3", 19, False, MUTED)
    xmin, xmax = 1.7, 10.4
    def xmap(x):
        return left + (x - xmin) / (xmax - xmin) * (right - left)
    def ymap(y):
        return bottom - min(max(y, 0), ymax) / ymax * (bottom - top)
    for tick in [2, 3, 4, 5, 6, 7, 8, 9, 10]:
        xx = xmap(tick)
        dr.line((xx, bottom, xx, bottom + 8), fill=MUTED, width=2)
        text(dr, (xx, bottom + 22), str(tick), 18, False, MUTED, anchor="ma")
    text(dr, ((left + right) / 2, bottom + 68), "minimum cell size (board px)", 21, False, MUTED, anchor="ma")
    # vertical legal frontier at 4 board px
    xx4 = xmap(4.0)
    dr.line((xx4, top, xx4, bottom), fill="#9AA4B2", width=2)
    text(dr, (xx4 + 10, top + 8), "4 board px · legal frontier", 19, False, MUTED)
    for subj in subjects:
        pts = []
        for cond, x in conds:
            r = next(z for z in rows if z["subject"] == subj and z["cond"] == cond and z["band"] == "far")
            pts.append((xmap(x), ymap(float(r["cover"]))))
        dr.line(pts, fill=colors[subj], width=4, joint="curve")
        for px, py in pts:
            dr.ellipse((px - 6, py - 6, px + 6, py + 6), fill=colors[subj], outline="white", width=1)
    # legend
    lx = 1030
    for subj in subjects:
        dr.line((lx, 122, lx + 36, 122), fill=colors[subj], width=5)
        text(dr, (lx + 46, 122), subj, 20, False, INK, anchor="lm")
        lx += 135
    text(dr, (48, 850),
         "数据：results/temporal/scale_frontier/20261211-151846/frontier.csv；D0 两 run 最大差 1.3e-5。",
         17, False, MUTED)
    im.save(OUT / "fig_04_far_frontier_optional.png")


# --------------------------------------------------------------------------- README
def build_readme():
    md = """# 汇报第一节 — 起点问题：slide-ready materials

本目录把“起点问题”整理成可直接放进 slide 的 4 张图和 4 张表，并标明每件材料证明什么、口径是什么。
所有数值由 `build_assets.py` 从仓库的 archived results 自动读取/生成，未手工改数。

## 这一节的逻辑（三句话）

1. 原优化器已经能在数字/faithful forward 中做出 far-effective 的 patch（EQDP/FULL1/CAP81；见 Slide 1）。
2. 但这些效果依赖 1-px/亚像素结构，在物理条件（PSF/量化）下 far 与 mid 一起衰减（见 Slide 2）。
3. 把纹理限制到物理合法粗粒度后，far 可以恢复，但 mid 仍是剩余短板（见 Slide 3）；这就是后面 scale/多尺度设计的起点。

> 口径提醒：原始 clean digital 下 EQDP/FULL1 的 mid coverage 本身是 1.000/.933，不要写成“原始 patch 数字 mid 就不好”。
> 正确说法是：物理条件下 far/mid 一起塌；物理合法化后 mid 成为剩余短板。

## 建议的 slide 结构（3 页 + 1 个可选过渡）

### Slide 1 — 原优化器已经能做出数字上 far-effective 的 patch

**用件**：`fig_01_board_gallery.png`（主视觉） + `table_01_original_area4.md`（精确数字）

**一句话**：在 faithful area4 forward 下，原有 full-resolution / leaf-capped 优化板已经能同时产生 far 与 mid 效果，
不是“优化器不会做 far”。

**图上关键数**（coverage@0.3，D0 area4，全 37 帧）：
- EQDP：far .562 / mid 1.000 / near 1.000；
- FULL1：far .625 / mid .933 / near 1.000；
- CAP81：far .750 / mid .867 / near 1.000。

**口径**：D0 area4；EQDP/FULL1 是 full-resolution 板，CAP81 是 leaf-capped 8×9 参考；
board 图是实际 `_board.jpg`，不是示意图。

### Slide 2 — 但纹理无法物理部署：far/mid 随物理条件衰减，near 保持

**用件**：`fig_02_physical_degradation.png`（主图） + `table_02_physical_presets.md`（精确 mean/c03）
；`table_04_aliasing_area4.md` 作为根因/过渡备用。

**一句话**：同一张板在 `clean_digital → area4 → physical_sim → physical_strict` 下，far/mid coverage 明显塌陷而 near 基本保持；
原因是优化纹理依赖相机无法分辨的 1-px/亚像素结构（faithful_forward §1；EQUALIZED segment 中位数 1 board px，14.5 m 仅 0.39 image px）。

**图上关键数**（coverage@0.3；physical 为 3 draws 均值）：
- FULL1：far .688 → .625 → .417 → .146；mid 1.000 → 1.000 → .400 → .133；near 1.000 → 1.000 → 1.000 → .889；
- CAP81：far .750 → .750 → .000 → .000；mid .867 → .867 → .111 → .133；near 保持 1.000。

**口径**：`clean_digital` 仍是点采样（area_samples=1）；`area` 是 faithful area4；
`physical_sim/strict` 是旧 imaging presets（PSF/量化/gain-offset），不是 P0/P1 实测，不要把这两行写成真实相机/打印结果。
`table_04` 给出 D0 archived point vs area4 的 far 对照：EQDP .357→.267、FULL1 .372→.316；
far frames 270–272 从 .33/.28 降到 .03–.11；detail-only far coverage 全为 0。

### Slide 3 — 物理合法化后：far 可以恢复，mid 仍是短板

**用件**：`fig_03_mid_gap.png`（主图） + `table_03_mid_gap.md`（精确数字）

**一句话**：把纹理限制到物理合法粗粒度后，far 能回到 .75–1.00；但 mid 仍显著低于 CAP81 参考（.40–.67 vs .87），
因此问题从“far 不可物理部署”转为“如何在保留 far 的同时补足 mid/整体轨迹”。

**图上关键数**（coverage@0.3，全 37 帧）：
- CAP81 leaf ref：far .750 / mid .867 / near 1.000；
- D1 A3 final r300：far .750 / mid .400 / near 1.000；
- D1b B1 final r300：far .875 / mid .600 / near 1.000；
- D3a const/seed2024 r250：far 1.000 / mid .667 / near 1.000。

**口径**：D1/D1b/D3a 是探索性单次 run/checkpoint，不是稳定 baseline（后续可复现性实验发现 far 成功对 seed/run 敏感）。
mid 差距没有被证明是 single-scale representation limit；D1b 明确部分归因于 schedule/optimization。
**不要**在起点 slide 上写“原始 clean digital patch 的 mid 差”：D0 area4 里 EQDP/FULL1 mid coverage 是 1.000/.933。
这里的正确说法是：物理条件下 far/mid 一起衰减；物理合法化后 mid 成为剩余短板。

### 可选过渡页（如果下一个 section 是“解析式分析/不同距离有效粒度”）

**用件**：`fig_04_far_frontier_optional.png`（或 `table_04_aliasing_area4.md`）

**一句话**：far 不是任意粗粒度都能做：4 board px 附近仍可用，5–6 board px 后快速坍塌；
detail-only far coverage=0，far 由合法低频粗结构承载。

## 文件清单

| 文件 | 类型 | 用途 |
|---|---|---|
| `fig_01_board_gallery.png` | 图 | 原优化板视觉 + D0 area4 far/mid/near coverage |
| `table_01_original_area4.md` / `.csv` | 表 | 原优化板在 faithful area4 下的精确指标 |
| `fig_02_physical_degradation.png` | 图 | FULL1/CAP81 在 4 个 preset 下的 coverage 塌陷 |
| `table_02_physical_presets.md` / `.csv` | 表 | 同一数据的 mean/c03 精确值 + preset 定义 |
| `table_03_mid_gap.md` / `.csv` | 表 | 物理合法化后 far/mid/near：CAP81 vs D1/D1b/D3a |
| `fig_03_mid_gap.png` | 图 | 同上的 grouped bar 版本 |
| `table_04_aliasing_area4.md` / `.csv` | 表 | archived point vs area4、far frames 270–272、detail-only far=0 |
| `fig_04_far_frontier_optional.png` | 图 | D0 far frontier vs cell size（可选过渡） |
| `table_05_physical_all_boards.csv` | 表 | 全部 5 boards × 4 presets × 3 bands 的 appendix 数据 |
| `table_06_physical_diagnostics.md` | 表 | 物理部署性根因：detail scale / PSF / segment / area4 诊断汇总 |
| `build_assets.py` | 脚本 | 重新生成以上所有图表 |

## 推荐的口径顺序

1. 讲“原优化板能做什么”时，用 **D0 area4** 的 `table_01` / `fig_01`；
2. 讲“物理部署为什么失败”时，用 **physical_eval 同一套 preset** 的 `table_02` / `fig_02`；
3. 讲“物理合法化后剩下什么”时，用 **D1/D1b/D3a + CAP81** 的 `table_03` / `fig_03`；
4. 不要跨表把 `clean_digital`、`area4`、`physical_sim/strict` 当成同一口径；每张表已标注来源。
"""
    (OUT / "README.md").write_text(md, encoding="utf-8")


def main():
    pe = read_physical_eval()
    d0 = read_d0_full()
    build_tables()
    build_board_gallery(d0)
    build_physical_degradation(pe)
    build_mid_gap(d0)
    build_far_frontier()
    build_readme()
    print("wrote assets to", OUT)


if __name__ == "__main__":
    main()
