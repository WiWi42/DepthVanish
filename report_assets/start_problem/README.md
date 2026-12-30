# 汇报第一节 — 起点问题：slide-ready materials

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
