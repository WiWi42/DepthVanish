# 汇报第二节 — 尺度承载与单一合法粗粒度纹理：slide-ready materials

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
