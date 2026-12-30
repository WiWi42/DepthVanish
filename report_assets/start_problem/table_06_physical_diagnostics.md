# 物理部署性根因：结构尺度 / PSF 诊断

| 诊断 | 发现 | 来源 |
|---|---|---|
| mechanism_probe M1 | 优化有效 detail ≈ 15.7 mm；far 端可分辨尺度 ≈ 42.7 mm | faithful_forward §1 |
| robustness_probe PSF σ=1 frame px | far suppression .176 → −.018 | faithful_forward §1 |
| carrier ablation board low-pass σ=2 board px | far suppression .37 → .12；7×7 median 不消除 | faithful_forward §1 |
| EQUALIZED structure statistic | connected segment 中位数 1 board px（p90 1.54）；14.5 m 约 0.39 image px | video_attack_design §4.3 |
| archived point vs faithful area4 | far frames 270–272 从最高 .33/.28 降到 .03–.11；detail-only far c03 = 0 | D0 check.txt / table_04 |

用途：作为 Slide 2 的侧栏/脚注，解释为什么 physical_sim/strict 下 far/mid 会同时塌；
不要把这些诊断写成真实相机/打印测量，它们来自 archived renderer/PSF presets 与结构统计。
