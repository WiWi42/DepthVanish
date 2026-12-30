# 物理部署性：FULL1 / CAP81 在四个 preset 下的衰减

同一 board、同一套评测；每格为 `mean / coverage@0.3`。

| board | preset | far mean / c03 | mid mean / c03 | near mean / c03 |
|---|---|---|---|---|
| FULL1 | clean_digital | 0.371 / 0.688 | 0.435 / 1.000 | 0.643 / 1.000 |
| FULL1 | area | 0.308 / 0.625 | 0.410 / 1.000 | 0.628 / 1.000 |
| FULL1 | physical_sim | 0.206 / 0.417 | 0.267 / 0.400 | 0.592 / 1.000 |
| FULL1 | physical_strict | 0.118 / 0.146 | 0.140 / 0.133 | 0.484 / 0.889 |
| CAP81 | clean_digital | 0.381 / 0.750 | 0.443 / 0.867 | 0.652 / 1.000 |
| CAP81 | area | 0.367 / 0.750 | 0.437 / 0.867 | 0.652 / 1.000 |
| CAP81 | physical_sim | 0.009 / 0.000 | 0.098 / 0.111 | 0.583 / 1.000 |
| CAP81 | physical_strict | -0.005 / 0.000 | 0.060 / 0.133 | 0.614 / 1.000 |

preset 定义（physical_eval manifest）：
- `clean_digital`: area_samples=1（点采样，原始数字渲染）
- `area`: area_samples=4（faithful forward，无 PSF/量化）
- `physical_sim`: area4 + PSF σ 0.3–0.8 px + 3-level quantization + gain 0.95–1.05 / offset ±0.03
- `physical_strict`: area4 + PSF σ 0.7–1.1 px + 2-level quantization + gain 0.90–1.10 / offset ±0.05
physical 两行是 3 个 draws 的均值；`clean_digital/area` 为 1 个 draw。

注：这些是旧的 imaging presets（PSF/tone quantization），不是 P0/P1 的真实相机/打印实测；
用于说明物理脆弱性，不应当写成真实物理测量。