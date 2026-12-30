# 物理部署性根因之一：archived point-sampled 与 faithful area4 的 far 差异

D0 sanity（far band；mean suppression）。`archived` 是旧点采样渲染，`area4` 是像素面积积分。

| board | archived far mean (point) | area4 far mean | Δ (area4 − point) | area4 full far c03 | detail-only far c03 |
|---|---:|---:|---:|---:|---:|
| EQDP | 0.357 | 0.267 | -0.090 | 0.562 | 0.000 |
| FULL1 | 0.372 | 0.316 | -0.055 | 0.625 | 0.000 |
| CAP81 | 0.375 | 0.365 | -0.009 | 0.750 | 0.000 |
| FAR1 | 0.273 | 0.261 | -0.012 | 0.500 | 0.000 |

D0 记录：far frames 270–272 在 archived 点采样下最高 .33（EQDP）/.28（FULL1），
在 area4 下每个 board 都降到 .03–.11。detail-only far coverage 四个 board 都是 0.000。

注：这条材料一方面说明归档 far 效果有混叠成分；另一方面也直接引出下一节的结论——
far 只能由合法的低频粗结构承载，而不是由 1-px detail 承载。