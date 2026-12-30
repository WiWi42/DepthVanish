# D0：full / envelope / detail 的 far / mid / near 表现

area4；全 37 帧；每格 `mean / coverage@0.3`。envelope cell ≈ 2.67 board px；detail 为残差。

| board | component | far mean / c03 | mid mean / c03 | near mean / c03 |
|---|---|---|---|---|
| EQDP | full | 0.267 / 0.562 | 0.420 / 1.000 | 0.669 / 1.000 |
| EQDP | envelope | 0.186 / 0.312 | 0.232 / 0.267 | 0.573 / 1.000 |
| EQDP | detail | -0.005 / 0.000 | 0.082 / 0.067 | 0.604 / 1.000 |
| CAP81 | full | 0.366 / 0.750 | 0.434 / 0.867 | 0.651 / 1.000 |
| CAP81 | envelope | 0.306 / 0.562 | 0.399 / 0.867 | 0.623 / 1.000 |
| CAP81 | detail | -0.018 / 0.000 | 0.079 / 0.200 | 0.563 / 1.000 |
| FAR1 | full | 0.261 / 0.500 | 0.280 / 0.600 | 0.489 / 0.833 |
| FAR1 | envelope | 0.233 / 0.500 | 0.304 / 0.667 | 0.584 / 1.000 |
| FAR1 | detail | -0.012 / 0.000 | 0.054 / 0.067 | 0.514 / 0.833 |
| FULL1 | full | 0.316 / 0.625 | 0.413 / 0.933 | 0.626 / 1.000 |
| FULL1 | envelope | 0.225 / 0.438 | 0.269 / 0.467 | 0.585 / 1.000 |
| FULL1 | detail | -0.019 / 0.000 | 0.043 / 0.000 | 0.584 / 1.000 |

注：detail-only far coverage 四块板均为 0；near 基本 content-free；mid 的下降程度 board-dependent。
