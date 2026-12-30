# 原始优化板在 faithful area4 下的表现

coverage@0.3；37 帧；D0 的 `area4` faithful forward。

| board | far mean | far c03 | mid mean | mid c03 | near mean | near c03 |
|---|---:|---:|---:|---:|---:|---:|
| EQDP (EQUALIZED full-res) | 0.267 | 0.562 | 0.420 | 1.000 | 0.669 | 1.000 |
| FULL1 (full-res) | 0.316 | 0.625 | 0.413 | 0.933 | 0.626 | 1.000 |
| CAP81 (leaf-capped 8×9) | 0.366 | 0.750 | 0.434 | 0.867 | 0.651 | 1.000 |

注：EQDP/FULL1 是 full-resolution 优化板，CAP81 是 leaf-capped 8×9 的合法粗粒度参考。
这张表用 D0 的 area4 口径；Table 2/4 的 `clean_digital` 与 `physical_*` 是另一套 preset，
不要跨表直接比较同一个数字。