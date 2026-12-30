# 物理合法化后：far 可恢复，mid 仍是短板

全 37 帧；coverage@0.3；`mean / c03`。D1/D1b/D3a 为训练类单次 run/checkpoint；CAP81 为 D0 area4 参考。

| board / checkpoint | far mean / c03 | mid mean / c03 | near mean / c03 |
|---|---|---|---|
| CAP81 (leaf ref, D0 area4) | 0.366 / 0.750 | 0.434 / 0.867 | 0.651 / 1.000 |
| D1 A3 final r300 | 0.366 / 0.750 | 0.204 / 0.400 | 0.591 / 1.000 |
| D1b B1 final r300 | 0.413 / 0.875 | 0.331 / 0.600 | 0.647 / 1.000 |
| D3a const/seed2024 r250 | 0.441 / 1.000 | 0.321 / 0.667 | 0.624 / 1.000 |

注：CAP81 mid .867 > D1/D1b/D3a；因此 mid 差距没有被证明是 single-scale representation limit，
D1b 将其部分归因于 schedule/optimization。D1/D1b/D3a 是 single-run/单 anchor 的探索性证据，
后续可复现性实验发现 far 成功对 seed/run 敏感，不要把它们写成稳定 baseline。