# 实验目录约定（experiments/）

这个目录放**实验性、诊断性、一次性的代码**，不属于方法本身。目录按研究阶段组织；
`src/` 仍是可发布的方法代码，实验脚本不修改方法逻辑。

## 为什么单独放

`src/` 是方法的可发布面：
- 它是所有训练脚本的 import 根（`from utils.assemble import ...`），
- 它会被 `shutil.copy` 进每个 run 目录作为复现快照，
- 它对“新参数必须默认历史行为”有硬约束。

探针（probe）不需要也不应该动这些。历史上 `src/ab_prefilter.py`、`src/diag_determinism.py`
混在方法代码里，结果要靠 `CLAUDE.md` 额外解释——这就是这个目录存在的原因。

## 目录结构

```
experiments/
  README.md                              # 本文件
  lib.py                                 # 共享的前向/部署/渲染探针库
  probes/
    pre_scale_multiplex/                 # 2026-12-11 之前的早期探针（E1-E3、far-range、interval 等）
      README.md
      <name>.py / <name>.SETUP.md
      launch_design_2gpu.sh              # pre-E4 design run
    scale_multiplex/                     # 当前 scale-multiplex 主线，按阶段组织
      README.md
      d0_scale_frontier/                 # D0: envelope/frontier pre-analysis
      d1_legal_envelope/                 # D1/D1b: legal-envelope retraining + robustness
      d2_scale_multiplex/                # D2: grid/preflight, Stage 1 probe/runner/self-tests
      d3_trajectory_objective/           # D3: objective/schedule/reproducibility analysis + launchers
```

- 当前存在性问题与 Stage 1.5 暂缓见
  [`../docs/scale_multiplex/00_scale_channel_existence_review.md`](../docs/scale_multiplex/00_scale_channel_existence_review.md)。
  该复审**尚未实现任何新实验**；在它冻结协议前不要往这些目录里加新探针。
- 每个探针/阶段的具体脚本、启动命令与对应文档见
  [`probes/scale_multiplex/README.md`](probes/scale_multiplex/README.md) 和
  [`probes/pre_scale_multiplex/README.md`](probes/pre_scale_multiplex/README.md)。

**结果不写在这里。** 所有实验输出统一落在仓库已有的 `results/` 下：

```
results/temporal/structural_probe/<YYYYmmdd-HHMMSS>/
results/temporal/scale_multiplex/<stage>/...
```

这与 `results/temporal/{distance,resolution,sweep,multiscale,phase0,phase1,probing}/`
的既有约定一致：一个问句一个目录。`results/` 是 git-ignored 的，所以结果不进版本库，
**代码进版本库**。

## 运行

必须**在仓库根目录**、用路径调用（因为 config 里是 GPU 盒子上的绝对路径）：

```bash
# 旧探针
python experiments/probes/pre_scale_multiplex/structural_probe.py \
    --cfg src/config/temporal/deeppruner.py \
    --set exp.gpu=0

# 当前主线（示例：D2 Stage 1）
OVERWRITE=1 STEP=probe_c GPU=7 \
  bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
```

路径约定随目录深度变化：
- `experiments/probes/pre_scale_multiplex/*.py`：仓库根是 `Path(__file__).resolve().parents[3]`；
- `experiments/probes/scale_multiplex/<stage>/*.py`：仓库根是 `Path(__file__).resolve().parents[4]`；
- `src/` 下的脚本能直接 `from utils.x import y`，因为 Python 把脚本自身目录放进
  `sys.path[0]`；实验脚本需显式 `sys.path.insert(0, str(ROOT / "src"))`（`experiments/lib.py`
  同样处理）。

`experiments/lib.py` 负责共享的 board/deployment/渲染/评分工具，被 D0/D1/D3 和当前
Stage 1 runner 使用；旧探针也按需复用它。

## 约定

1. 一个探针只回答**一个**问题，判据写在 `*.SETUP.md` 里，先写死再跑。
2. 只做前向、不训练；不改 `src/`、不改 `utils/`（训练 fork 属 `src/` 的独立脚本）。
3. 输出必须带 `manifest.json`（git rev、argv、解析后的 config 关键项、输入文件的 sha256），
   否则三个月后没人知道那张图是哪四块板子跑出来的。
4. 两个探针开始共用代码时，再提取 `experiments/lib.py`；在此之前不要预建。
5. 阶段脚本按阶段分目录；启动脚本中的路径与仓库根相对，目录整理后保持可运行。
