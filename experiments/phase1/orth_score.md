# AS-010OV　八个模拟源的配对评分与预标定复核

[评分脚本](../../tools/score_orth.py) · [仅凭公开表复算](../../matlab/verify_orth.m) · [八个物理源](orthogonal_axis.md) · [预标定机会](orth_probes.md) · [对照方法](orth_controls.md)

本轮的两项主读数均用标称回传。对训练未见的 Stribeck 摩擦律，读 `group=novel` 的九选一选择损失 `regret`。对同一鬃毛摩擦律的独立父试验，读 `group=seen` 的摩擦倍率绝对误差 `friction_mae`。两项分别检验方案选择和参数估计。模拟预案的选择结果不能说明实物闭环控制性能。

## 从干净副本复算

按 [AS-009ML](mm_architecture.md) 准备外部官方模块、原 mismatch 训练折、na 和 full 的三个种子权重。MATLAB R2025b 仓库根目录执行以下两条命令，第二条只用于预标定。

```matlab
run('matlab/orthogonal_axis.m')
run('matlab/orth_probes.m')
```

以下为 WSL 的重建顺序。沿用已配置的 `NA_ROOT` 和上一轮 JAX 环境。已有完整冻结缓存时直接从预检开始。Python 评分本身只需要 NumPy 和 SciPy。

```bash
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B tools/orth_controls.py --train --predict
python -B tools/orth_train.py
python -B tools/orth_freeze.py
python -B tools/orth_active.py
python -B tools/orth_freeze.py --active
python -B tools/score_orth.py --check-inputs
python -B tools/score_orth.py --active --check-inputs
```

分别保存并核对两次预检的 SHA-256。只有 `--score` 和对应的完整 `--expect` 摘要同时提供且核验通过，程序才会打开 `local/orth/confirm_labels.mat`。下列命令中的两个占位符分别替换为零标定与预标定面板的 64 位摘要。

```bash
python -B tools/score_orth.py --score --expect ZERO_DIGEST
python -B tools/score_orth.py --active --score --expect ACTIVE_DIGEST
```

## 开封前核对什么

每个确认父有八个模拟源。每源各有静止 A/B、运动 A/B 四条历史，合计 48 × 8 × 4 = 1,536 条历史。每条九个候选，两个观测条件共用同一批物理响应。以 [逐轨表](../../results/orth_manifest.csv) 的 `local_column` 对齐，按父、源、起步、成员重建索引，再结合[逐父分支](../../results/orth_branches.csv)核对原始与保持指令。

- 零标定文件位于 `local/orth/pred/`。wide2、wide6、kernel 用标识 0，na、na_dec、old、orth、decision、both、gru、naid、muonly 各用 5101、5102、5103。共 30 份预测。主比较为 both 减其他各方法，另看 orth 减 old、decision 减 old、na_dec 减 na、muonly 减 decision。
- 预标定文件位于 `local/orth/active/`。wide2、wide6、both、gru、naid、old 使用同一条按历史选出的预标定命令，fixed、random 另用同一 both 权重分别执行固定和随机探测。主动面板锁定这 20 份预测及对应六种方法的 14 份零标定预测。比较 both 减其余七种方法，再分别对齐各自的零标定结果。fixed、random 均对齐零标定 both。
- `qhat` 的形状为 2 × 1,536 × 9 × 200，依次为标称和压力观测、历史、分支、时刻。`choice` 为 2 × 1,536，编号 0–8。除 na、na_dec、kernel 外，均需逐历史提供八个状态和参数的 `estimate`，其中第七项为摩擦倍率估计。预标定另核对 0–3 的 `probe`。同一父源和观测的四条历史必须共用同次探测，因而每次运行每套观测只有 384 次探测决定。
- 每份文件重算 3,072 个选择和 24,576 项非原案前段一致性。预测和估计按小端双精度、选择与探测编号按小端 64 位整数，分别以 C 顺序计算 SHA-256。按目录名、方法、数值种子排序，每行写 `panel,model,seed,qhat_sha256,choice_sha256,estimate_sha256,probe_sha256` 的值并附 LF，缺失项留空，合并后再取 SHA-256。评分时逐件回读，要求摘要与开封前一致。

## 怎么算

1. 候选在 0、17、…、187 ms 更新，期间保持。对每父每支，若保持后的前 $b$ 条命令相同，则受一拍延迟影响，前 $b+1$ 个更新后输出也应相同。模拟源逐值一致，预测差小于 $10^{-6}$ rad。动作效应误差 `effect` 在第 $b+2$ 至 200 个更新点计算每支相对原案的响应差 RMSE，再对八支等权。原案和九支角度 RMSE 分别记为 `q0`、`q_all`，后者先在每支内对 200 点算时间 RMSE 再等权平均。
2. 预先给定的共同任务参考是原案 1 ms 目标。每条计划按 $q(t+1)$ 对 $u^0(t)$ 计算跟踪 RMSE，双精度选择预测代价最低者，并列取小编号。所选方案的真实模拟代价减九支事后最低代价为选择损失。相对原案与固定 small− 的退步分别统计，超过 $10^{-7}$ mrad 计一次。角度误差和代价用 mrad，核验表带 `_rad` 的字段用 rad。
3. 摩擦倍率逐条先取绝对误差，再跨种子及同父成员平均。seen 包含 base、gear、filter、both，单位为无量纲生成倍率。novel 的四源使用 Stribeck 速度律，同一字段只表示有效量对生成倍率的数值偏差。all 混合两类机理。缺少摩擦输出的模型留空。
4. P95 在每个训练种子内先取 A/B 均值，按升序取第 $\lceil0.95n\rceil$ 个配对值，再平均各种子。单源、每种摩擦律及全部源分别有 96、384、768 对。最差项取全部种子与单轨中的最大值。各指标在一个父内等权汇总，再用 NumPy 默认随机流 92026 对 48 个父有放回抽样 2,000 次。全部方法和两档观测共用抽样，区间取均值或同父差的 2.5% 与 97.5% 分位数。区间反映本次父试验抽样波动，未校正多重比较。

**传动与感测分解。** 在每种摩擦律内部，用 $x_{00},x_{10},x_{01},x_{11}$ 表示该父在基准、只改传动、只改滤波、二者同改时的误差或选择损失。传动的边际差取 $[(x_{10}-x_{00})+(x_{11}-x_{01})]/2$，滤波类推。交互差为 $x_{11}-x_{10}-x_{01}+x_{00}$。单因素差为正表示改变后误差变大。交互差为正表示两项同改的误差增量超过两项单改增量之和。这里先算每源指标再相减，与源生成阶段先对响应波形作差再取 RMS 的物理量不同。

## 只用 GitHub 公开 CSV 复核

在 MATLAB 仓库根目录执行 `addpath('matlab'); verify_orth()`。程序读取 `results/orth_draws.csv` 的 2,000 行抽样次数，每行按父编号升序给出 48 个重数，行和为 48。无需模型、原始标签或 Python。复核逐源父均值、每种子结果的汇总和 P95、最差值、模型差、两种干预和交互，以及按线性插值重算的区间。若存在预标定表，同时核对零标定摘要与对应差值。核验程序不能从汇总表恢复逐时刻轨迹或独立证明训练时的信息权限。

结果文件以 `results/orth_score` 或 `results/active_score` 开头。下表为完整配置下的预期行数，各组有重叠。

| 后缀 | 零标定 | 预标定 | 内容 |
|---|---:|---:|---|
| .csv | 264 | 176 | 各模型、观测与 11 组条件的均值、尾部与区间 |
| _runs.csv | 660 | 440 | 逐种子统计 |
| _parents.csv | 9,216 | 6,144 | 八个源逐父独立列出，可重算其余分组 |
| _effects.csv | 1,596 | 1,120 | 传动与滤波各自的条件差、边际差和交互 |
| _comparisons.csv | 1,562 | 770 | 同面板模型差，负值表示指标降低 |
| _checks.csv | 30 | 34 | 预检摘要，预标定面板含 14 份零标定对照 |
| _vs_zero.csv | — | 880 | 预标定减零标定的同父差 |
| _probes.csv | — | 440 | 各探测编号在父源组合上的选取次数 |
