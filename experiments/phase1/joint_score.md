# AS-010JV　24 格因子试验的预测评分和复核

[事前约定](joint_protocol.md) · [输入与物理干预](factorial_axis.md) · [评分程序](../../tools/score_joint.py) · [公开结果目录](https://github.com/kaiwen123-yang/ActuatorScope/tree/main/results)

**主要读数为标称接收条件下九条预案的平均位置 RMSE。** 同时报告九选一的选择损失。比较同一历史下各方案的模拟结果时，物理源和预测都按 17 ms 保持执行。任务目标始终取原案的 1 ms 指令。这里没有真实反馈控制器的性能测量。

## 从干净副本开始

完整克隆仓库后，在根目录运行以下 MATLAB R2025b 脚本。已有相同版本时，保留原数据及清单。前四项准备训练数据和保持指令下的训练响应，第五项生成新因子工况。旧 v1 测试折不参与。

```matlab
run('matlab/build_continuous.m')
run('matlab/verify_continuous.m')
run('matlab/build_branches.m')
run('matlab/held_training.m')
run('matlab/factorial_axis.m')
```

训练使用 WSL、Python 3.10 和 [AS-008NC 的依赖](matched_axis.md)。在仓库外准备 [NeuralActuator 官方模块及配置](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator)，按实际位置设置 `NA_ROOT`。使用空训练缓存时执行下面的完整流程。已有本轮冻结预测时可直接从两条评分命令开始，评分只依赖 Python、NumPy 和 SciPy。

```bash
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NA_ROOT="/path/to/Dynamics-Modeling/NeuralActuator"
python -B tools/dense_controls.py --train --predict
python -B tools/joint_id.py --train
python -B tools/joint_id.py --freeze
python -B tools/score_joint.py --check-inputs
```

记录核对通过的预测和选择摘要，检查预检日志后再运行下条命令。

```bash
python -B tools/score_joint.py --score
```

### 输入权限和评分时钟

- [逐轨清单](../../results/factorial_manifest.csv)的 `local_column` 从 1 起，按父编号、四项因素、A/B 身份重建完整索引。[分支表](../../results/factorial_branches.csv)每父九行。检查父编号、随机种子、历史命令与旧组是否重复，核对原始与保持指令摘要。每个父内，所有工况采用相同的九条后续指令。
- 预检只需 `local/factorial/inputs.mat` 和 `local/joint/{model}_{seed}.npz`。每份预测 `qhat` 形状为 2 × 2,304 × 9 × 200，轴为标称和压力、轨迹、分支、更新后时刻。整数 `choice` 形状为 2 × 2,304，用 0–8 表示，0 是原案。脚本逐模型读取，每次至多把 96 条同观测历史的预测转为双精度。训练日志等其他缓存不计作预测。
- `na`、`gru`、`prior`、`joint`、`refine`、`naid` 分别取 5101、5102、5103 三个训练种子，`kernel` 和 `gray` 各取标识 0。20 份预测应共核对 92,160 次选择、737,280 项非原案前段一致性。逐文件及合并 SHA-256 沿用 [AS-010V 规定](matched_score.md)。`--score` 再次先核全部预测，逐件评分时与本次预检摘要相符才写表。
- 只有 `--score` 读取 `local/factorial/labels.mat` 中的 `q`，核对逐轨 SHA。初态 `state` 不用于本脚本。每个分支以 0、17、…、187 ms 的指令在下一采样前保持。设与原案相同的保持指令有 $b$ 拍，首个不同输出最早在第 $b+2$ 点。前 $b+1$ 点要求模拟源完全相同，预测差的绝对值必须小于 $10^{-6}$ rad。

## 如何读表

评分结果统一使用 `results/joint_score` 加下表后缀。误差、跟踪代价、配对差及区间使用 mrad，复核表的 `_rad` 使用 rad。脚本保留 12 位有效数字写表，统计在舍入前完成。行数为完整面板的预期分母。

| 后缀 | 行数 | 读数 |
|---|---:|---|
| .csv | 16 | 八模型 × 两观测。全量均值、种子标准差、父层区间、配对 P95 和最差单轨 |
| _runs.csv | 40 | 逐模型、种子、观测的指标与退步计数 |
| _pairs.csv | 18,432 | 每个父在每个条件编号的 A/B 平均分，已跨种子平均。可由父编号和条件编号回查原清单 |
| _parents.csv | 768 | 每父 24 格等权均值，供总体配对差复算 |
| _cells.csv | 384 | 每模型和观测的 24 个单独工况，每格 48 父、48 对、96 条 |
| _factors.csv | 320 | 每个模型对五种单因素变化的平均误差变化与区间 |
| _comparisons.csv | 72 | 九组模型对照、两种观测、四项指标的配对差 |
| _cell_comparisons.csv | 1,728 | 上述模型比较逐格展开，检查总体平均是否掩盖局部反向结果 |
| _interactions.csv | 360 | 两个模型受到同一因素影响的程度相差多少 |
| _branches.csv | 360 | 逐种子、观测及分支的选择数、真实代价、位置误差和有效尾段 |
| _checks.csv | 20 | 预测与选择摘要、前段检查分母及最大差 |

**逐轨指标。** 每支先算 200 点时间 RMSE。原案误差记为 `q0`，九支误差等权平均记为 `q_all`。另给前 20、50 点的同口径读数。对于每支与原案的响应差，只在第 $b+2$ 至 200 个输出上求差分误差的 RMS，再对八个非原案等权平均，记为 `effect`。单轨选择按预测位置与原案参考的时间 RMSE 最小值确定，并列取最小编号。所选方案的真实模拟代价减去九支最低代价为 `regret`。所有方案统一按 $q(t+1)$ 对 $u^0(t)$。沿用原 1 ms 校准折固定方案 `small-`。分别相对原案、固定方案报告退步比例，代价差超过 $10^{-7}$ mrad 计为退步。

**尾部和配对。** 每个种子独立选择并算误差，再跨种子等权平均。P95 先在同条件内对 A/B 取均值，按升序取第 $\lceil0.95n\rceil$ 个配对值，再跨种子平均。全体有 1,152 对，每格 48 对。最差值保留全部种子、单轨中的最大值及其身份。所有区间先形成每父的标量，再用 NumPy 默认随机流 92026 抽取 2,000 组、每组有放回抽 48 个完整父，保留所有重复成员和对照。区间给出重采样均值的 2.5% 与 97.5% 分位数，未校正多重比较。

## 如何解释单因素变化与模型差

24 格按惯量比 0.75、1.20，摩擦倍率 1、1.25，内环 PI 设计频率 210、110、320 Hz，静止和运动依次排列，起步变化最快。每项变化均保持其余因素、父编号和 A/B 身份一致。负载、摩擦、起步各取第二档减第一档，在其余 12 格等权平均。频率分别取 110 减 210、320 减 210，在其余八格平均。**正差表示误差或损失增加。** 该差衡量模型预测难度随工况变化的程度，模拟轨迹本身发生的变化见[物理源分析](factorial_axis.md)。

模型对照为 refine 分别减其余七种方法，另列 joint 减 prior、naid 减 na。先看 refine 对 naid 与 joint，再看不同复杂度对照和退步案例。交互表将各方法的同因素变化再相减。若某方法负载增加后误差下降 0.1 mrad，而对照下降 0.3 mrad，则交互差为正 0.2 mrad。此时该方法虽有改善，改善幅度仍小于对照。单次差的方向不能替代整体精度、区间与尾部门槛。因子试验考察同族仿真器上的预案选择，尚未验证实物辨识或闭环收益。
