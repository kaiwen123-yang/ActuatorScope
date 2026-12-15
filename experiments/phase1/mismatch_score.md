# AS-010MV　未见摩擦机理下的同父预测与选择评分

[评分程序](../../tools/score_mismatch.py) · [上一轮 24 格因子评价](joint_score.md) · [状态与参数口径](latent_protocol.md) · [公开结果目录](https://github.com/kaiwen123-yang/ActuatorScope/tree/main/results)

**主组固定为确认折、标称接收、未见摩擦机理。** 对应结果表中 `group=novel`、`view=nominal`。同一批 48 个父试验各有 unseen 和 combo 两个源，先在每父内部等权，再对父等权。优先读九种方案的平均角度 RMSE 和九选一损失，两者需分别解释。所有响应为单轴仿真。

## 从干净副本复算

1. 在仓库根目录用 MATLAB R2025b 执行 `run('matlab/mismatch_axis.m')`，生成两折输入、响应和逐轨、逐支清单。旧 v1 封存数据与本批无关。
2. 若需从头训练，沿用[官方模块与环境](matched_axis.md)所列版本。将 `NA_ROOT` 指向仓库外固定版本的 NeuralActuator 目录。以下训练命令以空模型缓存为起点。已有相同版本的冻结预测时，直接运行预检即可。

```bash
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NA_ROOT="/path/to/Dynamics-Modeling/NeuralActuator"
python -B tools/mm_controls.py --train --predict
python -B tools/mm_train.py --train
python -B tools/mm_train.py --freeze
python -B tools/score_mismatch.py --check-inputs
```

3. 评分只需 Python、NumPy、SciPy。预检命令不加载任何 MAT 标签，不写评分表。核对预检末行的 64 位 SHA-256，并保留当时的模型列表、版本与摘要。下一条命令将 `DIGEST` 替换为刚才已核对的摘要。若提供的摘要不符，脚本在读取确认标签前停止。

```bash
python -B tools/score_mismatch.py --score --expect DIGEST
```

只指定 `--score` 也会在本次进程内预检全部预测、再次回读核验后写表，但不与历史摘要比对。省略 `--score` 则始终只预检。

## 注册的对照与信息范围

| 方法 | 种子 | 检验重点 |
|---|---|---|
| gray2、gray6 | 0 | 原灰箱的两种迭代预算 |
| wide2、wide6 | 0 | 带额外等效残差基的灰箱，对照同迭代数的原灰箱 |
| kernel | 0 | 核方法，确定性拟合 |
| na | 5101、5102、5103 | 基于官方模块的单轴自回归力矩对照 |
| naid、gru | 同上 | 官方编码器或 GRU 接相同估计模块 |
| full、noinfo、nores、noadapt | 同上 | 完整候选与分别去掉可辨识性信息、神经残差、自适应的变体 |

确认折每个模型种子在 `local/mismatch/pred/{model}_{seed}.npz` 存一份冻结预测。读取 `qhat` 的轴依次为接收条件、历史、分支、时刻，形状为 2 × 768 × 9 × 200。接收条件依次为 nominal、stress。整数 `choice` 为 2 × 768，取 0 至 8，0 是原案。除 na、kernel 外还要有 `estimate`，形状为 2 × 768 × 8。

26 份预测、22 份状态参数估计需在读确认响应前同时存在。预检核对矩阵的形状、有限值、每条选择和各分支的前缀。预测与估计取小端 float64，选择取小端 int64，各按 C 顺序计算 SHA-256。合并摘要按模型名和数值种子排序，每行 `model,seed,qhat_sha256,choice_sha256,estimate_sha256` 加 LF。无估计的行最后一项留空。确认输入和响应均按 MATLAB 小端单精度列序独立核对。

**后续模型另表。** `--extra candidate=5101,5102,5103 --compare candidate,full` 登记一个额外的三种子模型及比较。只给轨迹与选择的单次拟合可用 `--extra candidate=0:plain`。两参数可重复使用，预检和评分使用同一列表。含额外参数的表前缀改为 `mm_score_extra`，原表保持不变。新增方法若已用过确认读数，不能继续当作事前登记的独立确认。

## 独立单位、评分与配对

每个父的每一种源有静止 A/B、运动 A/B 四条历史。训练折 96 父 × 两源 × 四条，确认折 48 父 × 四源 × 四条。两折各 768 条历史。每条历史九种计划，标称和压力观测复用同一物理响应。压力观测不增加独立父数。分组如下。

| 组名 | 组成 | 确认父 | A/B 对 | 历史 |
|---|---|---:|---:|---:|
| novel | unseen、combo | 48 | 192 | 384 |
| seen | base、offset | 48 | 192 | 384 |
| all | 全部四源 | 48 | 384 | 768 |
| base、offset、unseen、combo | 分别单列，各行只看一个源 | 48 | 96 | 192 |

base 沿用名义鬃毛摩擦与传动模型。offset 同时将弹簧系数缩至 0.75 倍、阻尼增至 1.2 倍、间隙增至 1.5 倍，并将电流传感时间常数从 80 改为 120 μs。unseen 将摩擦改为 Stribeck，combo 叠加两类变化。温度与内环仍由模拟器推进。seen 只表示训练时见过这两类物理结构，所有确认父均为新抽取的历史。

- 同一原始计划按 0、17、…、187 ms 采样并保持。相对于原方案，若保持指令前 $b$ 拍相同，则更新后的前 $b+1$ 个角度必须相同。预测的最大绝对差须小于 $10^{-6}$ rad，物理源逐值相同。要求至少有一个生效点。每套预测核验 1,536 个选择及 12,288 个非原案前段。
- `q_all` 对每支的 200 个预测点分别求时间 RMSE，再等权平均九支。`q0` 只看原案。另给出前 20、50 点的同口径读数。`effect` 为预测的分支差与实际分支差之差，只在第 $b+2$ 至第 200 个输出上求 RMS，再等权平均八个非原案。角度误差与代价以 mrad 计，复核字段 `_rad` 以 rad 计。
- 预先固定所有候选的任务参考为 **原 1 ms 原案位置目标**，每拍比较 $q(t+1)$ 与 $u^0(t)$。按预测跟踪 RMSE 最小者选择，完全并列取最小编号。`regret` 是所选支真实模拟跟踪代价减去同轨事后最低代价。`delta_original` 是相对原案的代价差，正值为退步。`worse_original` 为退步超过 $10^{-7}$ mrad 的比例。固定基准仍取旧校准折选出的 `small-`，另报 `fixed_regret`、`delta_fixed` 和 `worse_fixed`。
- 各种子独立选择、独立算误差，再对种子等权。P95 先在每种子内取 A/B 均值并排序，取第 $\lceil0.95n\rceil$ 个配对值，再跨种子平均。最差值取所有单轨与种子的最大值，保留轨迹号和种子。先保留每父内所有匹配项，再按父编号排序，用 NumPy 默认随机流 92026 有放回抽 48 个完整父，重复 2,000 次。各方法和观测共用同一抽样，给出均值或配对差的 2.5% 与 97.5% 分位数。没有将训练重复计为独立设备，区间也不覆盖所有拟合不确定性。
- full 减其余 11 种方法，另列 wide2 减 gray2、wide6 减 gray6。模型差小于零表示错误减少。源变化在同一模型和父内配对，`interaction` 取 $(combo-unseen)-(offset-base)$，检验 offset 的附加影响是否随摩擦机理改变。

## 切点状态与参数

`--score` 读取 `local/mismatch/confirm_labels.mat` 的 q 和 state。估计前五项依次对照切点负载角、负载角速、测得的等效电流、外环积分项和轴端转矩。后三项对照惯量比、摩擦倍率与 PI 设计频率。先算每条估计的绝对偏差，再按种子、同父成员及父试验平均，避免相反偏差互相抵消。另报有符号偏差。单位见表内 unit，状态角度保留 rad。

**Stribeck 源中的摩擦读数只作有效量诊断。** 输出参数和生成倍率可能属于不同的摩擦方程。unseen、combo、novel 的 friction 行标为 `effective_scale`，只描述对生成倍率的数值距离。all 标为 `mixed_laws`，汇集两种机理。即使数值接近，也不能据此证明恢复了真实摩擦律。PI 设计频率同样不能直接解释成实测带宽。

## 输出索引

以下为 `results/mm_score` 后的文件后缀和注册面板的预期行数。按组统计值包含相互重叠的条件，不能将各行分母相加。

| 后缀 | 行数 | 内容 |
|---|---:|---|
| .csv | 168 | 各组位置、尾部、动作差与选择结果 |
| _runs.csv | 364 | 逐种子读数、最差项和退步计数 |
| _parents.csv | 8,064 | 逐父四项指标，供配对复算 |
| _comparisons.csv | 728 | 13 组模型差、整父区间、P95 与最差值变化 |
| _sources.csv | 576 | 五组源变化及交互差 |
| _estimates.csv | 1,120 | 切点五量、三个参数的 MAE、偏差、单位和解释范围 |
| _estimate_runs.csv | 2,464 | 逐种子估计误差与偏差 |
| _estimate_comparisons.csv | 1,232 | 同时提供估计的两种方法之间的 MAE 差 |
| _checks.csv | 26 | 每份模型的摘要、选择与前缀检查 |
