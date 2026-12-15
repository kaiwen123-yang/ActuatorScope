# AS-010W　用同一批独立父试验复核两种训练标签

[生成训练与验证数据](../../matlab/held_training.m) · [逐轨清单](../../results/transfer_manifest.csv) · [逐父分支](../../results/transfer_branches.csv) · [单轴适配与环境](matched_axis.md) · [评分源码](../../tools/score_transfer.py) · [原评分定义](matched_score.md)

本次用新的 96 个仿真父试验，比较训练标签的指令执行分辨率。两套模型使用相同的 17 ms 输入间隔、机械传播和候选集合。旧版训练标签按原 1 ms 指令执行生成，新版训练标签按 17 ms 保持指令生成。两套预测均在同一批 **17 ms 保持执行的真实模拟响应** 上评分。该设计不增加硬件证据。

| 训练标签 | 冻结预测目录 | 结果前缀 |
|---|---|---|
| 17 ms 保持执行 | `local/matched17/transfer/` | `results/transfer_score` |
| 原 1 ms 执行 | `local/matched/transfer/` | `results/previous_score` |

## 复算顺序

使用 [AS-008NC](matched_axis.md) 的外部模块与环境设置，先按 [AS-009B](branches.md) 准备原训练集、完成原权重训练。原校准折固定分支可从已公布的 `results/matched_score_cal.csv` 核对。已有相符缓存时跳过训练。在仓库根目录用 MATLAB R2025b 执行 `run('matlab/held_training.m')`，生成 17 ms 训练标签及本批输入和响应。以下命令在已配置环境中运行。

```bash
JAX_PLATFORMS=cuda python -B tools/matched_axis.py --held-labels
JAX_PLATFORMS=cpu python -B tools/freeze_matched.py --transfer --held-labels
JAX_PLATFORMS=cpu python -B tools/freeze_matched.py --transfer
python -B tools/score_transfer.py --check-inputs
python -B tools/score_transfer.py --previous --check-inputs
```

核对两套预测摘要后再运行以下命令。评分只需要 Python、NumPy 和 SciPy。仅在 `--score` 下才会加载 `local/new_conditions/transfer_held.mat`，包括实际执行的计划和模拟负载角。两次读取的是同一份响应。

```sh
python -B tools/score_transfer.py --score
python -B tools/score_transfer.py --previous --score
```

## 核查范围与分母

预检在 `transfer_inputs.mat` 核对标称、压力历史及原始命令摘要，从 0、17、…、187 ms 的目标重建保持指令，并检查与既有 v3、校准及确认数据的身份、种子和计划重叠。按每父每支实际相同的保持指令拍数 $b$ 检查前 $b+1$ 个输出，动作差只计算第 $b+2$ 至 200 个输出。主任务参考始终是 **1 ms 原方案目标**，所有模型用同一参考重算九选一决定。固定对照沿用原 1 ms 校准折选定的 `small-`，即零基索引 2。两套结果均不重新选择固定基准。

每套有 8 个模型、20 份预测、384 条历史、2 种接收条件，共 15,360 次选择与 122,880 组非原案前段检查。标称与压力共用 3,456 条物理模拟响应。复用 [AS-010V 评分函数](../../tools/score_matched.py) 的逐轨指标、A/B 配对 P95、最差个例、跨种子平均及整父分层重采样。id、ood 各 48 个父试验，分别在域内抽取相同数量的父试验，保持 1∶1，重复 2,000 次。两套结果不能作为两倍独立试验计数。

每个结果前缀后接 `.csv`、`_runs.csv`、`_parents.csv`、`_comparisons.csv`、`_branches.csv`、`_checks.csv`。完整配置预期依次有 48、120、1,536、192、360、20 行。命令效应与选择损失均以 mrad 表示，复核列 `_rad` 以 rad 表示。比较两套训练标签时，按 `domain,view,model,parent_id` 对齐逐父表。表内模型减对照的区间只涉及同一套训练标签。

## AS-010T 评分前冻结

数据源见[训练及新增模拟父试验](held_training.md)。训练损失和权重摘要见 [17 ms 重训](../../results/transfer_train.csv) 与[原训练](../../results/matched_train.csv)。[新权重的驱动](../../results/transfer_drive.csv)与[旧权重的驱动](../../results/previous_drive.csv)由同一份输入算出。核对两套驱动器的轨迹与更新信号摘要，避免把输入漂移算作模型效果。

| 标签对应的执行方式 | 两种观测全部预测及选择的 SHA-256 |
|---|---|
| 17 ms 保持 | `e47e89a38cdd0add505c28d2241bd4331a92a895ef542cae844af003859a59ae` |
| 旧 1 ms | `519dccf00455a6b4e6fcaee7e87f228c9dc449d9878539b13519b8faa6a6821a` |

沿用 [AS-P03](matched_protocol.md) 的判据。新父试验的主比较为 17 ms 重训后 kn 对 kernel、paired、residual 的全域标称九案误差和选择损失。同父训练时钟对照看各模型的 17 ms 重训减去旧标签结果。逐父保留此前相同的四条记录，按两域分层配对抽样，区间不包含设备或训练过程的全部不确定性。
