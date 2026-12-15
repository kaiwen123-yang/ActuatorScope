# AS-010V　新父试验的九方案评分与复核

**单轴模拟，独立父试验确认。** [事前约定](matched_protocol.md) · [原始模拟源](new_conditions.md) · [保持指令的模拟源](../../matlab/new_held_source.m) · [评分程序](../../tools/score_matched.py)

主要问题是把两种模型各自擅长的部分组合起来，能否在未用于训练的父试验上改善整条轨迹和方案选择。**主读数固定在原始 1 ms 模拟源、confirm、all、nominal 的九支平均角度 RMSE 与选择损失**。域外、压力和改变指令执行分辨率都是单独的检查。本页记录评分协议，不代表模型已达到判据。

## 先检查预测，再打开响应

1. 从仓库根目录在 MATLAB R2025b 执行 `run('matlab/new_conditions.m')`，补充面板再执行 `run('matlab/new_held_source.m')`。组别见[逐轨清单](../../results/new_conditions_manifest.csv)和[原始分支表](../../results/new_conditions_branches.csv)。按 [AS-009B](branches.md) 准备旧 v3 训练分支，在配置外部模块的环境中[训练单轴适配](../../tools/matched_axis.py)，然后[冻结两折全部预测](../../tools/freeze_matched.py)。这两步另需 JAX、Flax、Optax 及官方模块。
2. 每折的 `local/matched/{cal,confirm}/` 各需 20 份 `{model}_{seed}.npz`。数组 `qhat` 形状为 2 × N × 9 × 200，单位 rad。依次为标称与压力观测、清单列、分支、时间。整数 `choice` 形状为 2 × N，取 0 至 8，0 是原案。校准折 N = 192，确认折 N = 384。模型没有权利读取输入清单的真参数或未来遥测。
3. 评分脚本只需 NumPy、SciPy 和 Python 标准库。下列前两条命令仅检查清单、计划、已冻结预测与选择。省略 `--check-inputs` 行为相同。记录终端的两折预测摘要。只有带 `--score` 的命令才打开相应响应并写表。先运行主面板，再运行保持面板。

```sh
python -B tools/score_matched.py --check-inputs
python -B tools/score_matched.py --held --check-inputs
python -B tools/score_matched.py --score
python -B tools/score_matched.py --held --score
```

每次运行先检查父、配对、轨迹、指令与扰动种子以及 v3 交叉情况。用公开清单核对轨迹和方案的数值摘要。两折所有模型先通过文件集合、形状、有限性、前段一致性、组合恒等式与选择重算。再次读取时核对预测及选择摘要。预测 SHA-256 取小端 float64，选择取小端 int64，均按 C 顺序。每折摘要将按模型名和种子排序的 `model,seed,qhat_sha256,choice_sha256` 逐行附 LF 后再取 SHA-256。原始 MATLAB 清单仍使用小端单精度列序。

## 对照与时钟

| 模型 | 种子 | 评分时复核的关系 |
|---|---|---|
| direct、residual、paired | 各 5101、5102、5103 | 直接等效力矩、共享驱动先验加神经修正、再加动作差分损失 |
| kernel、driver | 各 0 | 确定性核模型与固定驱动 |
| kn、nk、kr | 各 5101、5102、5103 | 分别取 K+N、N+K、K+R。K 为 kernel，N 为 paired，R 为 residual |

组合 $F+G$ 的第 $j$ 支为 $F_0+(G_j-G_0)$。同一网络使用同一种子，确定性核只用一份。逐点复核差值小于 $10^{-6}$ rad。kn 与 paired 的命令效应按构造相同，原案误差则由 kernel 决定。kn 与 kr 对照可检验差分训练是否改变组合的实际效果。

- 历史截止 599 ms，位置计划为 600–799 ms，输出为 601–800 ms。源有一拍时延。对每个父的每个非原案，直接查找首个不同的输入，用其前面的相同指令数 $b$ 核对分支表。要求前 $b+1$ 个输出与原案一致。物理源逐值相等，预测容差小于 $10^{-6}$ rad。无有效尾段时停止，避免空窗记成零误差。
- 主面板按逐毫秒原指令执行。补充面板按 0、17、…、187 ms 取样并保持，实际相同指令数变为 $17\lceil b/17\rceil$。先从原始输入重建保持指令，再核对 `new_held_source.csv` 的计划及起效时刻。只有 `--held --score` 读取 `local/new_conditions/{cal,confirm}_held.mat`。另核其实行指令和每父每支四条响应摘要。
- 两面板复用全部预测与选择。保持面板逐项核对主面板的预测和选择摘要。所有方案的任务参考始终为相同的 **1 ms 原案目标**。主面板只在 cal 中选一次实际平均跟踪代价最低的固定分支编号，所有域、观测、折和保持面板均沿用此编号。cal 上该固定基准属于样本内读数。

## 指标与独立分母

表内运动误差与代价均为 mrad，带 `_rad` 后缀的复核列除外。一次选择只依赖一份模型的九条预测。先以 float64 计算各方案相对于共同参考的跟踪代价，再取最小值，完全并列时取最小编号。读入真实模拟响应后，按相同参考逐方案计算实际代价 $J_j=\mathrm{RMS}(q^j(t+1)-u^0(t))$。

| 字段 | 单轨定义 |
|---|---|
| q0、q0_20、q0_50、q0_100 | 原案预测对真实响应的时间 RMSE，分别取完整 200 点或前 20、50、100 点 |
| q_all | 每个方案独立计算 200 点时间 RMSE，再等权平均九个方案 |
| effect | 对每个非原案计算响应差预测误差 $(\hat q_j-\hat q_0)-(q_j-q_0)$。只取第 $b+2$ 至 200 个输出算 RMS，再等权平均八支 |
| cost、regret | 模型所选分支的实际代价、该代价减去同轨九支最低实际代价 |
| original_regret、fixed_regret | 始终取原案、始终用校准折固定编号的选择损失 |
| delta_original、delta_fixed | 所选实际代价分别减去原案与固定分支实际代价，正值为退步 |
| worse_original、worse_fixed、best、keep_original | 退步比例、达到同轨最优的比例、保留原案的比例。代价差仅用 $10^{-7}$ mrad 作数值容差 |

每父含静止和运动两种起步，各有 A/B 两条记录。cal 的 id、ood 各 24 父，confirm 各 48 父。逐种子独立选方案、算指标，再对种子等权平均。P95 先对 A/B 求均值，取升序第 $\lceil0.95n\rceil$ 项，$n$ 是该层配对数，再对种子取平均。最差项取所有种子与单轨的最大值，保留轨迹和种子。种子标准差使用样本标准差，单种子留空。

按父编号排序，先在父内平均四条成员，再在 id、ood 内分别有放回抽取原父数，重复 2,000 次，NumPy 默认随机流种子依次为 92026、92027。全域拼接两域抽样，保持 1∶1。各模型与观测复用相同抽样索引，差值取同一次抽样的模型均值减对照均值。95% 区间取 2.5% 与 97.5% 分位数，刻画当前模拟父试验的波动，未覆盖所有拟合不确定性及跨设备风险。

## 输出与判据

主表文件前缀为 `results/matched_score_cal` 和 `results/matched_score_confirm`。保持面板分别为 `results/matched_held_cal` 和 `results/matched_held_confirm`。各自附加下表后缀。行数给出完整配置的预期分母。

| 后缀 | 每折行数 | 用途 |
|---|---:|---|
| .csv | 48 | 八模型 × 两观测 × 全部、域内、域外，主指标、P95、最差、起步分层和区间 |
| _runs.csv | 120 | 按种子保留均值、P95、最差轨迹及退步计数 |
| _parents.csv | cal 768，confirm 1,536 | 按父、模型与观测复核配对比较。全域由两域组合 |
| _comparisons.csv | 192 | 八组比较 × 三层 × 两观测 × 四指标。delta 为模型减对照，gain_pct 为相对降幅，p95_delta 与 worst_delta 单报 |
| _branches.csv | 360 | 各种子、观测与分支的有效点数范围、选中次数、角误差和效应误差 |
| _checks.csv | 20 | 预测与选择摘要、前段及组合最大误差、复核次数 |

按 [AS-P03](matched_protocol.md) 在主读数上比较 kn 与 kernel、paired、residual。两项主指标均需下降，整父配对差区间上端均小于零，逐项检查 P95 和最差退步。另报 kn 对 kr、paired 对 residual、nk 对 paired 及 residual 对 direct、driver。保留压力、域外与退步个例。域外同时改变三类机电条件，不能据此单独归因到某一个参数。择优结果仅描述给定九个位置计划的选择，尚未检验真实反馈控制器。
