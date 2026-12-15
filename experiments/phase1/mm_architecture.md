# AS-009MP　面向模型失配的条件信息、力矩残差与自适应优化

[研究约定](mismatch_protocol.md) · [物理层](../../tools/mm_physics.py) · [训练](../../tools/mm_train.py) · [冻结](../../tools/mm_freeze.py) · [数值核验](mm_gradients.md) · [失配数据](mismatch_axis.md) · [评分](mismatch_score.md)

## 从上一轮诊断改了什么

[惯量起点干预](prior_split.md)中，学习起点在两档载荷下都靠近同一低值。仅改正则中心的收益很小。故所有物理辨识器用已有测量锚点和固定名义惯量起步。第一轮在旧 11 维双惯量近似上用固定稳健权重修正，不让编码器把初始惯量推离名义值。[摩擦压缩实验](friction_audit.md)发现，降低正则和阻尼在其他参数不确定时会放大偏差。因此单独设计条件信息和可学习的约束，不统一放开所有方向。

## 第一轮测量更新与局部信息

末 120 个接收槽进入编码器。数值辨识从 552 ms 开始，通过 48 ms 观测窗到达 600 ms。使用 [AS-009JG 的时间对齐与状态定义](joint_dynamics.md)，重复包只在上下文中保留，观测矩阵排除重复证据。第一轮后的 $z_1$ 末尾补四个零，计算历史残差 $r$、扩展 Jacobian $J$ 和固定稳健权重 $W$。它们只依赖历史，训练时在网络之外计算一次以复用。第二轮与未来传播保留到网络的梯度；不反传到固定第一步系数。

定义 $G=J^\top WJ$，对每一个方向计算

$$
s_i=\max\left(0,\ \frac{1}{[(G+0.01I)^{-1}]_{ii}}-0.01\right),
\qquad c_i=\frac{s_i}{1+s_i}.
$$

$s_i$ 对应在其余方向允许岭回归补偿时留下的条件曲率，可由分块消元得到。它依赖变量尺度、残差尺度与 0.01 稳定项。$c_i$ 只作有界门控，不是后验概率或覆盖率。编码器特征和 $z_1$、六段历史残差统计、$c$、条件与总曲率的对数一起送入 96 维隐藏层。全模型保留[五组查询与两路时间特征](joint_architecture.md)，查询的 11 维输出在这里作为上下文，不再直接充当物理初值。

## 神经残差与自适应第二步

用 $d=a-q$ 表示传动形变，$v-w$ 表示相对速度，$g=\tanh(d/0.0006)$。网络输出四个系数的先验，数据和先验共同决定最终系数 $b$。各系数在整个预案中不变，残差力矩随当前物理状态实时改变。传动轴力矩在原模型基础上减去

$$
32(d-0.0006g)b_1+0.07(v-w)g^2 b_2+0.04\tanh(d/0.001)b_3 .
$$

摩擦力矩另加 $0.035\tanh(v/0.07)b_4$。系数限定在 [−1.5,1.5]，允许正负补偿。残差使用公开的状态基函数和历史网络生成的中心，未把新源的真实刚度、间隙、摩擦类型或滤波时间常数提供给模型。符号和幅值限制不足以证明全局耗散或稳定性。宽灰箱使用完全相同的四个方向，不需要训练。

57 维输出分别给出 15 维中心、六个时间段两类传感通道的 12 个观测权重、15 个回中心惩罚和 15 个阻尼。惯量中心固定为标准化零，其他维的学习修正有界。高条件信息方向对中心和阻尼的依赖减弱。若 $o$ 表示相应网络输出，具体为

$$
p_k=\exp(1.25\tanh o^p_k),\quad
\lambda_i=0.5\exp(1.4(0.5-c_i)+1.6\tanh o^\lambda_i),\quad
\gamma_i=0.75\exp(0.7(0.5-c_i)+1.6\tanh o^\gamma_i).
$$

令 $W'=W\operatorname{diag}(p)$，$\Lambda=\operatorname{diag}(\lambda)$，$\Gamma=\operatorname{diag}(\gamma)$，先验为 $m$。使用一次可微求解

$$
(J^\top W'J+\Lambda+\Gamma)\Delta=J^\top W'r+\Lambda(z_1-m).
$$

按 $z_2=\Pi(z_1-1.8\tanh(\Delta/1.8))$ 限步并投影。用 $z_2$ 重放历史，对九支共享切点状态，分别按 17 ms 采样保持和 1 ms 机械步推进。所有预测都不读取尚未发生的电流或参数。预案相对原始 1 ms 任务目标选择，第一步执行排队中的旧命令。真值模拟器用 4 kHz 内环与 16 kHz RK4，估计器使用预积分且没有电压钳位、热反馈等全部细节。

## 对比和消融边界

- full、gru、naid 共用第二步、损失、训练输入和时间预算定义，仅替换分组查询、GRU 或外部官方 Transformer 历史编码。官方编码器采用核验过的发布类，提取最后归一化后的池化表示，原力矩头不参与该版本的监督。原始力矩任务的适配另见 [na](mm_controls.md)。
- noinfo 将显式条件特征置零，门控回到 0.5；仍使用物理 Jacobian。noadapt 固定网络的权重与正则调制为零，仍保留确定性信息门控及学习中心。nores 禁用四个残差方向，重新计算窄模型的条件信息。三个版本都独立重训。
- gray2、gray6 采用 11 个未知量。wide2、wide6 的共同第一步仍用 11 维，后续每步允许 15 维，先验中心固定为零。增加六步检查可避免只和欠迭代的灰箱比较。步数不等价于运行时间。
- **评分前补充对照**。basis 与 full 相同，但把四个神经残差中心固定为零，保留四个方向的数值拟合、条件信息与其余自适应项。此对照区分“多四个可解变量”和“学习残差中心”。constant 使用摩擦倍率始终为 1 的同父训练源。两者都仅作额外诊断，不改变 AS-P05 主表或更换主比较。

训练信号为负载角及同史动作差，另有历史残差和中心/残差系数的二次正则。用 $\rho(e)=\sqrt{1+e^2}-1$，$e$ 为预测与目标之差乘以 100。损失为位置项加两倍差分项、0.015 倍历史项及 0.002 倍中心与最终四系数均方项。每次训练 400 步，批量 16 段，每段九支。固定 AdamW、全局梯度裁剪 1、预热 20 步和余弦衰减。真值参数和切点状态不作训练标签。na 采用自己的轨迹损失；核法仅做数值求解。不可将跨解码器差异单独归给编码器。

## 从仓库重建

MATLAB 先运行 `run('matlab/mismatch_axis.m')`。按[原版模块说明](matched_axis.md)准备已核验的外部官方目录和 WSL JAX 环境，NA_ROOT 指向其 NeuralActuator 子目录。使用单独的空本地缓存重建，原始数据与权重均不入库。

```bash
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
python -B tools/mm_controls.py --train
python -B tools/mm_controls.py --predict
python -B tools/mm_train.py --train
python -B tools/mm_train.py --freeze
python -B tools/mm_train.py --train --models basis
python -B tools/mm_train.py --freeze --models basis
python -B tools/score_mismatch.py --check-inputs
python -B tools/score_mismatch.py --check-inputs --extra constant=5101,5102,5103 --extra basis=5101,5102,5103 --compare full,constant --compare full,basis
```

两次摘要分别锁定，评分阶段分别使用同一套参数，将 --check-inputs 换为 --score --expect 加对应摘要。[评分规则](mismatch_score.md)对主表和附加对照使用相同确认折。

## AS-009ML　开封前摘要

[主模型训练与权重摘要](../../results/mm_training.csv) · [原网络和核](../../results/mm_controls.csv) · [固定残差中心复查](../../results/mm_basis.csv) · [逐分量调制统计](../../results/mm_modulation.csv)

| 预测集合 | 配置数 | 选择数 | 评分前 SHA-256 |
|---|---:|---:|---|
| 12 种主方法 | 26 | 39,936 | `838171d372a5d8c9cc11ee7eecd2e2ec511552eb0814ad3bf082337ff0d8d59f` |
| 上述方法加 constant 与 basis | 32 | 49,152 | `94847912d0c600bd7c983524c46852655082d32e7650ac41c95358a37b7e9a95` |

两份集合有重叠，不能相加。总共 27 次神经训练，每次 400 步，共 10,800 步。声明参数量为 full 156,740，GRU 38,276，官方编码器附加同一求解头 1,479,722，原网络力矩适配 1,451,046。神经网络与解析方法的优化策略不同，官方编码器的原始输出头未参与联合求解的损失。诊断所用权重和轨迹均保留在本机。调制表中 center、fitted、reg、damping 的列按零基坐标排列，precision 按角度与电流两通道归并，confidence 为扩展模型计算的条件分数，不能据其读数推断被移除的分支实际使用该信息。
