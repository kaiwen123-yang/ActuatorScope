# AS-008NC　完整规模的 NeuralActuator 单轴适配和冻结预测

[事前约定](matched_protocol.md) · [训练源码](../../tools/matched_axis.py) · [冻结程序](../../tools/freeze_matched.py) · [训练记录](../../results/matched_train.csv) · [共同驱动与数值复核](../../results/matched_drive.csv) · [评分约定](matched_score.md)

**目标**　在驱动、采样、可见信息和网络更新预算相同时，检验将原案轨迹与动作效应分开估计的价值。本页固定实现与第一次打开评分标签前的摘要。训练、确认和校准均为仿真。原始机械臂任务的[官方权重复算](omx.md)与单轴拟合分开。

## 基线的身份与改动

从仓库之外直接调用 [541a93a 官方模块](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/models/transformer.py) 的 TransformerActuator，读取 [weight_all 配置](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/configs/weight_all.yaml)。两文件分别校验 SHA-256，见训练脚本。没有分发官方源码、权重或数据。

- 保留 192 维、4 层、4 头、384 前馈、96 潜变量、门控、学习位置嵌入、均值池化、0.1 dropout 和 8 个历史向量加当前向量。单轴输入由可见 6 通道和重算误差共 7 项组成。外部模块配置为一个关节，含未监督的辅助头，共 1,435,110 个参数。原 OMX 为 36 维输入、5 个电机，参数量不同。
- 重新初始化。训练只用 c1、c2 的 192 个父试验、768 段历史，每段两套观测、原方案及四个训练脉冲。只监督负载角，不见模拟真参数、轴矩或未来真实驱动。新确认、校准数据不用于调参。单轴不使用 OMX 的 MJX 场景、预训练权重、特征标准化、任务多头监督、长周期调度或 EMA 选取。完整规模指官方网络主体和原帧数，不能解读为照搬官方训练方案。
- 训练观测取 463–599 ms 中间隔 17 ms 的九个接收时刻。网络在生成当前帧时按原接口取最后八个历史帧，因此核法训练和推理均同步去掉最早一帧，两个分支的有效历史都是 480、497、…、599 ms。第一个动作生效点 601 ms，最末实测样本在 599 ms。传播中的新帧用模拟位置与速度、共同驱动生成的电流，包龄与重复标记置零。新帧属于预测状态，初始帧为转子折算坐标。核回归和网络有相同传感器权限，特征提取和历史保留方式有别。
- 原方案和改动方案共享同一初始状态。驱动器按最后角度、速度与包龄外推，电流取最后接收量，积分项置零。各分支只读预案 0、17、…、187 ms 的 12 个样本，机械步长 1 ms，首步用上一条已发指令。评分时用原案完整目标，选择过程对九支使用同一参考。

## 怎样保证驱动和力矩更新频率相同

每条计划只计算一次名义驱动，所有头共用。驱动使用等效惯量 0.0055 kg·m²，比例项 25、速度反馈 0.60、积分 70、反算 15、限幅 3，电流系数 0.6，初阶电流更新系数 0.5。以上为简化仿真假设，不能用于实物设置。新源中的真实负载和驱动带宽未给模型。

所有修正都在共同名义角度 $q_D$ 上叠加偏差 $x$。以 1 ms 步长和梯形位置更新预计算线性映射，偏差速度用显式一步更新。每个块的常力矩修正 $c$ 在块内保持，最后一块截断。

$$
\hat q=q_D+x,\quad 0.0055\,\ddot{x}+0.60\,\dot{x}+25x=c.
$$

| 行名 | 作用 |
|---|---|
| driver | 共享的名义驱动，偏差恒为零 |
| direct | 官方网络给出块起点等效力矩 $3\tanh f$，减去该时刻的名义电流力矩作为 $c$。块内仍保留共同驱动的变化 |
| residual | 主基线。对相同官方网络用 $c=0.65\tanh f$，直接学习驱动校正 |
| paired | 与 residual 结构和预算相同，增加同历史动作效应损失 |
| kernel | 用相同采样保持的训练指令重新拟合 [AS-009K](causal_kernel.md) 分段响应和核岭回归。每块将其预测曲线按最小二乘投影到同一偏差传播器，$c$ 截到 ±0.65。块内目标只由当前已知的保持值和历史算出 |
| kn、nk、kr | 原案取首字母对应方法，指令响应差取第二个。k 对应 kernel，n 对应 paired，r 对应 residual。使用 [AS-009H](crossed.md) 的加法，不再次训练。组合后的等效修正可能超出任一单模型的幅度，不能直接当作物理力矩 |

direct 与 residual 对比同时改变先验和输出尺度。核法不使用网络优化，训练成本不同。配平的是预测端的驱动、动作时间网格和机械传播。核模型的两个脉冲响应分段仍利用训练设计。不同干预从未在同一输入序列中相互读写。训练用同一 dropout 掩码处理同历史的五支，推断关闭 dropout。

## 首次预检的更正

首次预测已通过方案与前缀结构检查，但发现核模型保留了 463 ms 的额外实测帧。首次两折摘要以 9c77684d、00eee4c7 开头。尚未打开新标签评分，随即废弃该版，保留网络权重并分别重算核训练和两折全部预测。最后的汇总只对应下方新摘要。原约定的九帧输入指准备的接收窗口。实际用于预测的是八帧实测加一帧自主生成的当前向量。

## 优化、重建与核验

每个模型 5101、5102、5103 三种子，同种子初始化和抽样相同。每步有放回均匀抽 16 段历史、各五支，固定 400 步。AdamW，权重衰减 0.0001，前 20 步从 1e−5 预热至 1e−4，余弦降至 5e−6，梯度范数裁到 1。令 $r=100(\hat q-q)$，损失为 $\sqrt{1+r^2}-1$ 全窗均值。paired 再加两倍同一函数作用于 $r_j-r_0$ 的均值，按四支全窗计。训练损失不可直接横比。没有将短预算解释成充分收敛。

先按 [AS-009B](branches.md) 和 [AS-010D](new_conditions.md) 生成本地数据。使用 WSL、Python 3.10、JAX 0.6.2、Flax 0.10.7、Optax 0.2.9、NumPy 2.2.6、SciPy 1.15.3、PyYAML。NA_ROOT 指向仓库外已核验的官方 NeuralActuator 子目录，单轴模型不依赖官方 pkl。训练为本机 RTX 5080 Laptop，统一用 CPU 重载全部权重并进行两面板推断，JAX 矩阵乘法设为 highest。重新训练时使用空缓存；已有权重默认不覆盖。显式重新拟合请隔离先前预测目录，以免混用。

```bash
export PYTHONNOUSERSITE=1 JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NA_ROOT="/path/to/Dynamics-Modeling/NeuralActuator"
JAX_PLATFORMS=cuda python -B tools/matched_axis.py
JAX_PLATFORMS=cpu python -B tools/freeze_matched.py
python -B tools/score_matched.py --check-inputs
python -B tools/score_matched.py --held --check-inputs
```

9/9 个网络共 3,600 步更新。分支倒序并改动末个未采样目标后，复核子集预测完全一致。抽取单支对批量最大差 5.97e−8 rad 以内。每折 20 份冻结结果，两折共 23,040 个选择，校准与确认预测及选择组合摘要分别如下。摘要覆盖数值，格式见评分约定。两套执行时钟复用相同选择。

| 折 | 评分前 SHA-256 |
|---|---|
| cal | `a11988a79d7fb12ff2fd8d19f2989c8650ac5dd6ef4146e3d783a3b15fb1e7e9` |
| confirm | `4febd436c21e5245f77c3aa6694c88322e90c668f7371c29965589147391d752` |
