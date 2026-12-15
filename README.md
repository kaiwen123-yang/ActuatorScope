# ActuatorScope

**Control-oriented neural actuator identification and sim-to-real validation**

研究执行器在负载、速度和频率变化时的动力学，尤其关注时延、摩擦、限幅和恢复。目标是根据可获得的历史测量和后续指令，预测输出轴响应，以及仿真控制器移到实机后会出现多大偏差。

## 研究阶段

| 阶段 | 核心问题 | 需要的证据 |
|---|---|---|
| 1 · 机电辨识 | 在内部固件未知时，怎样识别暂态和隐状态？ | 独立转矩测量，按工况留出的自主多步预测，与灰箱模型和轻量网络公平比较，冻结控制器后做实机验证 |
| 2 · 闭环理论 | 如何把动态模型误差传递到不同控制器的性能指标？ | 明确假设、可计算的误差界、未参与训练的外环控制器和实测失效条件 |
| 3 · 跨系统学习 | 同一方法能否适应新硬件和不同传动机理？ | 整类硬件留出，零样本、短时校准、全量重训分别评价 |
| 4 · 长期研究 | 学习规则能否跨不同物理机制推广？ | 额外动力系统上的独立复现和适用边界 |

第一阶段完成后再整理稿件，按核心贡献从 IEEE/ASME Transactions on Mechatronics、IEEE Transactions on Industrial Electronics、Mechanical Systems and Signal Processing 中择一投稿。目前只考虑中科院大类一区目标。其他分区论文仍是学术对照。不会将相同成果并行投给多刊。

## 当前状态

项目处于第一阶段，仿真优先。已完成合成换向试验、三参数辨识、短窗噪声诊断与[单轴线性机电仿真校验](results/axis_linear_check.csv)。下一步分别加入限幅、时延和低速摩擦。当前未取得本项目的实体台架测量、神经模型优越性或实机迁移结论。

**第一阶段入口**　[执行计划和首周安排](docs/05_第一阶段执行计划.md) · [实验协议](experiments/phase1/README.md) · [27 个计划工况](experiments/phase1/scenarios.csv) · [单轴台架国内选型与询价清单](docs/06_单轴台架国内选型.md)

从仓库根目录用 MATLAB 运行 `run('matlab/plan_phase1.m')` 可重建计划表，236 条是拟生成的轨迹数。运行 `run('matlab/pilot_noise_check.m')` 可重算已完成的[噪声诊断](results/pilot_noise.csv)。

[每日日志](logs/daily/) · [第一天的决策与核验](logs/daily/2026-12-15.md)

## 研究资料

[立项建议](docs/01_独立立项建议.md) · [文献与分区核对](docs/02_文献与分区.md) · [候选方向取舍](docs/03_候选方向与评分.md) · [数学推导和试验设计](docs/04_理论算例与验证.md)

[闭环频响交互演示](docs/闭环误差演示.html) 可在下载后用浏览器离线打开。两个开环频响误差接近的模型在不同控制增益下可能互换排名。该例为专门构造的稳定线性系统。

## 首个可运行实验

[实验说明、模型和原始轨迹](results/README.md) · [MATLAB 源码](matlab/run_pilot.m) · [Simulink 文件](matlab/ActuatorScope_PI.slx)

在仓库根目录运行 `run('matlab/run_pilot.m')`。已在 MATLAB R2025b 和 Simulink 上验证。三种抗积分饱和反算增益下，两种早期历史导致的换向过零时间差为 55、21 和 0 ms。模型采用人为给定的归一化参数。这是对照设计验证，尚未进行新网络训练。

![配对换向响应](results/pilot_response.png)

### 简单灰箱对照

运行 `run('matlab/fit_pilot.m')` 可以从每对轨迹的 A 估计三个系数，用 B 的指令独立预测另一条响应。[结果](results/pilot_fit.csv)显示，在已知正确模型结构、无噪声且真值落在参数网格内的条件下，简单递推已能恢复响应。后续要检验在结构失配、测量误差和未知负载下，学习模型能否提供额外价值。
