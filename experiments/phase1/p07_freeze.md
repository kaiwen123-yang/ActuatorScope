# AS-P07F　正式评分前的模型和决策记录

[协议](p07_protocol.md) · [仿真器](p07_axis.md) · [价值探测](p07_active.md) · [数学与核验](p07_method.md) · [主训练表](../../results/p07_training.csv) · [预测清单](../../results/p07_predictions.csv) · [预检表](../../results/p07_score_checks.csv) · [力矩适配记录](../../results/p07_torque_lock.csv) · [评分器](p07_score.md)

本次主评分摘要为 `b8dc7935a9be0eeee119fbc86f0bb5fd58983a29dc61ff296be46443fce2a969`。补充力矩适配摘要为 `fb99a0fb781aafde82e0b69f484913a49f2d2ab0661b837716c056bdedb5b4c6`。两项仅完成输入预检。预检读取模拟源清单的摘要与排序、参考、估计、选择和模型来源，独立评分才打开确认响应。主脚本绑定上游源码、清单、抽样表、标定与预测文件。摘要保障本次缓存的一致性。不同运行的 MAT 容器头、训练耗时等元数据会变，复现时用本次新摘要，同时核对逐项波形和选择，不能把跨机复算说成本次原始缓存。

- 7 配置 × 3 个种子，8,400 次更新。Transformer 156,740 参数，GRU 38,276，同求解头的 NeuralActuator 1,479,722。每个种子的批次和标定开关摘要跨 7 个配置一致。另训 3 份 1,451,046 参数的单轴力矩输出适配，共 1,200 步，相同抽样和训练目标，不注入标定，因物理先验不同另表比较。
- 主面板 58 份预测 × 2 视图 × 1,024 条历史 × 2 控制器，各 5 个候选，合计 237,568 次选择。58 份逐个重算选择。反转增益顺序并修改未采样参考，每份抽 128 条检查，最大轨迹差 0。按预测角度还原指令最大差 7.13e−8 rad 以下。full 在 zero 与 value 下软衰减系数的平均值为 0.01837、0.55452。校准置信度能改变约束强度，效果须用独立评分检验。
- 额外力矩对照的 12,288 次决策只与零标定面板比较。正式判断仍以预先指定的同头比较为准。[公开表判决脚本](../../tools/p07_verdict.py)在评分前编写，额外报告逐一种子和每次剔除一个父时的均值差范围。

## 从干净副本复算

先在项目外配置 [NeuralActuator 原实现和 JAX 环境](orth_controls.md)，NA_ROOT 指向该版本的本地只读源码。CUDA 使用 JAX_DEFAULT_MATMUL_PRECISION=highest、JAX_PLATFORMS=cuda、XLA_PYTHON_CLIENT_PREALLOCATE=false，单线程 OpenBLAS 和 OMP。所有命令在仓库根目录执行。权重和逐时刻矩阵放在忽略的 local/。历史表与本机新运行的用时可能不同，复算请使用独立副本。

1. MATLAB R2025b 依次执行 `run('matlab/mismatch_axis.m')`、`run('matlab/orthogonal_axis.m')`、`run('matlab/orth_probes.m')`、`run('matlab/feedback_axis.m')`。按[等预算菜单](equal_probes.md)执行 `python -B tools/design_equal.py` 和 MATLAB `run('matlab/equal_probes.m')`。P07 只借用这些历史工程中的训练折和探测设计。
2. MATLAB 执行 `run('matlab/p07_axis.m')`、`run('matlab/p07_probe.m')`。随后按 [选择器说明](p07_active.md) 先 train 再 confirm。用其 CPU 双精度命令复查冻结编号。
3. 在 JAX GPU 环境中运行下面四条。主模型不传 --models 即训练全部配置。各项独立缓存，已存在时优先做核对。

~~~bash
python -B tools/p07_net.py
python -B tools/p07_freeze.py
python -B tools/p07_torque.py --train
python -B tools/p07_torque.py --freeze
~~~

4. 运行 `JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -B tools/p07_checks.py` 和 `python -B tools/p07_score.py --self-test`。主表和补充表分别运行 `python -B tools/p07_score.py --check-inputs` 与 `python -B tools/p07_torque.py --check-inputs`，各自记录摘要后，将 --check-inputs 改为 --score --expect 并附对应摘要才可评分。后者需 JAX 环境。最后运行 `python -B tools/p07_verdict.py`。
