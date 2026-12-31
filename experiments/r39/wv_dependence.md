# 检查情景是否把各轴同时发生的变化配对正确

AS-R39WF0 · [预测分布](wa_distribution.md) · [已知局部方向](wa_solver.md) · [补充测量](wa_protocol.md)

内部探索中，保持每行预测值不变而打乱各行的情景对应后，联合能量分数改变很小。参考 Scheuerer 与 Hamill 在 [Variogram-Based Proper Scoring Rules for Probabilistic Forecasts of Multivariate Quantities](https://repository.library.noaa.gov/view/noaa/22327/noaa_22327_DS1.pdf) 第 1323 页式 (3) 的配对差异评分。原文讨论的是多变量预报。此处独立实现，仅作诊断，不引入原文领域数据。

[复核程序](../../tools/r39/mx_wvverify.py)在预先固定的 16 个方向上，对后续电机 24 项做归一化投影。给定一份真实方向投影 y 和预测的 K 个完整情景 x，计算

$$V(y)=\frac{1}{276}\sum_{i<j}\left(\sqrt{|y_i-y_j|}-\frac1K\sum_s\sqrt{|x_{si}-x_{sj}|}\right)^2.$$

数值小表示每一对指标差的半阶绝对矩更接近。先在每一父内按真实噪声、两机制及方向等权，再做父间比较。全体 276 对中，属于同一轴的有 36 对，跨轴 240 对。另看前 6 个下降方向和其他 10 个方向。把整组情景反序应保持分数不变。独立打乱各通道保留边际值，可能改变配对差异。该分数对共同偏移本身不敏感，因此须和单通道及实际控制共同报告。

程序自检发现分批选取时方向表也必须随样本同切片，已更正。拟合样本前 12 父的两组加权恒等式最大差低于 3.47×10⁻¹⁸。此比较未用于训练。新目录在 wameasure 与 wapredict 齐全后用 `python -B tools/r39/wa_pool.py start align wvverify:2:0`，已有环境只用 verify align。
