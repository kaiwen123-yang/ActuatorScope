# 从每个关节的同一读出到末端力

AS-R39R21 · [预定实验](metric_force_plan.md) · [建模和恢复](../../tools/r39/metric_force39.py) · [同切点评分](../../tools/r39/metric_score39.py)

对每个关节用相同的 10 维输入和奇对称网络读出作用。权重版本增加一个 24 通道小网络，在正、负两次输入上先取平均再取双曲正切的一半。减去四个关节的均值后取指数，产生四个正权重。输出力通过 3×3 加阻尼正定方程计算，保留对权重、关节作用和雅可比的梯度。平移试验将训练折的固定电流增益和每个姿态的雅可比用于生成微扰。各位置的模拟增量在同一个样本上比较，未新增真实力标签。

|版本|加权|平移|额外空载约束|接触力矩损失|
|---|---|---|---|---|
|plain，原 R6|否|否|有|有|
|metric|有|否|有|有|
|shift|否|有|有|有|
|both，主方法|有|有|有|有|
|noquiet|有|否|无|有|
|notorque|有|有|有|无|

notorque 仍用电流平移的虚功关系。只撤掉真实接触记录的力矩监督。noquiet 单独与 metric 对照。原 R6 的每条输入记录保留，评分统一重取 R12 的共同切点。

[数值先导](metric_force_pilot.json) 在 19 个位置检查力矩奇对称、权重偶对称、正交旋转、单位权重和正规方程。旋转误差小于 8.4 × 10⁻¹⁷，单位权重相对单精度保存的原逆结果最大差 7.48 × 10⁻⁹，正规方程残差小于 1.4 × 10⁻¹⁸。独立数值梯度与反传核对通过。对 12 行电流做共同平移，其余九维特征最大变化 4.47 × 10⁻¹⁶。六种结构各重复三步后权重相同。[原 R6 评分先导](metric_score_pilot.json) 的 54 条记录 × 六项指标与原表逐值一致。

在 D57 已有 R6、R12 的受控开发数据和签收后运行以下命令。每 200 步保存优化器、学习率、统计与权重，批序和虚拟扰动由固定种子重建。先导只确定实现正确性，性能在 54 个版本统一冻结后检验。

```bash
set -e
python -B tools/r39/metric_force39.py pilot
python -B tools/r39/metric_score39.py pilot
AS_METRIC_CPU=5 python -B tools/r39/metric_force39.py queue
python -B tools/r39/metric_force39.py queue --check
python -B tools/r39/metric_score39.py queue
python -B tools/r39/metric_score39.py queue --check
```
