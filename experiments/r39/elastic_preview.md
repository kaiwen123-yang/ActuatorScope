# 三条观测分支和五种未来的机电预报

AS-R39E6 · [数据协议](elastic_protocol.md) · [初始分组](elastic_roots.md) · [预测转移](../../tools/r39/elastic_prior39.py) · [真对象执行](../../tools/r39/elastic_truth39.py)

|队列|已完成任务|主要产物|
|---|---:|---|
|[学习准备](elasticobservation_graph.json)|21/21|[10,240 个父](elastic_observation_lock.json)的准备轨迹，含 4,096 观测学习、2,048 标定和 4,096 行动估价父|
|[行动后果](elasticlabels_graph.json)|9/9|[4,874,240 条仿真候选](elastic_training_labels.json)，限行动估价学习父|
|[预报](elasticprior_graph.json)|29/29|[两种物理转移共 56 份](elastic_forecasts.json)，含 4,096 个新检查父的事前预测，不含检查后果|

同一份 160 拍历史先由原联合主干和 arrival 推断初始状态，去掉旧恒外矩及符号阻力项，弹性刚度与阻尼进入新的连续方程。新生成的三种准备轨迹以相同物理状态和循环记忆起步。后八拍的每条路径只用本分支的上条虚拟回包，零外载仍为零。对照 static 直接保持基准物理系数，起点、共同主干、目标选项与候选一致。此 static 是冻结到相同起点的专门对照，不借用 AB14 独立静态模型成绩。

第 168 拍先复制尚未接合的全部机械状态与循环记忆，再改变刚度、阻尼或保持分离。每条预测都用各自预报的量化报文进入真实形式的外环。计算从准备起的 28 拍跟踪、负担与联合损失。程序在调试父检查换方向和调换准备顺序、晚分支在接合前相同、空载预测外矩为零，并单独核对真实仿真基准相对自身改善为零。[预测先导](elastic_predict_pilot.json) · [真对象先导](elastic_truth_pilot.json)

分组冻结后按下列命令执行。预测端与真对象学习端可并行。每个 queue 完成时另加一次同命令附带 `--check`。本步的检查父没有进入真对象计算。权重和预报仍须走首次决策锁及实际回包后的第二决策锁。

```bash
set -e
python -B tools/r39/elastic_truth39.py pilot
python -B tools/r39/elastic_truth39.py queue observation
python -B tools/r39/elastic_truth39.py queue labels
python -B tools/r39/elastic_prior39.py pilot
python -B tools/r39/elastic_prior39.py queue
```
