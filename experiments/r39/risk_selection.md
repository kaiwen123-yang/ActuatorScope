# 显式不可行惩罚在标定组中没有胜出

AS-R39AB18 · [原登记](risk_protocol.md) · [训练锁](risk_run.md) · [选择和核对程序](../../tools/r39/risk_policy39.py) · [遍历表](risk_grid.csv) · [选择锁](risk_selected.json)

## 为什么必须保留退化版本

只在 risk_cal 的 2,048 个早换载标定父上按登记顺序比较。48 组配置里，满足 5 项的为 0 组，满足 4 项的为 1 组，3 项为 8 组，2 项为 37 组，1 项为 2 组。对各自直接法增负担率未上升的有 40 组，**其中没有一组的合格改善同时胜过各自直接法和原直接法**。这直接限制了同一组动作只调惩罚能做出的改进。

[参数表](risk_grid.csv)中第 3 号（从零计数）唯一达到 4 项。负担系数 0.5、显式不可行惩罚 0、筛选差值 1。后两项都不参与选案。模型仍在训练时学习不可行风险，不能据此把成绩归因为在线惩罚或筛选。两项对应消融应与主方法逐值相同，单独在旧策略上加不可行惩罚应退回原主动。

|标定比较|相对本版直接|相对原直接|
|---|---:|---:|
|Q 差，mrad|+0.01876|+0.01489|
|增负担差，百分点|+2.759|+0.586|
|受损差，百分点|−4.541|−2.026|
|U 差，mrad|+0.02120|+0.01916|

本版主动和直接的首选差异率 23.54%，额外读包 Q 双差 +0.02624 mrad。这些都是标定值，不作为新父检查结果。

## 先冻结后产生真实后果

[每组决策数](risk_choices.csv) · [第一次锁](risk_first.json) · [回包锁](risk_received.json) · [第二次锁](risk_second.json)。在 4,096 个新父上，首次不同有 957 个。主动与直接分别给 2,694 与 2,122 个父使用非零动作。没有根据检查组的后果换设定。未调节非增容差。

[选择先导](risk_pick_pilot.json) 回归 16,896 个标定父与路径组合。[首选图](riskfirst_graph.json) 2/2、[回包图](riskreceipts_graph.json) 9/9、[后缀锁定](risksecond_graph.json) 1/1。复算接 [AB17](risk_run.md)。先决策、后回包、再冻结后缀，只有最后两行会读取或计算本轮检查轨迹的后续真实代价。每次 queue 后加 --check 核对对应阶段。

```bash
set -e
python -B tools/r39/risk_policy39.py pilot
python -B tools/r39/risk_policy39.py queue first
python -B tools/r39/risk_data39.py queue receipts
python -B tools/r39/risk_policy39.py queue second
python -B tools/r39/risk_data39.py queue execution
python -B tools/r39/risk_policy39.py queue score
```
