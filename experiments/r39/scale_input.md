# 三个标尺独立积分，4,096 个父的合法历史完全相同

AS-R39G3 · [G1 证明](scale.md) · [G2 检验计划](scale_plan.md) · [动力学与额外标定](../../tools/r39/scale_data39.py) · [校验和任务图](../../tools/r39/scale_input39.py)

## 可复核的现象

- [25 项输入与标定](scale_receipt.json)全部签收，32 条依赖、66 件。[原初标与本次分组](scale_split.json)逐一对比 224,544 份先前初始命令及回包，新加入先导 64 与独立开发 4,096 个父，未发现复制的初标。每个父内部的尺度重复有意相同。
- [独立积分](scale_history.csv) 从实际方程更新各项物理系数、力矩常数和惯量。标尺 1 与未改程序逐值一致。标尺 2 跑完 160 拍，各机械状态、传感回包、传动轴矩、轴矩积分和格内负担与分析变换逐值一致。标尺 1.35 的相应分量最大绝对数值差小于 2.94×10⁻¹³，量化回包在全部 4,096 个父中仍完全一致。这里的数值差跨量纲仅用于舍入核查。
- [独立恒外矩](scale_pilot.json) 加在负载侧，不随未知标尺变动。改变内核与改成原标尺下相应外矩的平衡关系在 64 个先导父、4 种程序、3 个标尺上最大差小于 1.23×10⁻¹³。取其中 16 个先导父加密积分，288 个校准读数未变。正负恒外矩记录分别产生独立电流噪声，成对的三个尺度复用噪声编号。误差与截断见[先导标定](pilot_scale_calibration.csv)。
- 只能将外部标尺与已知驱动模型的结果分开解释。一个有已知外矩标定的版本拥有更多信息和更多试验时间。它不能反证没有这条信息时的误差下界。增加标定后，剩余误差仍可来自动力学、相位、噪声、有限静置和摩擦。

## 先导已经说明不能只数“可行性改变”

[六方法先导](pilot_scale_forecast.csv)使用 6101，64 个非零外矩及混合变化的父，未用到其他权重。joint 的外矩 MAE 在固定中点、正弦 400 拍标定和精确标尺下分别为 0.0711、0.0503、0.0502 N·m，预报轴矩 RMS 分别为 0.2455、0.1914、0.1908 N·m。这些只是先导。读取额外的标定数据不改变原预报的角度或电流。

[实际发令核对](pilot_scale_integrity.csv)共 64×3×17=3,264 条。标尺 1 和 2 的相同反馈选择在每拍发令与相应物理比例上吻合。[同史机会表](pilot_scale_opportunity.csv) 中，对主上限 1 N·m，1,088 个候选里有 599 个在两尺度下的绝对资格不同。只检查相对非增时差异为零。完全知情与只能选同案的真实最优合格收益均为 0.93185 mrad。两尺度可行集可能不同，但同一个动作仍可能落在最优集合的交集。即使一侧所有方案都不可行，若按原口径将其收益记零，另一侧决定共同选案也能达到该计分的上界。该现象不能理解成过限无害。

## 复算

从 [R39 已有分组](jobs.md) 的受控工作目录与 6101 末轮开始。保持 RUN 与早期标定资料不变。先导真正下发给模拟器的指令由本分支实际回包产生。完整评分保持未开。

```bash
python -Bu tools/r39/scale_data39.py create unit_pilot
python -Bu tools/r39/scale_data39.py fit unit_pilot
python -Bu tools/r39/scale_data39.py anchor unit_pilot
python -Bu tools/r39/scale_input39.py test
python -Bu tools/r39/scale_input39.py
python -Bu tools/r39/scale_input39.py --check
python -Bu tools/r39/scale_decide39.py pilot
python -Bu tools/r39/scale_execute39.py unit_pilot
python -Bu tools/r39/scale_score39.py pilot
```

[预报和决策](../../tools/r39/scale_decide39.py) · [真实分支](../../tools/r39/scale_execute39.py) · [评分](../../tools/r39/scale_score39.py)。下一项在相同物理方案中加入明确的传动轴矩任务，保留追踪和负担原判。对新增任务先存所有按合法预报算出的选择，后核对共同的真实物理后果。
