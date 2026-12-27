# 原策略自比、指派边界和波动参照的复算

AS-R39N3 · [N1 有限配对](coupling_plan.md) · [N2 秩检查](noise_floor.md) · [按程序的原策略自比](noise_self.csv) · [积分与配对数值](coupling_numeric.json) · [控制先导](coupling_pilot.json) · [额外参照先导](noise_pilot.json)

## 预先复算的结果

先导为 6 个模拟父，非主控制组。每个父含两条机械历史、四个程序。0 号与其余 7 个新扰动重新执行 dev、四次控制和低层反馈。用固定程序逐拍重算实际发令。每个配置核对 384 条轨迹。只用了先导模型验证接口，部分还没有受过正式风险训练。主策略不触发时的日志不代表最终收益。selected 在先导的统计试算中复制 strict15，只核验公式，没有重计为新实验。

|dev 同自身比较|跟踪改善，mrad|合格改善，mrad|任一臂负担增加|任一臂跟踪变差|
|---|---:|---:|---:|---:|
|相同扰动|0|0|0|0|
|独立编号的 56 个有序组合|0|0.001428|84.75%|66.22%|
|64 对均匀乘积|0|0.001250|74.15%|57.94%|
|各父可达下界|0|−0.006563|0|0|
|各父可达上界|0|0.008862|98.44%|92.19%|

主门槛为每个分量 10⁻⁷。相同扰动下 dev 从未主动触发，所以没有“触发后”的分母。把配对约定写清楚比只给一个百分数重要。以上 56 对是单一父与程序内的有序组合，各表项分别以 6 个父和 4 个程序等权。缩小极微小差异的影响，使用 0.01 A、0.01 N·m 的描述门槛后，独立编号的自比负担增加率为 1.64%。真实的电流、轴矩绝对值及高分位仍需报告。

- 72 个 2 至 7 阶测试矩阵包含并列、纯加性和离散值问题。逐项穷举全排列和无固定点排列，比对最小、最大、全体均值和非对角均值，最大差小于 1.85×10⁻¹⁴。合格改善的两行反例复得 0、1、0.5 mrad。拟合和校准用额外的 2,640 条 dev 轨迹，另 192 个未建标父与程序重复组合中 9 个超过秩界。固定 512 套各 40 个数值并枚举轮留位置，其中 128 套含并列设计，每套最多两次被标记。
- [控制重演](../../tools/r39/coupling39.py)在正式组读取原第 0 次承诺，再按每个新噪声独立运行全部四次。首请求相同、已承诺前缀不可改、重演一致。触发仍用原发令差大于 10⁻⁷ rad。局部对照另算本步实际发令与相同历史的未修正控制律的偏差。两种触发义项都保留。[统计](../../tools/r39/coupling_score39.py)在每个父和程序内求边界。对方法差共用相同配对。某项下界的排列未必也是另一项的下界。
- [参考构造](../../tools/r39/noise_rank39.py)对每个父的两臂、12 项负担与 55 个独立扰动拟合和校准，39 份分数与新分数按秩比较，另核对严格超过第二大值。实际原方法之外，只有仿真评估器能读取这些控制重复。

## 复算和依赖

按 [四次控制执行](loop.md) 和该页引用的数据顺序准备。先导允许在未加载本轮训练末轮时执行。完成原校准、控制与验收后，下面两张 [重复执行](../../tools/r39/coupling_queue39.py)、[基准](../../tools/r39/noise_queue39.py) 图并行。最后一项等两者签收。正式结果在新表发布。

```bash
python -Bu tools/r39/coupling39.py pilot
python -Bu tools/r39/coupling_score39.py test
python -Bu tools/r39/coupling_score39.py newpilot
python -Bu tools/r39/coupling_queue39.py test
python -Bu tools/r39/noise_rank39.py pilot
python -Bu tools/r39/coupling_queue39.py
python -Bu tools/r39/coupling_queue39.py --check
python -Bu tools/r39/noise_queue39.py base
python -Bu tools/r39/noise_queue39.py base --check
python -Bu tools/r39/noise_queue39.py report
python -Bu tools/r39/noise_queue39.py report --check
```

重复图 81 项、152 依赖。通常为 172 件，如果选定与 strict15 相同则有 8 份数组按同一回执指向已有结果。基准 9 项，汇总 1 项。均为有限作业，不改变 GPU 上的初始训练图。
