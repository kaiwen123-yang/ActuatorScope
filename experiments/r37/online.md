# AS-R37S1 · 一台虚拟电机如何连续更新、预报和输出控制建议

2026-12-24，D57 计算。这里操作数值数组，未接入任何总线、电机或实物。将 [B4 双组状态](query.md)、[B6 区间转移](physics.md)和 [C8 反馈后续](suffix.md)放入同一 [CPU 接口](../../tools/r37/online37.py)。当前为合成单轴原型。原 [B3](stream.md) 仍支持自由反馈回调。两个接口的时延范围不同。

## 调用顺序

在受控环境、已取得同种子权重和观测侧初标时运行。只用最初 48 个已发命令、三通道返回包和标定状态启动。一次 observe 表示实际历史中新发生的一拍，前两个参数分别为发出的命令和这拍结束时真实收到的数值。历史只保留一段 8 拍的原始输入、物理状态、证据统计、上一次完整段及其慢记忆。查询时需要一个已完成段和当前新包。训练主要在标定后约一百拍的历史上进行。完整段结束会替换物理解，期间的查询修订只用于该次预演，不会当作新测量再输入。

```python
import sys
sys.path.insert(0, "tools/r37")
import torch
import numpy as np
import online37
import task37
from fresh37 import LAWS

torch.set_num_threads(1)
visible = task37.public("pilot")
u = visible["cmd"][0]
z = visible["packet"][0]
cal = {k[4:]: v[:1] for k, v in visible.items() if k.startswith("fit_")}
motor = online37.Online(online37.estimators(6101, composed=True), u[:48], z[:48], cal)
for issued, packet in zip(u[48:], z[48:]):
    predicted_before_reading = motor.observe(issued, packet)

state = motor.snapshot()
given = state.forecast(np.zeros((1, 10), dtype="f"))
closed = state.feedback(visible["ref"][0], LAWS)
proposal = state.recommend(visible["ref"][0, :20], "retain_dense")
print(given.mean.shape, closed.commands.shape)
print(proposal.command_rad, proposal.first_difference)
```

- composed 为 False 时使用 B4 的更新与原 port 转移，为 True 时用同种子的 B6。没有已有初标时可用相同标定程序一次性估计，需要 CUDA。示例给出初标后可在无可见 GPU 的进程内运行。该示例实测输出尺寸为 (1,10,6) 和 (3,16,30)，首个计划差异在第 2 拍。
- forecast 的输入为计划数 × 拍数的命令，单位 rad。feedback 用同一目标和不同控制律输出各解释下的命令及响应。输出六通道依次是源时刻驱动角 rad、角速度 rad/s、报文电流 A、物理末端负载角 rad、轴矩 N·m 和末端电流 A。
- recommend 只返回数值。首个差异为 0 表示没有差异，1 表示当前拍就与 dev 不同。retain_dense 以原后续策略为比较对象，预报收益与是否立刻改令分开。只有在确实采用建议时，下一拍才以其 residual 和缩短一拍的参考重新规划；若采用了其他输入，按实际输入更新。所有实际历史仅通过 observe 前进。

## 数值与时延

[跨实现检查](../../tools/r37/online_test37.py)固定 8 条合成先导历史，同一历史在 153–160 拍八个物理相位查询。已知命令、三套控制律、两类控制建议和 17 个候选的帧内代价均同 GPU 预报比对。重复查询和历史继续推进后，之前的快照输出必须不变。[首批记录](online_first.json)

第一次单实例帧内积分在传递数组地址时未保留临时连续数组。两份早期 CPU 摘要虽有进程完成回执，独立比较发现轴矩异常，**均已作废**。修复为在原生调用期间持续持有命令和修正数组。问题只发生在新单实例 CPU 预演；GPU 训练、批量执行和单独的 B3 未使用这段调用。两个 6101 组合用 wave78 重演，full 的另两个种子用 wave79 复核，保留失败摘要及替代记录。每份新报告还在首条历史的八个相位用独立双精度 NumPy 积分对照。

|首批通过的版本|给定输入最大轨迹 RMS 差 mrad|17 案稠密代价最大差 A / N·m|双精度核对最大分量差|3 律共 192 例中命令出现差异|
|---|---:|---:|---:|---:|
|full 6101|9.90e−6|3e−7 / 5e−7 左右|1.55e−6 以内|0|
|full 6102|8.00e−6|1.1e−6 / 4e−7 左右|1.17e−6 以内|1|
|full 6103|9.70e−6|4e−7 / 4e−7 左右|1.63e−6 以内|0|
|composed 6101|1.09e−5|3e−7 / 7e−7 左右|2.33e−6 以内|1|

[单实例独立控制](../../tools/r37/online_replay37.py)另从四个新任务各取父序号 0、37、146、375，合计 16 父、32 条历史。按与原 GPU 相同的模拟外生流，CPU 单独发令执行 20 拍。首个 full 6101 的 shape 和 retain_dense 各 640 拍，发令差均无超过 1e−6 rad 的历史。按查询、规划和更新合计，单线程时延中位数为 44.35、151.87 ms，两个控制器都为 640/640 拍超过 20 ms。此处不计首轮拟合、通信和独立真实对象积分，测量于共享 D57。控制输出在数值上能复核，**没有证明能每 20 ms 重新做完规划**。按时刻假设的零计算等待收益不能直接当作在线部署性能。

[资源采样](run_sample.json) · [采样方法](../../tools/r37/load37.py)。北京时间 13:49:43–13:50:20 的 30 个间隔，25 核配额所在组平均使用 16.71 核，能按相邻进程匹配到本组工作的下限为 16.42 核。利用率为整卡读数，每次采样 100%。总显存 97887 MiB，平均已用 62726 MiB，其中实验进程约 62637 MiB，平均 15.93 个 GPU 进程，11 个训练进程。没有发生 OOM。该片段反映共享负载，不代表整轮的独占卡耗时。采样仅记录，无任务完成时限。

复算顺序为 wave75 同输入 GPU 预演，wave76 纯 CPU 回放，wave77 依赖 wave70 中已签收的实际控制，wave78 和 wave79 保留两项修正复核。使用 `python -B tools/r37/queue37.py status wave75 wave76 wave77 wave78 wave79` 查证，资源重新采样用 `python -B tools/r37/load37.py sample2`。
