# 同一候选在看见新包前和看见新包后怎样计算

AS-R39Y2 · [Y1 的原假设和配对](active_branch.md) · [Z 的状态更新](branch_implementation.md) · [初始记录](recourse_split.json)

## 拟合与部署边界

- T 的 12 个已评分组仅为本次学习资料。[旧运动的最后八拍](../../tools/r39/recourse_training39.py)单独处理，沿用 [原 T 合法命令](dual_run.md)、[已签收输入](recourse_history.json)和已经公开的实验范围。前后两次提交的独立检查换成新抽取的 24 个组。原来 232,864 条中不含这批 6,208 个新起点，包含先导与上次的所有初标比较。新输入与前次完全重复的命令及回包组合为零。
- [控制器](../../tools/r39/recourse_policy39.py)先从每一条机电解释产生 8 拍预演和 17 个反馈后缀，保留预演前段。对物理状态、门值、记忆和质量的主动控制路径直接调用 Z 的 infer、frame、assimilate 和 simulate。每条假说的最后一份虚拟包独立进入它的后续低层。新读数只能修订实际到达的后缀起点。对照只更新质量时沿用原后果；只更新响应时用新后果但保持旧质量。风险查真实 28 拍的 12 项，主效用在预报侧沿用 T2 的超限代价。
- [校正](../../tools/r39/recourse_choice39.py)的 86 列来自有符号幅值、幅值大小与平方、160 拍质量与幅度、终末位置和三通道读数、已知任务点、两解释下保留与直接最优案的九量变化、分离度、最优包络和报文差。用同一组训练前缀估计分离用的共同协方差。拟合两列效用变化的同时，另拟合总差验证线性。先导用了自己的样本检查计算，不用于效能主张。六个模型上两列之和与总差的最大差在 8.75×10⁻¹³ 内。
- [先导选择](recourse_pilot.json)在初始权重上查六法信息接口。128 条物理历史里有 81 个不同首输入，按各自七个前缀收到八拍后有 834 个不同输入。所有合并先查完整命令、报文和任务，再恢复对应的原分母。[真实对象](../../tools/r39/recourse_plant39.py)用另一套模拟器推进。先导在两种步长各执行 15,232 条，代价独立复算最大差 7.11×10⁻¹⁵ 以内。积分加密时 896 个前缀臂次中有 9 个实际回包变化。未将一次数值自洽视为全部阈值稳定性。[先导计分](recourse_score_pilot.json)包含 96 个条件行和 16 个比较。
- [分组评估](../../tools/r39/recourse_score39.py)先对同一父的两臂计量。切换后续策略和切换低层命令分开。增负担使用任一臂触发。burden_index 是 12 个增量分别以 0.01 A 或 N·m 归一后最大正值的双臂平均，不能解释成有量纲的负担数。效用读数与校正用的两列仅依赖初次候选前缀，屏蔽和读取不会改变这个前缀的两份潜在结果。当前状态误差只在屏蔽和全部修订下报告，避免把对照拼成一次不存在的完整输出。

## 复算

从 [T5](dual_result.md) 和 [Z5](branch_inputs.md) 完整受控输入开始。运行 [历史准备](../../tools/r39/recourse_data39.py) 和[任务图](../../tools/r39/recourse_queue39.py)。先导可在首批输入签收后先行。下列次序给出没有并发要求的复算方法。实际 tmux 按输入签收、旧 T 处理、Z 末轮及先导回执衔接。

```bash
python -Bu tools/r39/recourse_data39.py queue
python -Bu tools/r39/recourse_data39.py queue --check
python -Bu tools/r39/recourse_plant39.py prefix rehearsal
python -Bu tools/r39/recourse_plant39.py update rehearsal
python -Bu tools/r39/recourse_plant39.py score rehearsal
python -Bu tools/r39/recourse_policy39.py first rehearsal
python -Bu tools/r39/recourse_policy39.py post rehearsal
python -Bu tools/r39/recourse_choice39.py pilot
python -Bu tools/r39/recourse_score39.py pilot
python -Bu tools/r39/recourse_queue39.py test
python -Bu tools/r39/recourse_training39.py
python -Bu tools/r39/recourse_training39.py --check
python -Bu tools/r39/recourse_queue39.py
python -Bu tools/r39/recourse_queue39.py --check
```

旧运动处理 12/12 项已签收。新控制图逐项查依赖传递，201 作业、444 条依赖、1,172 个登记路径。任意检查组的实际新回包都依赖全部首决策，任意真实后果都依赖全部第二决策。未在此页预填正式结果。
