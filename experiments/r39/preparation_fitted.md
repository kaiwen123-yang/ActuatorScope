# 学会从新包辨识轻重载后，还需要测控制收益

AS-R39AB3 · [时钟和预设对照](preparation.md) · [输入和物理预报](preparation_run.md) · [模拟结果锁](prepare_training.json) · [训练历程](prepare_curves.csv) · [权重锁](prepare_fitted.json) · [标定的条件概率](prepare_channel.json)

## 同一状态交给谁

1. B 在共同起点只看过去估计的状态。八拍准备动作的虚拟传感预测和两个可能任务的分支代价分别保留。每个任务的估价器可为两个方向都预计算，但不能在首决策内使用实际方向。主方法的候选受 [I 的传输时钟](arrival_result.md) 约束。
2. C 的输入有 104 个基础分量，包括已到历史、初始机电估计、目标选项、代表载荷、准备命令和动作偏置。再加 48 个候选条件分量，包括末端快状态、逐段传感与运动量、预测的峰值时刻和代价。去物理候选对照把后 48 个分量置零。训练每个机械父包含两个载荷、两个可能目标、七个前缀和 16 个后缀，去掉一个重复保留项。两个收益头和两个事件头加动作差、机理动作双差。读出后仍对 17 个编号完整选案。
3. A 的观测网络有 185 个量。两个解释的虚拟传感、当前实际前缀自己的回包和相对各解释的创新分开构造。隐藏载荷只参与训练目标，实际方向也没有进这个网络。以分数区间修订两种机理的质量，然后直接查同一份条件响应的最优后缀。主对照 direct 与主动法都能用这种修订。屏蔽版只撤走这条修订路径，低层仍读真实包。

[训练脚本](../../tools/r39/prepare_learn39.py) · [两次决定](../../tools/r39/prepare_choice39.py) · [整段计分](../../tools/r39/prepare_score39.py)。训练组 4,096 个父、1,949,696 条物理候选。9 个观察网络合计 18,432 次更新，15 个候选读出合计 61,440 次，共 79,872 次。[后果签收](prepare_training_graph.json) 和 [拟合签收](prepare_learn_graph.json) 已完成。模型与对照的采样和同类初始化一致，先在全部末轮签收后才读取四个标定组的响应。

## 从标定折能看出什么

[全部分数通道](prepare_channels.csv)。下表为在标定折自身估计的八档概率表下，等先验时较小联合概率的和。每前缀 2,048 父、每父两个载荷，计数有平滑。该值受分数分箱、设备分布和样本量影响。这里的互信息也只以 A 的分数区间为变量，不是对所有原始报文的信息量估计。

|主方法前缀|互信息，nat|估计轻重混淆率|
|---|---:|---:|
|0|0.02426|46.91%|
|+6 mrad|0.30200|22.17%|
|−6 mrad|0.30566|21.39%|
|+15 mrad|0.65546|1.24%|
|−15 mrad|0.64267|1.63%|
|+30 mrad|0.68986|0.10%|
|−30 mrad|0.68970|0.10%|

这个表给出了强激励可能有较高辨识力的依据，不能证明需要这么强的动作。选择还要看受到影响的反馈后缀及准备代价。若重载在准备结束后才出现，两条先前报文完全相同，即使该通道在早换载的标定组上很准也不能提前判断这一变化。

## 校验与顺序

[学习先导](prepare_learning_pilot.json)核对反事实另一臂的实际报文不改变本臂特征、改变任务符号不改变载荷证据和相同初始化重训。[决策先导](prepare_choice_test.json)核对无信息的等号、可用信息不低于相同后缀、任务换序、1,792 个后验选案与直接枚举。计分先导的随机样例把相同历史指示量的维度少写了一维，首次断言前报错。补齐任务维度后，64 父、两臂、两方向、12 项负担与机会界均通过。

从 [AB2](preparation_run.md) 的学习后果开始。在受控 RUN 中按以下顺序连接。各图完成才能过相应的 `--check`。这里没有用原型在检查组的结果选取模型。

```bash
set -e
python -Bu tools/r39/prepare_learn39.py pilot
python -Bu tools/r39/prepare_choice39.py test
python -Bu tools/r39/prepare_score39.py pilot
for instruction in "learn" "choice first" "truth prefix" "choice second" "truth final" "score"
do
    read -r step phase <<< "$instruction"
    python -Bu "tools/r39/prepare_${step}39.py" queue ${phase:+"$phase"}
    python -Bu "tools/r39/prepare_${step}39.py" queue ${phase:+"$phase"} --check
done
```
