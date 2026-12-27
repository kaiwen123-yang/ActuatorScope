# 让真实新增信息和同样动作的机械影响分别计分

AS-R39A2 · [预先约定与推导](information.md) · [输入签收](probe_inputs_report.json) · [分组隔离](probe_split.json) · [屏蔽试验](probe_pilot.json)

## 从已知历史到一次真实换案

- [输入](../../tools/r39/probe_data39.py)。两个真实情景有共同的 160 拍历史，控制器只收到其中一份。潜在变化只在前缀开始或结束后生效。生成器按物理条件复核初始状态和报文逐值相同，预先确定 0、±3、±9 mrad 的四拍前缀。命令末端相同，均在幅值和变化率内。等幅不意味着实际能量或力矩相等。
- [前缀选择](../../tools/r39/probe_screen39.py)。冻结 joint 的名义估计，只在前瞻副本中替换可能改变的惯量。每个前缀接 17 个共同后缀和两种设计情景。在真实新包出现前锁住选择，另存名义预报。与主循环相比这里额外做了 5 × 2 × 17 次后缀试算，需单列计算预算。
- [新增反馈](../../tools/r39/probe_online39.py)。实际发完前缀后，同一个物理更新器分别读真实回包或本模型事前预计的回包。两条路径从同一内部状态出发，接受相同实发命令。后缀使用同一个固定候选表。低层外环仍读自己的真实报文，屏蔽只针对上层辨识。所有候选的收益、负担与风险先锁存，随后才执行评分的物理后缀。
- [教师](../../tools/r39/probe_truth39.py)和[评估](../../tools/r39/probe_score39.py)。以独立双精度仿真完成 20 拍实际运动。保留无干预的自然基线、各选案和所有备选的完整负担，分别复算误差。精确二元后验只在此处使用，不能输入真实策略。全段 RMS 可从前四拍与后十六拍的平方和还原。末段相同的候选在受不同前缀影响后，起点仍须分别保留。

## 技术证据

8 个正式开发组和 1 个接口先导共 4,160 个初标，在既有 197,472 份上追加后为 201,632 个不同指纹。输入 10/10 项、28 件，逐一复核，另有以下检查。

1. 三个通道 603 个离散区间，累计概率为一且与直接求差相容。交换真假两种情景后，600 个后验和其对偶相加为一。相同均值时两种质量恒为 0.5。
2. 400 个不同的效用与信号实例核对无信息、一比特、已知情景的上下界。人为令两种情景具有同一效用或令信号相同，均不应因新增辨识信息而探测。
3. 先导根 64 个独立父、两种程序、两种潜在历史、5 个前缀和 17 个后缀。双精度执行、两种价量公式、完整轨迹起点和后缀核对通过。对其中 16 个父的 160 个情景与前缀组合，改变新包只影响可读入的决策，屏蔽路径逐值不变。先导中的预测器用训练起点，不能计成正式的额外收益。
4. [运行图](../../tools/r39/probe_queue39.py)在输入图之后共 58 项、106 件预期输出、72 条依赖，另有一个结果汇总任务。先锁前缀，再生成报文，锁上层判据所需的全部后缀预报，再运行独立参考对象。最终选择使用 C 在其他校准组锁定的规则，不在 A 组重调。

## 复算

先完成 [R39 的训练](fit.md) 和 [控制选择与复查](loop.md)。先导无需等待模型训练。正式运行按下列依赖执行。派生物仅写入受控 RUN 的 r39/probe。

```bash
python -Bu tools/r39/probe_data39.py pilot
python -Bu tools/r39/probe_data39.py queue
python -Bu tools/r39/probe_data39.py queue --check
python -Bu tools/r39/probe_screen39.py pilot
python -Bu tools/r39/probe_truth39.py pilot
python -Bu tools/r39/probe_online39.py pilot
python -Bu tools/r39/probe_score39.py pilot
python -Bu tools/r39/probe_queue39.py test
python -Bu tools/r39/probe_queue39.py
python -Bu tools/r39/probe_queue39.py --check
python -Bu tools/r39/probe_queue39.py totals
python -Bu tools/r39/probe_queue39.py totals --check
```
