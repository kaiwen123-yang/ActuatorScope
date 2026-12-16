# AS-P13NRL　逐拍执行学习修正及首拍数值分歧

[闭环登记](p13_engine.md) · [物理信任读出](p13_neural.md) · [共享误差头](p13_common.md) · [同预算物理对照](p13_control.md)

**在 HM 上，相对精确 signed 的理想闭环跟踪有改善。相对未修正 GN4 和各同头对照，尚无稳定优势。** 闭环不再使用整段最优计划作真值。每拍只向被选指令推进状态、生成已收反馈，重新预测未来 200 ms。跟踪按实际执行的 200 ms 输出计 RMS。

## 三个分布和 12 拍因果回放

[执行器](../../tools/p13_neural_roll.py) · [新菜单分片](../../tools/p13_mismatch_roll.py) · [统计复核](../../tools/p13_roll_score.py) · [跟踪与计时](../../results/p13_roll_summary.csv) · [整父比较](../../results/p13_roll_pairs.csv) · [配置](../../results/p13_roll_receipt.json) · [决策统计](../../results/p13_roll_stats.npz)

- V 取原验证 512–639 父。H 取原七案、自由原生参考根 13121631 的 512–639 父。HM 取新菜单根 13121652 的 0–127 父。每组均为 128 开发父、1,024 段。分别使用 P13N 与 P13NM 的首种子 5101。V、H 各七种，HM 八种，合计 22,528 条逐方法轨迹、270,336 次决定。各方法有相同指令承诺、噪声、截止和 49 组合。起始时只用前 200 槽拟合，最后 40 槽收齐再决定。滚动过程中只共享完全相同的首动作前缀，发生分歧立即复制模拟状态和观察器。第十二拍只执行 13 ms。另用批量仿真器根据每拍实际索引重建所有输出，逐点一致。V 和 HM 的 GN4、signed 与 P13C 及 CM 的全量和四个任务平均值均逐项核对。
- consensus 为物理门控。若修正建议改案，仅在至少三世界的修正后代价支持新组合优于原组合时使用它。两组合仅第二段不同也会计入判断，但无首动作差异。H 与 HM 的首批试跑按块复用。整父重抽 10,000 次，根 111217。未做多重校正。
- 这组比较只问忽略计算迟到时能否改善跟踪。单线程 PyTorch 单条推理，C++ V、H 线程上限 3，HM 上限 2。对同一前缀共享物理预测，记录每个网络单独承担的转换、编码和推理时间，另加末包更新。没有将离线共享计算视为实时可行。

|开发组|GN4|signed|consensus|主模型|普通内容|静态|GRU|主模型减 GN4 的 95% 配对区间|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|V|26.85649|26.76345|26.79757|26.76796|26.73786|26.72833|26.78389|−0.08852 [−0.29361, 0.05999]|
|H|151.46462|151.44649|151.44680|151.44358|151.44095|151.47013|151.48370|−0.02104 [−0.09455, 0.04347]|
|HM|155.96879|155.98724|155.97414|155.85385|155.89911|155.87645|155.86873|−0.11494 [−0.23884, 0.00529]|

单位 mrad。V、H 主模型为 projected，HM 为 bridge。HM 减 signed 为 −0.13339 [−0.26204, −0.01028]。关闭共享预测头的 HM 跟踪为 155.95516，bridge 减该法为 −0.10131 [−0.21749, 0.01537]。HM 主模型对 GN4 有 60 父改善、65 父退步、3 父持平，最差 5% 父平均跟踪 224.90 对 224.68 mrad。相对 GRU 为 −0.01488 [−0.09439, 0.07638] mrad。一次性计划的选案遗憾下降不能直接代替滚动控制证据。

V、H、HM 主模型单次额外读出中位数是 4.55、4.75、4.76 ms，P99 为 6.22、6.41、6.72 ms。三者加上末包更新后，各自 0/12,288 拍在 1 ms 内完成。单条 CPU 读出需要改变调度或减少工作量。这一指标也不含总线开销。

## 编号平局与实际损失

[核验程序](../../tools/p13_first_audit.py) · [分方法复核表](../../results/p13_roll_precision.csv)

比较第一个时刻的相同输入，单条 CPU 与批量 GPU 对 13 × 1,024 个神经决策有 186 次计划编号差异。重新读取同一缓存，对这 186 次分别运行原批量 GPU 和单条 CPU，186 次均复现，排除了必须依赖后续动作反馈才能产生编号差异的解释。两案在 GPU 上的预测差距最大仅 0.0000611 mrad，实际代价差超过 0.001 mrad 的有 5 次。H 的第 202 行在第 32、4 号组合间切换，实际代价差 3.90255 mrad。HM 关闭共享偏差时的第 269 行为 1.58926 mrad。HM 的 bridge 仅 4 次编号不同，真值差最大 8.52×10⁻⁹ mrad。相近的预测代价不保证相近的真实代价，原编号及损失保留。该核验不等于两端所有算子逐位相同。

## 复算与故障恢复

接续 P13N 和 P13NM 的权重与视图。V、H 两批和 HM 四个分片可各自独立恢复。每块 32 段，按运行摘要查重。首批先导与全量共用分片。第一阶段禁止 GPU；最后的首拍重演在未隐藏 GPU 的独立进程运行。只审计公开闭环表时运行最后一行。

~~~bash
export OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 AS_THREADS=1
for case in V H
do
  CUDA_VISIBLE_DEVICES="" OMP_THREAD_LIMIT=3 python -Bu tools/p13_neural_roll.py "$case" --pilot
  CUDA_VISIBLE_DEVICES="" OMP_THREAD_LIMIT=3 python -Bu tools/p13_neural_roll.py "$case"
done
for i in 0 1 2 3
do
  CUDA_VISIBLE_DEVICES="" OMP_THREAD_LIMIT=2 python -Bu tools/p13_mismatch_roll.py "$i" --pilot
  CUDA_VISIBLE_DEVICES="" OMP_THREAD_LIMIT=2 python -Bu tools/p13_mismatch_roll.py "$i"
done
python -B tools/p13_roll_score.py --extract
python -Bu tools/p13_first_audit.py
python -B tools/p13_roll_score.py
~~~
