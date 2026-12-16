# AS-P14E　把每个候选接回真实反馈再训练

[近似标签](p14_lite.md) · [干预模型](p14_cause.md) · [控制与计时口径](p14_roll.md) · [生成](../../tools/p14_intervene.py) · [重训](../../tools/p14_refit.py) · [独立复核](../../tools/p14_refit_score.py)

## 标签差异

本项的 exact 指真实模拟对象在假定本次动作后继续反馈，GN4 再次计算后续动作。它是该下游策略的完整模拟结果，并非全局最优控制，也不代表实物。用 13121631 开发 512 父 × 8 段 × 12 拍 × 7 案生成 344,064 条标签。使用原 GN4 历史作为分叉点。每个分叉仅替换首个 17 ms；后续让 GN4 读取本分支新测量重算。每个候选响应另用原积分器按执行序列复算。每拍代回 GN4 原案，核对标签、动作和整段 RMS，所选历史不向学习模型透露其他分支结果。

[逐拍差异](../../results/p14_refit_labels.csv) · [训练代价](../../results/p14_refit_targets.npz) · [重训记录](../../results/p14_refit_receipt.json)

原近似方法固定后续动作编号，低层反馈仍然沿各自分支。重新规划后 3,473/49,152 个边界的最小代价编号不同，其中 3,380 处改进超过 10⁻⁸ mrad。强制采用近似标签最优案时，在真实重算下多损失超过 1 mrad 的有 351 处，最高 122.493 mrad。两套标签的所有候选绝对差均值 0.15920 mrad，最高 440.316 mrad。后者包括没有被选中的极差候选，不能写成实际控制退步。

## 配对训练和控制

同样的 64 父批次、2,048 步末权重、5101–5103 三种子和预测输入。六种结构共 18 份，36,864 次更新。每种与原模型的抽样摘要一致。真实闭环固定使用 5101。训练前曾由旧生成器导入时隐藏 GPU，恢复调用者的设备掩码后启动，没有重训旧模型。首版导出摘要把纳秒值放进微秒字段，保留原始文件，改成除以 1,000 后重新测量。恢复路径只认可原训练代码、输入分片和既有签收匹配的旧权重。

[逐组汇总](../../results/p14_exact_summary.csv) · [配对区间](../../results/p14_exact_pairs.csv) · [时钟](../../results/p14_exact_timing.csv) · [控制器摘要](../../results/p14_exact_receipt.json) · [决策记录](../../results/p14_exact_stats.npz) · [仅替换训练标签](../../results/p14_refit_ideal.csv)

|全程方法|理想 RMS，128 父|实测时钟 RMS，32 父|实测指定主解 / 3,072 拍|
|---|---:|---:|---:|
|GN4-49|155.97872|161.09555|2,357|
|fork|155.96567|160.72232|2,351|
|普通 Transformer|156.01600|160.86428|2,322|
|GRU|155.97507|160.73111|2,326|

单位 mrad。每种方法都按同一根 14121652 的实际执行反馈重算。理想 12,288 条与绝对时钟 3,072 条均有逐拍复算。后者使用 4 个并行进程，每进程最多 3 个 OpenMP 线程。绝对时钟计入预置、末包后迟到、后备与回退。时钟与理想两列使用的父数不同。

- 把近似训练改成真实反馈标签，理想主方法相对近似头 +0.03488 [−0.04857,0.11895]，普通内容 +0.03949，GRU −0.02044 mrad。GN4 与有限时窗两个非学习基线在新旧程序的理想组逐段完全一致，训练目标更准确仍未给出可靠增益。原分支标签的精度和模型学到的闭环决策质量需要分开说明。
- 新主方法理想减 GN4 为 −0.01305 [−0.14789,0.11611]，55 父好、60 父差。按实测时钟为 −0.37324 [−1.67163,0.61803]，14 父好、18 父差。后者相对普通 Transformer −0.14196 [−0.86821,0.58471]，相对 GRU −0.00879 [−0.63571,0.60415]。末包与读出 P99 合计 0.45306 ms。两批实测时段负载不同，不能把跨时段主解次数变化归因于更换标签。
- 下一项使用同拍时间可用层而非他法动作做条件交换，分离输入反馈与调度差；另按事后登记对照不同的初始化截止。

## 复算

先完成共享训练分片和近似主比较。各命令在同一仓库根执行。干净副本运行最后两项即可核对发布的模拟统计。训练需要 D54 同版本 CUDA 环境；CPU 生成及计时分进程，勿把只供 CPU 使用的设备掩码传入训练。

~~~bash
export OMP_MAX_ACTIVE_LEVELS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 AS_THREADS=1
for i in 0 1
do
  OMP_THREAD_LIMIT=3 python -Bu tools/p14_intervene.py train "$i" 2 3 &
done
wait
python -Bu tools/p14_refit.py train
OMP_THREAD_LIMIT=2 python -Bu tools/p14_refit.py export
export OMP_WAIT_POLICY=PASSIVE
for mode in ideal paced
do
  if [ "$mode" = ideal ]; then export OMP_THREAD_LIMIT=1; else export OMP_THREAD_LIMIT=3; fi
  for i in 0 1 2 3
  do
    python -Bu tools/p14_runner.py exact "$mode" "$i" 4 &
  done
  wait
done
python -B tools/p14_score.py exact --extract
python -B tools/p14_refit_score.py --extract
python -B tools/p14_score.py exact
python -B tools/p14_refit_score.py
~~~
