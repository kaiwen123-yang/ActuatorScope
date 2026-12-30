# NR 计算、回执与恢复

AS-R39NR6 · [本轮判断](nr_summary.md) · [初始设计](nr_plan.md) · [12 月 30 日记录](../../logs/daily/2026-12-30.md) · [12 月 31 日记录](../../logs/daily/2026-12-31.md) · [图清单](nr_stages.csv) · [公开索引](nr_public_index.csv) · [计数](nr_totals.json)

实际目录有 23 个完整结束图、1361 个成功节点，两个历史失败图留下两个已签收的原始选择节点。共 1363 个有效回执。三项失败为一次风险表汇总轴不一致和两个旧案前缀批维错误。失败图的 33 个后续节点阻断，已由更正图按原对象和版本完整覆盖。下一次干净目录使用修复版跳过无有效输出的旧入口。

## 在公开仓库核对

仓库根目录使用 Python 3.11 或以上。检查代码、结果、交集关系、逐项错误归因、原始分母、文档链接和图表再生成。只读公开汇总不需要仿真环境。

```bash
python -B tools/r39/nr_registry.py
python -B tools/r39/nr_figure.py
python -B tools/r39/lh_registry.py
python -B tools/r39/kv_registry.py
```

## D57 原目录

先核实原环境、受控发布索引、工作树和 GitHub main。原目录以状态和签收检查为主，不重新启动已结束任务。原始轨迹、权重、硬件资料和私有中间输出都保存在原有受控路径。不能仅靠公开文件复原训练环境。

```bash
python -B tools/r39/nr_handoff.py status
python -B tools/r39/nr_handoff.py verify
python -B tools/r39/nr_registry.py --private
```

## 实际运行顺序

1. [旧例和反例](nr_cases.md)使用已签收的 LH 计划，先导检查位于各报告中。新 [nrdata](nr_model.md) 生成三个折。nrfit、nrgrade、nrcause 拟合、校准和检查。训练只用拟合父，校准只用校准父，标明追加分析。
2. nrtrial 生成两批候选和真实结果，与拟合可重叠进行。nrjoint 在独立预测节点只读合法特征，评分时原始风险表的轴顺序不一致，原两组选择完整保留。nrresult 仅更正汇总读取。nrtrade、nrerrors 和 nrceiling 单独检查 [判别](nr_trade.md) 与[实际可行性](nr_breakdown.md)。nrstress 对成功项加压。
3. nrconfirm 和 nrproof [另开两批复验](nr_confirm.md)。nrrevisit 原入口对整数类别加批维失败，两个前缀无有效输出，保留日志。nrvisit 经预检完成[后续 16 份未来](nr_revisit.md)。这是原病例的反事实诊断。
4. nrclock → nrfast → nrshared → nrsecond 依次进行[实钟、回退及候选重放](nr_clock.md)，两个不同菜单与不同组别分开。所有后台训练和评测按完成、失败或人工停止结束。275 ms 和 50 ms 是控制器的交接与反馈周期。

5. [逐轴校准](nr_axis.md)与[幅度检验](nr_cost.md) nrcost → nrunseen → nrtest → nrtail 单独运行。用 4050012 校准，在新 4050041、4050042 上评分，未写回已经评测的控制器。

## 复算同一协议

先准备 [LH 受控输入](lh_runbook.md)、无 NR 输出的新运行目录以及可核对的父回执。单图命令在相应报告。一体化的[后台队列](../../tools/r39/nr_handoff.py)从新环境执行下列入口。

```bash
python -B tools/r39/nr_handoff.py start
```

统一队列按 CPU 工作槽和 GPU 训练进程数限制并发，在启动依赖前检查退出码与输入摘要。既有工作区不重复派发。原 nrjoint 仅当两个选择节点已签收、仅汇总出现已知维度错误时才允许 nrresult 接续。其他失败保留现场。新副本直接用 nrvisit 替代无成功节点的 nrrevisit，不重复旧的类型错误。原历史目录的索引按实际存在的 25 个图核验。统一队列仅在原回执上查过 status 和 verify，未从空目录再次派发。顺序与并发负载不同会影响延迟，不以原始墙钟摘要作为其他主机的复算要求。
