# LH 复算、调度与公开证据

AS-R39LH4 · [本批判断](lh_summary.md) · [运行前计划](lh_plan.md) · [当日日志](../../logs/daily/2026-12-30.md) · [图和依赖](lh_stages.csv) · [文件摘要](lh_public_index.csv) · [总数](lh_totals.json)

## 在公开仓库里复核

使用 Python 3.11 或以上标准库，在仓库根目录执行。第一个入口核对程序、结果表、图、哈希、分母、交集关系、成对误差恒等式及相对链接。第二个从原表重新生成图后在内存中比对。先前的 KV、JX 和 DX 索引保持原样。

```bash
python -B tools/r39/lh_registry.py
python -B tools/r39/lh_figure.py
python -B tools/r39/kv_registry.py
python -B tools/r39/jx_registry.py
python -B tools/r39/dx_registry.py
```

## 在 D57 的原受控环境中

核对 RUN、CODE、基准提交、发布索引与线上 main。原目录只查状态、回执和完整输入，不从头重跑。复查全部公开映射时会核对具体程序、参数、父图摘要、各文件摘要和实际输出。上游实现、原始测量、模型权重和逐时刻轨迹只留在授权环境，本次不重复归档。

```bash
python -B tools/r39/lh_handoff.py status
python -B tools/r39/lh_handoff.py verify
python -B tools/r39/lh_registry.py --private
```

## 全新目录下的复现顺序

原始仿真环境、已有 NAD 的训练与开发文件、[KV 数据、模型及签收](kv_runbook.md)需要先准备好。仅凭公开汇总无法重新训练。前序失败的 KV 图按其原更正处理。新副本中逐图复现时，各报告均有单项步骤。

1. [四轴等网络数](lh_equal.md)独立进行。六轴 [lhpool 与两批训练](lh_model.md) 生成候选、拟合、保存预测后才汇总。原 KV 的输入校验在 LH 前已执行。
2. [lhscore、lhrisk](lh_risk.md) → [lhroc、lhrank 与 lhcovar](lh_rank.md)。lhcovar 只依赖已完成的 lhscore，不把后续结果写回先前模型。
3. [lhmulti 与 lhjudge](lh_move.md)分别生成和评分，不能从事后上限替在线策略选动作。lhgrid 用新父检查晚读与早改令，[lhconfirm](lh_confirm.md)再用两个新分母，lhchoice 与 lhstress 仅分析已固化的响应和动作。
4. [lhclock、lhdense 与 lhquiet](lh_clock.md)检查时钟和重放。最后一项等本批其他作业均结束后进行。三种独立用途的测试不能混成一个成功率。

也可以在已具备上述父图、尚无本批输出的受控环境运行下列入口。

```bash
python -B tools/r39/lh_handoff.py start
```

[统一队列](../../tools/r39/lh_handoff.py)使用独立 tmux 会话，按依赖、工作进程上限及可用槽启动。最多 25 个 CPU 工作槽与 4 个 GPU 训练进程，非显存填充任务。已有同名图时拒绝重复派发，异常保留现场，不能跳过校验。后台按完成、失败或用户停止退出，不给训练设置完成时间。275 ms 和 50 ms 只控制候选是否还可用及当前命令是否逾时。

本批逐步运行原 mx_tmux 与 dx_after，并对新增检验登记新图名。事后整合的统一队列在现有记录上核对 status 和 verify，没有另起空目录重复运行整批。顺序及共享负载不同会影响用时，原时间记录不构成其他设备保证。
