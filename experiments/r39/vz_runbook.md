# V 轮复算与原始结果核验

AS-R39VZ1 · [研究报告](vz_summary.md) · [原 Y 轮环境和上游](yz_runbook.md) · [本日记录](../../logs/daily/2027-01-01.md)

## 从公开提交复核

在仓库根目录使用 Python 3.11 或以上，不使用优化模式。以下步骤只需标准库。

```bash
python -B tools/r39/vz_replay.py plan
python -B tools/r39/vz_check.py
```

[索引](vz_index.csv)覆盖本批代码、说明、图及数据，统一 LF。三个清单不把自身纳入摘要。检查脚本按原始父表复算各组的样本量、配对恢复与失去、检验原始 p 值、重复测量统计、时钟接收与下层失期、单轴净改善和主要量纲关系。配对检验以独立系统为单位。重抽区间与原始时钟取自已签收的表，公开命令不重演私有轨迹。图由 `python -B tools/r39/vz_plot.py control preview` 或 `timing preview` 从表格重绘，输出 PNG 的 Base64，另需 Matplotlib、NumPy 和既有绘图程序。`write` 仅用于无同名目标的新位置。

## 核对 D57 原始受控记录

仅限有原始工作区域的 D57。保留原数据、权重、失败日志、环境和各节点摘要。下列为只读操作。

```bash
source ../env.sh
export CODEX_HOOK=0
export PYTHONPATH="$RUN/mj:$CODE:$CODE/tools:$CODE/tools/r36:$CODE/tools/r39"
python -B tools/r39/vz_check.py --private
```

[原图](vz_graphs.csv)含 32 个完整计算图、1,691 个已核验节点，汇总 3,787 个输出文件。验证输入、命令、节点依赖、退出状态与文件长度及摘要。公开的结果 CSV 与 JSON 都要求匹配受控输出，排除了错误的原上界表。[原队列](vz_queues.csv)有 25 条成功队列，与干净复算的分组不同。它们是项目内部的完整性记录，不是第三方签名。

## 在具备受控输入的新区域复算

先准备 [Z](zz_runbook.md)、[W](wz_runbook.md)、[Y](yz_runbook.md) 的上游和编译环境。运行需原项目的 MuJoCo、CUDA、PyTorch、SciPy、NumPy、编译器与 tmux，保留原先的数据许可。确认新区域的 RUN、CODE 与上层 env.sh 一致，不得指向已签收的运行目录。下面的入口会拒绝任何同名旧图。前一组成功才会放行后一组，单组最多 25 核和四路 GPU 工作进程。三个时钟实验分别单独运行，不对后台计算设到点停止。

```bash
source ../env.sh
export CODEX_HOOK=0
export PYTHONPATH="$RUN/mj:$CODE:$CODE/tools:$CODE/tools/r36:$CODE/tools/r39"
python -B tools/r39/vz_replay.py start
```

使用 `tmux ls` 和 `python -B tools/r39/vc_queue.py status cleanv00` 检查，编号 cleanv00 到 cleanv14。全部队列结束后执行 `python -B tools/r39/vz_replay.py verify`。新运行应依据各自签收的节点读取结果。时钟、并行调度和模型训练不要求逐字节相同。此次实际在原区域逐批完成任务，验证了新编排的依赖顺序，未在全新区域把所有训练再跑一遍。

## 更正、停用与保留

- `vmbound` 的原汇总把装置设置轴当成系统轴。其受控分块用 `vmcorrect` 重算，公开只用更正表。干净链仍先生成这些分块。见[信息边界](va_results.md)。
- `vpbridge` 第二个索引核对失败，141 个失败、3 个未触发断言、1 个汇总受阻。该图和 `vcqueue_usecurve` 整条退出记录只用于追溯，未算入成功图数。更正图 `vppair` 完整重算 144 个系统。严禁把旧图 3 个分块拼回成绩。见[迁移诊断](vp_results.md)。
- 早期配置检查中，临时输出路径缺失、读取运行中未签收节点和计时表沿用旧列名均已在相关日志注明。未据预检声称控制改善。
- 训练 432 父的条件状态网络与交叉拟合的动作风险读出是两组模型。三套独立六轴开发面板和单轴面板分开。个案、同一轨迹的再次评分和早晚反馈交叉不增加独立装置数。
