# QX 与 QY 的复核和运行

AS-R39QY2 · 2026-12-31 · [研究总结](qy_summary.md) · [公开索引](qy_public.csv) · [签收表](qy_stages.csv)

## 公开检查

干净工作副本在仓库根目录执行 `python -B tools/r39/qy_audit.py`。仅用标准库，核查程序与汇总摘要、原始分母关系、分层计数、计时、误差恒等式与开发记录链接。不会从公开表还原完整物理轨迹。历史输入见 [OF 复算](of_runbook.md)、[KV 数据](kv_runbook.md)。本批公开汇总的源头是签收后的表格，权重、逐系统历史与恢复资料保留在受控环境。

## 已完成的 D57 目录

从原项目工作树读取既有环境，保持 CODEX_HOOK=0。先查状态与包装退出，再执行内容检查。不要从保持了签收的目录启动新计算。没有后台完成时限。50 ms 和 275 ms 只约束仿真控制。

```bash
source ../env.sh
export CODEX_HOOK=0
python -B tools/r39/qx_queue.py status
python -B tools/r39/qy_queue.py status
python -B tools/r39/qy_audit.py --private
```

最后一项还查各阶段输入、命令参数、依赖和完整输出摘要、训练分母、包装退出与四份队列退出。若恢复需要重新建立不同的路径，先查原回执中的绑定与环境。不要以清单或变更路径的运行取代原受控回执。

## 从已具备合法输入的新受控运行区复算

D57 保留原 Python 3.12、PyTorch、NumPy、MuJoCo、SciPy、g++、预先固定的几何与已授权训练输入，使用项目已有环境变量、受控 RUN 和工作树。先满足原依赖图与检查点，其中包括 KV、JX、OF 所需的签收材料。若从空环境开始，先按相应原批运行说明恢复或生成上游，只有公开仓库不能完整训练。使用不同的输出命名空间，代码改动后不得强行接续旧节点。

1. 在新受控目录先用 `python -B tools/r39/qx_queue.py start`，同时启用 `python -B tools/r39/qx_follow.py start`。前者组织候选、训练、交叉、闭环、取证与实钟，后者在早晚和探测的签收齐备且计时不再运行后做配对核算。先前实际运行中，初始几个图由同一 mx_tmux 分批启动，再用 continue 配合已存在的包装进入统一队列。不能把这次有回执的续接写成从空目录完整重放。
2. QX 和 qxjoin 通过后，在新的 QY 目录以 `python -B tools/r39/qy_queue.py start` 组织 qyfit、qymenu、qyarena、qyscore、qyfast。这里的新目录是同一 RUN 的新图目录，必须仍可读取前置 QX。原运行先单独启动生成、训练与控制，后续由 continue 接管。两类队列均禁止重复覆盖已有任务。
3. qyfast 已启动或已验证时，以 `python -B tools/r39/qy_extra.py start` 接续 qyfactor 和 qydecomp。qyfactor 复原原 QX 的合法准备，封存后读取原执行表。qydecomp 以相同六槽计算总误差分解。核对两图结束后单独运行 `bash tools/r39/mx_tmux.sh qygpu --workers 16 --gpus 1`，保持本项目不同时运行其他计算图。软件时钟随服务器负荷变化，不能用摘要相等作为不同时间重跑的性能预期。
4. qygpu 签收后以 `bash tools/r39/mx_tmux.sh qyrepeat --workers 20` 在不施加计时延迟的条件下校验同一批样本。只在首个模型与原始未来复现软件计时的选择，其余历史模型分别重新以各自可见报文选令。追加的 qygpu 和 qyrepeat 是独立 tmux 图，未列入 qy_queue 的原始五图。最终核对所有阶段用 `python -B tools/r39/qy_audit.py --private`。
5. 每个图用 `python -B tools/r39/mx_flow.py verify 图名` 核验。接续程序核对清单、退出及依赖。若图失败，保留其首轮输入、日志与异常，停止依赖分支，修正后另名登记。仅在同一未变更的图、确认无旧进程及冲突时讨论原图恢复。

## 已知差异

qxdelta 的早期交错顺序只用于复现错误。应引用 qxscore/correct 与 held。QX 的三套历史初始化和 QY 的三套预报网络初始化不可相乘为独立试验。qygpu 使用 QX coupled，QY 的显式命令修正只测离线，不把两项成绩拼接。程序与原研究边界见 [QX](qx_plan.md)、[QY](qy_plan.md)。
