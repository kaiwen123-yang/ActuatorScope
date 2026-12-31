# 从公开表复核，到 D57 受控复算

AS-R39ZZ1 · 2026-12-31 · [六路结论](zz_summary.md) · [前置 QX/QY](qy_runbook.md) · [前置 OF](of_runbook.md)

## 从干净的本版仓库开始

工作树根目录、标准库 Python 3.11 以上。默认只读，不会发令、训练、发布或开封正式外检。

```bash
python -B tools/r39/zz_audit.py
python -B tools/r39/zz_headroom.py
python -B tools/r39/zz_counts.py
python -B tools/r39/zz_replay.py plan
```

[复核脚本](../../tools/r39/zz_audit.py)逐项检查[程序和报告索引](zz_index.csv)、公开表读取、误差能量恒等式、交叉实验、配对分组、时钟、多未来、计数与链接。校验时把文本 CRLF 统一为 LF。五张清单不纳入自身散列。控制类主要汇总另核已见及未见族、各开发根之和。公开表足以复核报告间的一致性，无法从中反求全部控制历史。

- [阶段回执](zz_receipts.csv)包含失败和后续被替代的历史。signed 是有内容回执的节点数，其中有数据准备、训练和汇总，不能当作试验的系统数。
- [模型账目](zz_training.csv)按每次拟合或先导单列，步数来自实际结果。[队列退出](zz_queues.csv)保留非零退出。每个图自己的包装与上层队列分别检查。
- [执行计数](zz_volume.csv)只汇总有明确实际执行字段且来源互不重复的条目。相同轨迹的复查、预演和软件时钟等未另行加到总数。如一份评估含多个动作、未来、模拟精度或历史网络，实际仿真调用数自然大于独立父数。[计数程序](../../tools/r39/zz_counts.py)给出表源和字段。

## 在原 D57 目录核验

在已有受控工作树调用原环境。不要从原目录启动任何已结束的图。

```bash
source ../env.sh
export CODEX_HOOK=0
export PYTHONPATH="$RUN/mj:$CODE:$CODE/tools:$CODE/tools/r36:$CODE/tools/r39"
python -B tools/r39/zz_audit.py --private
python -B tools/r39/mx_flow.py verify zjfuture
python -B tools/r39/mx_flow.py verify zjrisk
```

私有核验读取输入摘要、任务脚本与参数、依赖、退出、日志、失败原因、完整文件散列和公开 CSV/JSON 对应的已核内容。`--completed` 用于运行过程中，仅核已结束部分，不能代替最终检查。`--freeze` 仅用于原始研究在清单均不存在、全部核验无误后的首次登记。原版清单受已知失败状态与输入路径约束，不应用新的运行替换。回执使用内容散列，无法对抗同时改写回执和内容的攻击。

## 从独立受控运行区按依赖重算

D57 这次环境为 Python 3.12.3、PyTorch 2.8.0+cu128、NumPy 2.3.2、SciPy 1.18.1、MuJoCo 3.3.0、g++、tmux。先按 [KV](kv_runbook.md)、[JX](jx_runbook.md)、[OF](of_runbook.md)、[QY](qy_runbook.md)等原批恢复上游。需要已获准的模型、几何、历史、已签回执及对应版本的工作树。只有公开副本时停在公开验证。权重、运行环境和逐步轨迹均保留在受控区。

1. 确认独立 RUN 的 env.sh、CODE、工作树和前置回执相互一致。原有图目录只读。先查 `python -B tools/r39/zz_replay.py plan`，核对 [91 图的 38 组顺序](../../tools/r39/zz_replay.py)，与本次有失败和补算的真实历史分开。
2. 仅对已备好输入、尚无本批输出的独立 D57 运行区，执行上节三行环境设置，再用 `python -B tools/r39/zz_replay.py start`。按图内依赖、[上层队列](../../tools/r39/zk_pool.py)和组间退出自动推进。tmux 主会话为 `as39-fresh-series`，入口记录在 `$RUN/r39/abcnext/zzfresh`。不允许覆盖既有图。CPU 配额上限 25 核，CUDA 训练至多 4 个并发槽，仍须服从资源准入。软件计时阶段单独运行。实验没有后台终止时间。50 ms 控制周期、指令交付窗口仅限仿真内。
3. 用 `python -B tools/r39/mx_flow.py status 图名` 与 `verify 图名` 逐图核对。异常停止依赖链，保留输入和退出信息。重新训练、时钟抖动和按候选结果选择的复诊对象均可能使后续检查报告差异。需按新的受控版本另记，不能硬改原检查使其通过。启动程序不对新结果做 GitHub 发布或数据清理。

已核对新入口的计划顺序及两处改动。利用原回执重算 zkcone2 的汇总，两份原始汇总文件内容相同。zpdata 里原先超限的 10 个动作按新入口生成后，与纠错回执的对应数组最大差为零。**未从空白运行区再训练并完整执行一次 91 图。** 本次结果来自实际运行的分批 tmux 和补算。

## 失败与更正

|历史图|保留的原始情况|应读的版本|
|---|---|---|
|zkcone|缺少 sys 导入，72 个失败、73 个阻塞|zkcone2 的 144 个内容回执|
|zkcone2|汇总缺少 json 导入，最后一项失败|zkconesum 读取原 144 项补算，新入口直接修复导入|
|zlgrade|张量轴索引错误，6 项有回执、1 项失败|完全改用 zlgrade2|
|zpdata|1.55 倍压力测试动作越过 5 mrad 限制，362 项有回执、6 个批次失败、1 个阻塞|zpseal 补建 6 对计划与执行并合并。新入口在预演与执行前缩放，重新算预测与可行性|
|zqjac|NumPy 整数无法写入 JSON，1 项失败|zqjac2|
|zsdiag|运行完成，但峰时刻把物理子步与帧混用|改用 zsalign。原统计不纳入公开结果|

上层 zkchain_forecast、zkchain_zpmotion、zkchain_zpforecast 保持非零退出。新入口不重复制造四个已被替代的图，不让已知错误冒充成功，也不删除失败回执。各批日志见 [当日记录](../../logs/daily/2026-12-31.md)。
