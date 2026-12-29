# DX 复算、签收与后续接手

[研究结论](dx_summary.md) · [三个问题与实测边界](dx_research.md) · [阶段回执](dx_stages.csv) · [公开文件索引](dx_public_index.csv) · [合计](dx_totals.json) · [证据图](dx_evidence.md)

## 先分清要验证的内容

- 公开仓库给出代码、汇总、早期版本指针和复算条件。表里的程序通过率表示执行和签收情况，不代表控制合格率。
- D57 的受控目录保留原始、逐帧、训练、重放和失败诊断所需输入或中间状态。公开核对不创建训练任务、不下载原件、不读取设备。未提供的受控材料不能从公开统计表还原。
- 回执对应这次 DX 版本。完整复核时按本次提交树取文件。新实验另起标识和索引，不把后来文件增量混入本次复算，也不要在同名目录覆盖旧记录。

## 公开核查

以完整工作树根目录为起点，运行本批使用的 Python 3.12。下列命令只需标准库，读已有文件。

```bash
python -B tools/r39/dx_registry.py
python -B tools/r39/dx_crosscheck.py
python -B tools/r39/dx_figure.py --check
python -B tools/r39/mx_public.py
```

[索引工具](../../tools/r39/dx_registry.py)检查文件集合、大小、SHA-256、程序语法、表格宽度、数值完整性和 DX 文档相对链接。阶段表记录每个图的计划、已签收、失败、依赖阻断、入口来源、直接引用的 DX 输入阶段与两类摘要。摘要取排序后的相对路径和对应哈希。输出清单还包含节点、文件名和长度。汇总文件的来源列为与受控输出字节完全相同的图、节点与文件，可能有多个相同来源。图只从已公开表重建。索引文件自身由 Git 版本固定。

[表间核对](../../tools/r39/dx_crosscheck.py)独立计算 DX68、70、71 的 1836 个已报告配对均值差与区间中心，检查 DX59 至 78 中列明的 13 张控制表、已发前缀单调性和机会计数。它没有从汇总均值反推出个体方差。DX81、DX82 的计数和上下界由索引程序另行核查。控制分支与轨迹还原按各自任务代码和回执核对。

## D57 只查状态

先核对当前受控 RUN 及其原有环境脚本。该工作区可能只展开了部分对象，用 RUN 的 base 和 tree 核对正常发布版本，不依据未展开文件推断丢失。先保留现有本地工作与同机其他项目。

```bash
source "$RUN/env.sh"
cd "$CODE"
export PYTHONPATH="$RUN/mj:$CODE:$CODE/tools:$CODE/tools/r36:$CODE/tools/r39"
python -B tools/r39/dx_registry.py --status
tmux list-sessions
```

状态查询同时列出 DX 运行、接续中的 tmux 和待查异常。某一环节启动后，要同时核验原始包装退出状态、图内依赖与各节点产物。所有图关闭后再做整批受控核验。

```bash
python -B tools/r39/dx_registry.py --private
```

它会读取几十 GB 的受控文件。逐节点复算原文件哈希、大小、入口、命令参数、上游回执以及成功返回码，再把所得归档表与公开版本核对。共享数据块的逻辑长度仍按每个文件独立累计。它不表示物理磁盘占用。核验不会重启作业。建立本次快照所用的一次性生成选项仅在所有图关闭且索引不存在时才会写入文件。

## 从已有受控输入复算

本批验证环境为 Python 3.12.3、NumPy 2.3.2、SciPy 1.18.1、PyTorch 2.8.0+cu128、MuJoCo 3.3.0 和 g++ 11.4.0。使用原有虚拟环境、几何、开发测量、固化时序及项目缓存。另见 [MX 原始输入和运行说明](mx_runbook.md) 与 [DX 初始问题](dx_plan.md)。无真实测量权限时不能复算对应记录。涉及投影、条件响应与数值积分的结果不能靠填零、对齐未来帧或更换单位补齐。

|阶段|按用途选择入口|
|---|---|
|已有数据及历史|[早期版本及分母](history.md)、[原始数据的用途](real_evidence.md)、[完整机械臂条件预报](wholearm_results.md)、[上一批](mx_summary.md)|
|驱动发现与状态恢复|[原对照复演](dx_why.md) → [生成](dx_data.md) → [预报](dx_prediction.md) → [时限](dx_clock.md)、[整形](dx_shaperesults.md)、[换参考](dx_shift.md)|
|单轴与负载尺度、牵引|[尺度边界](dx_units.md)、[预警](dx_tether.md) → [动作权限](dx_authority.md)、[调姿](dx_reach.md)|
|接触与压力控制|[估力](dx_touch.md) → [反馈](dx_touch_control.md) → [约束计划](dx_press.md) → [动作预报](dx_lawresult.md) → [控制代价](dx_lawcontrol.md)|
|未知机电驱动|[辨识与反馈](dx_servo_test.md)、[失配](dx_balance_transfer.md) → [联合状态](dx_duonet_plan.md) → [分叉](dx_duo_results.md)、[排序](dx_cross.md) → [记忆](dx_memory_test.md)、[时变](dx_waves_result.md)|
|更新与执行|[三因素](dx_joint_results.md)、[主动机会](dx_probe_bound.md)、[增益](dx_phase_cal.md) → [反馈](dx_phase_test.md) → [快速时钟](dx_rate.md)、[方向与材料](dx_direction.md)|
|接触参数和虚拟未来|[多情景](dx_hnoise.md)、[信息分解](dx_hparts.md) → [位置曲线](dx_surface_read.md) → [执行](dx_surfplan.md) → [提前规划](dx_advance.md) → [时钟修订](dx_issue.md)|
|分开的状态与作用|[八条件](dx_octet_plan.md) → [核验](dx_octet.md) → [读出](dx_separate.md) → [配平](dx_head.md) → [真实仿真反馈及导数](dx_bstream.md)|
|当期联合控制|[机制与动作](dx_jointmodel.md) → [新增证据](dx_banktest.md) → [实际节拍](dx_bank_clock.md)、[历史下界](dx_prefixbarrier.md) → [强反馈](dx_replan.md) → [方向](dx_directional.md) → [噪声迁移](dx_multinoise.md)|

以上是阅读顺序。每个图的确切上游、抽样根与入口由对应文档和 `mx_dx*.py` 的 `plan()` 决定。跨图并行由 [mx_tmux.sh](../../tools/r39/mx_tmux.sh) 启动有限任务，[dx_after.py](../../tools/r39/dx_after.py) 只在列明的全部前图成功并通过复核后接续，[dx_link.sh](../../tools/r39/dx_link.sh) 可从已核对的单个版本接续。任选一个入口，不同时提交同名图。计时实验串行交错运行。控制周期和过期拒绝属于实验语义，后台则由完成、失败或用户停止决定，无定时杀进程和循环重投。

## 七次旧失败怎样解释

|原始图|已有结果|原因和接续|
|---|---:|---|
|dxguard|0|导出没有正确关闭被屏蔽的分支，校验阻断执行。用 [dxguard2](dx_clock.md)。旧图留有一份已知源版本差异。|
|dxshapefit|12|旧汇总字段不对。已有模型用 [dxshapeaudit 和 dxrecheck](dx_shaperesults.md) 核验，从干净输入走 dxnewfit。|
|dxbalscore|15|跨轴高级索引顺序不符，改用 [dxbalfix](dx_balance_transfer.md)。|
|dxwavescore|18|线性布局错误，379 列与 595 列不符。[dxwavecheck](dx_waves_result.md)重做评分。|
|dxhcontrol|48|统计汇总缺少导入。已有轨迹复核后用 [dxhfixed](dx_delayed_control.md)，新环境由修订入口生成。|
|dxsurfcpu|0|查找权重符号缺失，使用 [dxsurfacecpu](dx_surface_read.md)。|
|dxissueclock|19|计时结束后旧汇总漏掉计价符号。由 [dxissuegrade](dx_issue.md)核对旧依赖和文件后重新汇总。没有重新抽取时延。|

旧图中的已签收节点不重复算作新独立样本。失败包装与被阻断的旧等待记录保留，不能仅凭错误字符串重发整批。脚本发生改动或出现未匹配输出时，先查明版本和依赖。需要重新验证历史表时使用对应发布的版本。

[存储处置](dx_storage.md)保留了 105 对已验证相同的预测文件及独立路径，在受控文件系统共享重复区段。没有为本次核对另存整份历史。不要清理复算需要的唯一数据、权重、签收、未发布证据和其他项目。
