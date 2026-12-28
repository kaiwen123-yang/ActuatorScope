# D57 同预算闭环试验交接

> **2026-12-28 · AS-R39M8 后续记录。** 下文为交接当时的状态。M5 九图已签收，换库 1/3、主动 4/5，均未通过联合判据。请先读[核算与反例](menu_verdict.md)、[联合审查](joint_review.md)和[方案草案](next_design.md)。目前暂停开发及新实验。

AS-R39M7 · [两项预定判断](menu_trial.md) · [训练输入和复算](menu_run.md) · [时间口径](timeline.md) · [运行入口](../../tools/r39/menu_pipeline39.sh)

**更新。** 训练复核已于 00:43:03 成功退出。后续主判、实际时间与核对说明见 [交接截面](closeout.md)。以下保留原始调度截面。

## 已核与在跑

北京时间 2026 年 12 月 28 日。生成与前窗核验于 00:34:05 完成，动作教学侧 00:35:37，预报端 00:37:02，均包含队列复核。20,480 个新父的 [81 项生成](motionroots_graph.json)、[17 项教学](motionteach_graph.json)、[33 项预报](motionpred_graph.json)通过。四库只需实际运行 39 个不同后缀，教学组 [8,945,664 个真实仿真标签](motion_labels.json)。[预报锁](motion_predict.json)只含起点可见的五路模拟预报。

00:40:18 的截面，训练图已签收 4/8，剩余三组估价器和统一冻结。四个 tmux 会话按依赖接续。全部时间都是当时的估计，后续查看实际时间以退出记录为准。完成、失败或用户停止才结束，不受对话退出影响。先查 status，已有会话时无需再启动。

|会话|工作内容|完成条件|
|---|---|---|
|as39-menu-fit|7 种配置 × 3 种子，每份 8,192 步|末轮、恢复点、优化器与父顺序核验|
|as39-menu-controlled|首选锁、实际准备、后缀锁、真实执行|确认第一次冻结和第二次冻结独立通过，核对真实轨迹|
|as39-menu-score|按 8,192 个独立父评估|16 路控制、300 项同时区间与两类判定|
|as39-menu-report|在受控工作区生成可读结果和时间|复核 9 个图的签收与输出摘要，不启动下一项研究|

当前估计权重训练在 00:43 至 00:46 完成，后续执行及报告在 00:52 至 01:05 完成。依据是首四种配置约三分钟一组并发波次、前批七准备候选的实际耗时、每个阶段的分组数与内容回读。GPU 与文件系统负载、进程启动和末端汇总均会改变实际时间。若失败，退出码和失败位置会保留，不能据预计时间判定成功。

## 读取结果

从现有受控工作目录运行。脚本只读 status 不会更改实验。图结束和命令链退出可能相差数十秒。尚未形成的文件不会被当作零成绩。

```bash
source ../env.sh
bash tools/r39/menu_pipeline39.sh status
python -B tools/r39/timeline39.py --kind wrapper menu-fit menu-controlled menu-score menu-report
tail -n 12 "$RUN/r39/logs/menu-controlled.log"
tail -n 12 "$RUN/r39/logs/menu-score.log"
test ! -f "$RUN/r39/feedback/report/motion_finished.md" || cat "$RUN/r39/feedback/report/motion_finished.md"
```

- [决策程序](../../tools/r39/menu_decide39.py) 只使用各自的准备和回包，不把实际出现时间或未选真实动作暴露给策略。
- [计分程序](../../tools/r39/menu_score39.py) 先导第一次调用缺少动作库模块名，第二次写入记录时缺少来源函数。两次均在正式评分图启动前失败，改为明确引用并补全来源后，[256 个逐父比较](motion_score_pilot.json)最大差零。未改变任何已签收训练源、指标或判据。
- [汇总程序](../../tools/r39/menu_finish39.py) 只在最终签收后写出本地的 motion_finished.md、motion_finished.csv 与 motion_closed.json。其余主要表在同一目录的 motion_means.csv、motion_pairs.csv、motion_forecast.csv、motion_loads.csv、motion_opportunity.csv 与 motion_results.json。未完成时这些表不能作为本轮证据。
- 先检查 9 图签收，判断主库相对原同预算重训的 Q、D、H 三条，再看同库的主动五条。晚变、空载、错配另报。原有的公开时间线、输入、代码均已保留。后台不持有桌面 GitHub 连接器，不能把本地落盘误写成已推送。接续时按仓库约定先核验衍生表再更新同日记录和远端。

若运行被中断，确认四条命令链均不活动且输入和程序版本相同，使用 `bash tools/r39/menu_pipeline39.sh run` 从签收点恢复。已完成用同一脚本的 `verify`。源码或输入摘要改变时不要重写旧回执。接合后的额外 4,096 个历史只生成了输入，未自动开始另一个控制实验。
