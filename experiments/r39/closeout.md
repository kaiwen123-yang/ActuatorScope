# R39 研究自审与后台交接的核对边界

> **2026-12-28 · AS-R39M8 后续记录。** 下文为交接当时的状态。M5 九图已签收，换库 1/3、主动 4/5，均未通过联合判据。请先读[核算与反例](menu_verdict.md)、[联合审查](joint_review.md)和[方案草案](next_design.md)。目前暂停开发及新实验。

AS-R39H8 · [研究结论与下一步](research_review.md) · [运行状态](menu_handoff.md) · [原始事件索引](events.csv) · [分阶段证据](history.md) · [12 月 27 日](../../logs/daily/2026-12-27.md) · [12 月 28 日](../../logs/daily/2026-12-28.md)

## 已核对的范围

- 在 [ec7872c](https://github.com/kaiwen123-yang/ActuatorScope/commit/ec7872cbddde2746d49765a78483053dd493ce0c) 的固定截面，7 个公开分支、4 个标签拓扑去重合计 908 次提交，主线可达 901，主线 5,792 条路径。重新遍历 16,784 个 Git 对象，其中 9,634 个文件内容对象共 583,515,300 字节。R39 最初至 M6 共 173 条事件检查了提交链、标题、相应日期日志、各接续入口。见 [版本核对](reading_update.json)。之后的 M7 和本次记录单独核验，不预填到这个分母。
- 四次已发布 Release 共 7 个附件，193,267,470 字节。[最早的清单与真实可恢复性](storage.md)和[公开分支复查](public.md)区分模拟数组、汇总、权重与索引。历史对象与附件的字节核验不等于重新执行所有历史实验。没有把未发布、私人或正式未开放的数据计入公开材料，也未上传会话内容。
- 原 R38 另有 [987 个有效任务、5,643 件产物](receipt.json)。R39 在北京时间 00:39 启动一次独立读取，00:42:16 完成。[当时已结束的 147 张有效图](completed_graphs.json)共 4,783 项、19,684 件输出、172,968,360,942 字节。核对 6,262 条依赖、9,030 次跨图输入对应及注册内容，未见不一致。单列 3 张已被替代的失败图和 18 条任务失败尝试，包装命令另有非零退出记录。未把运行中或随后建立的图放进这个完成数。
- [冗余文件处理](storage_follow.md) 两轮逐项核销共 35 份重复导出。两批历史物理分配共享约 4.636 GiB。保留身份、数据、可独立写入性、失败证据、权重、复算与续点。没有重复打包，也未清除运行进程。

## 本次停在什么地方

**北京时间 12 月 28 日 00:43:03 已完成 M5 训练及复核。** [7 种配置、21 份末轮](motion_values.json) 与[训练轨迹](motion_training.csv)合计 172,032 次优化更新。[训练图 8/8](motionlearn_graph.json) 在上一节 147 张计算图的检查时间之后结束。[控制先导](motion_choice_pilot.json) 通过后进入首次决策。D57 的后续命令按同一批 8,192 个独立检查父执行。训练完成与策略通过分别记录。

按当时实测速度，闭环执行、核验、300 项配对与本地报告预计在北京时间 **00:52 至 01:05** 完成。估计适用于机器负载延续且阶段顺利通过时。服务器没有设置到时停止。聊天按最新指示在交接完成后结束。最终的动作选择、风险判定、统计结果及执行完成时间必须以 [后台交接](menu_handoff.md) 的实际文件为准。此处没有预填结果，未另起接合后滚动试验。

在受控 D57 工作目录查看

```bash
source ../env.sh
bash tools/r39/menu_pipeline39.sh status
python -B tools/r39/timeline39.py --kind wrapper menu-fit menu-controlled menu-score menu-report
test ! -s "$RUN/r39/feedback/report/motion_closed.json" || cat "$RUN/r39/feedback/report/motion_closed.json"
```

终态为成功时，motion_finished.md 与 motion_finished.csv 提供两项主判和各阶段时间。后台不接触 GitHub 认证或自动发出消息，落盘结果与已公开材料分开。若上一阶段失败，应先检查对应日志和输入版本。正式外检、硬件操作和投稿未启动。
