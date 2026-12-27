# D57 成绩与时间查询

AS-R39H7 · [只读工具](../../tools/r39/timeline39.py) · [跨日与故障用例](../../tools/r39/test_timeline39.py) · [完整性审计](jobs.md)

时间统一用北京时间，UTC+8。2026 年 12 月 28 日 05:00 是本次对话的结束时刻。D57 的研究进程不按这个时刻停止。后台不依赖聊天持续监视。任务按既定依赖推进，运行只以完成、失败或用户停止为终态。下面的查询不会启动训练、修改文件或安装定时器。

在已有受控工作目录加载同一份环境后，优先查看尚未签收的任务、最新结果和指定日期的**实际**完成时间。

```bash
source ../env.sh
python -B tools/r39/timeline39.py --open
python -B tools/r39/timeline39.py --kind wrapper --last 15
python -B tools/r39/timeline39.py --kind graph --day 2026-12-28
python -B tools/r39/timeline39.py --kind graph --day 2026-12-29
python -B tools/r39/timeline39.py --kind graph --day 2026-12-30
python -B tools/r39/timeline39.py --kind wrapper phase-resume risk-held elastic-decisions elastic-score
python -B tools/r39/timeline39.py --kind graph --format csv
```

- graph 为受控计算图。complete 按最后一个已签收作业的结束时间，读取时检查任务定义和每张收据摘要。失败图按终态报告时间列出。superseded 表示原失败已另起图，必须另看接替图是否成功。review 表示记录不一致，不能报告为已完成。
- wrapper 为本轮在 tmux 发起的整条命令链。完成时间来自退出码记录时间，包括后续检查，通常晚于图内最后一个作业。例如本轮 riskexecution 在 00:13:52 结束，risk-held 包含计分和核验，到 00:14:18 才正常退出。排队中的包装命令仍可能在等待依赖，不能算作已经开训。后续其他人手工启动的命令若不写本轮格式的退出记录，以 graph 项为准。
- 在运行的图单列 estimate_BJT。只在已有三个以上作业且最近有进展时作当前图的吞吐外推。显存竞争、下游阶段、末尾汇总或作业时长差异都可能使它偏离，不纳入实际完成时间。未出现的后续图不会被误报为零耗时。
- 直接读全量产物并比对文件内容需另跑 `python -B tools/r39/audit_queue39.py --strict --contents --json`。退出码 0 为全签收，2 为需要查错，3 为仍未完成。查看进展优先用上面的轻量查询，避免与训练争读大量数据。

北京时间 00:21 的开发检查读取 143 张图和 282 份包装命令。143 张包括 139 张完成、3 张已有接替、1 张运行中。这是当时的查询验收快照。跨日、未完、成功、失败、篡改检测、缺失阶段和耗时外推均以隔离的临时样本检验。

```bash
python -B tools/r39/test_timeline39.py --scratch "$RUN/r39/audit"
```
