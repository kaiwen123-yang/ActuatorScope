# OF 开发仿真复核与自动衔接

[登记](of_plan.md) · [当日日志](../../logs/daily/2026-12-31.md) · [NR 输入及前置版本](nr_runbook.md) · [公开材料索引](of_public_index.csv) · [图与回执](of_stages.csv) · [签收计数](of_totals.json)

## 公开核对

在干净 Git 工作副本根目录运行以下命令。Python 标准库即可校验程序与表格摘要、训练次数、合计分母、可行集合关系、图表再生成及文档链接。不能用公开汇总还原隐藏仿真对象和逐毫秒历史。

```bash
python -B tools/r39/of_registry.py
python -B tools/r39/of_figure.py
```

## D57 受控复核

以 NR6 的 3bab729f 为前置输入，在原受控环境加载 env.sh，保持 CODEX_HOOK=0，工作目录为 CODE，保留 NR 及上游输入回执。仿真环境、模型权重、逐时刻记录与运行清单留在受控目录。

```bash
python -B tools/r39/nr_registry.py --private
python -B tools/r39/of_handoff.py status
python -B tools/r39/of_handoff.py verify
python -B tools/r39/of_registry.py --private
```

统一入口 of_handoff.py 的 start 只适用于前置回执齐备、尚未创建任何 OF 图的新运行目录。该命令启动 tmux，基于成功回执和退出码自动衔接，合计最多 25 个 CPU 工位与 4 个 GPU 训练进程，无结束时刻。若已有图，使用 status 与 verify，不在原目录重新启动。新入口经状态与验证命令检查，原运行实际分别通过 mx_tmux.sh 与 dx_after.py 接续。实钟测试有控制周期和计划可用窗口，不是训练或作业的时限。

1. ofcases、ofdata 并行。offit → ofrisk → ofgrade。读入 4050011 训练、4050012 校准，新 4060011/12 计分。
2. ofbranch → oftrain → ofcompare → ofjudge。检查 4060021/22。ofworld 是失败前身，84 个输入索引错误，汇总被阻断。新执行不重放故障。旧阶段 offset 无关。
3. oftrain 后另走 ofmenu → ofpick → ofcontrol → ofsummary → ofwitness。ofpick 同时等 ofcompare。4060031/32 各 72 父。
4. ofhold 与 ofrouter 分开，ofroute → ofrep。4060041/42 只检验封存操作点和新增幅度预测，旧病例单列。
5. ofclock → ofquarter → ofspeed → oftransfer。4060051/52 做独立比例复验，时钟与迁移分析用原 4060031/32。迁移分析是已见执行记录的回看。
6. ofadapt → ofswap → ofhit 在两组旧控制系统上交叉训练修正。第 48 父的 66 至 97 号未来用已冻结的选择，不重新挑命令。
7. 公开导出只复制签收图的聚合 CSV 与 JSON。对照 of_public_index.csv 的 origin 字段查每个文件的图、节点和文件名。of_registry.py --freeze 只在首次建清单时使用。历史摘要不可覆盖。另起复现实验比较各项结果与容差，时钟、时间戳和机器负载会变化，不要求重现旧机器的文件哈希。

用原图的只读 verify 确认各成功回执。脚本 ofworld 仅留作失败证据。公开核对不需要 API、D57 路径或原始轨迹。

三个创新点的范围见 [ABC](../r36/abc3_joint.md)。无真机、正式外检和新采集。
