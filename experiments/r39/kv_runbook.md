# KV 复算与交接

AS-R39KV4 · [本批判断](kv_summary.md) · [阶段清单](kv_stages.csv) · [公开文件索引](kv_public_index.csv) · [数量](kv_totals.json) · [当日日志](../../logs/daily/2026-12-30.md)

## 只用公开仓库复核

在仓库根目录使用 Python 3.11 或以上，无需 GPU。第一项核对本批公开程序、汇总表、校验摘要、记录等权复算、候选与选择器对应、通过次数与文档链接。第二项从 CSV 重建两张图，在内存中比对。后两项为 JX、DX 之前的公开索引。原始测量、上游实现、内部模型权重、仿真轨迹不在本次提交范围内。

```bash
python -B tools/r39/kv_registry.py
python -B tools/r39/kv_figure.py
python -B tools/r39/jx_registry.py
python -B tools/r39/dx_registry.py
```

## D57 已有计算

先核实环境和受控工作树，原目录只看状态和签收。程序需要 RUN、CODE、原输入和各阶段清单。每个图有独立 tmux 包装日志、退出码、状态、节点输出和依赖摘要。不要拿外层命令返回替代各节点和输出复核。

```bash
python -B tools/r39/kv_handoff.py status
python -B tools/r39/kv_handoff.py verify
python -B tools/r39/kv_registry.py --private
```

19 个图中 15 个完整结束，518 个节点。另四图保留了 288 个成功节点、四次失败和一个阻断。有效汇总按独立名字重新签收。所有签收节点共 806 个，不能按此数字评价算法。前批 JX 907 个节点不重复计入。

|曾失败的阶段|保留的结果|恢复入口|
|---|---|---|
|kvcauses|72 个生成或执行节点，原汇总用错屏蔽时的候选库|kvpaired 按零增益补齐候选|
|kvpaired|71 个补充节点，父 5 的 strict 选择随积分密度切换|kvpairfix 只重算该父，保留两种判断|
|kvpairfix|主分支数据仍在原图，修补摘要时没找到旧节点名|kvcounter 用旧节点回执直接读回|
|kvmatch|144 个节点，最后少导入 t 分布函数|kvmatched 复算统计，kvrepeat 查交集|

## 在新的受控运行目录重新生成

先完成 [JX 依赖](jx_runbook.md)和原有受控数据校验。须使用独立 KV 输出目录，相关父清单路径可读。下列为**复现本版冻结实验**的入口，不能拿来启动下一批新研究。单图命令和判定分别见[状态](kv_observer.md)、[局部历史](kv_local.md)、[融合](kv_blend.md)、[窗口](kv_bound.md)、[预演](kv_preview.md)、[闭环](kv_control.md)、[复验](kv_matched.md)、[实钟](kv_clock.md)和[诊断](kv_next.md)。

```bash
python -B tools/r39/kv_handoff.py start
```

本次实际分批使用 mx_tmux、dx_after 自动衔接，发生未预期错误时单独诊断并生成后继。事后整理的[统一队列](../../tools/r39/kv_handoff.py)把这些依赖串起，累计资源上限 25 个 CPU 工作槽与 4 个 GPU 训练槽。仅接受表中精确对应的失败节点、分母、错误和可读取回执，再按已有更正继续。其他异常不自动重试。清单文件与原签收须配套，若在其他机器上出现不同结果，应重新检查分歧。当前 D57 已验证 status 与 verify，未再次从空目录启动整批。无定时终止，退出即记队列状态。不要删除用于复算的唯一证据，也不必重复归档。
