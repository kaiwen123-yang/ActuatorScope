# W 系列复算与失败记录

AS-R39WZ1 · 2027-01-01 · [研究结果](wz_summary.md) · [Z 的上游](zz_runbook.md) · [每日记录之一](../../logs/daily/2026-12-31.md) · [每日记录之二](../../logs/daily/2027-01-01.md)

## 从公开仓库核验

在该版本的工作树根目录，用 Python 3.11 以上，不带优化选项。前两项为前置检查，后两项只需标准库读取本批的代码、摘要、依赖顺序和核验清单。不会发出任何设备指令。

```bash
python -B tools/r39/zz_audit.py
python -B tools/r39/zz_counts.py
python -B tools/r39/wz_check.py
python -B tools/r39/wz_replay.py plan
```

- [公开文件清单](wz_index.csv)对文本换行统一为 LF，再核对字节长度和 SHA-256。四张核验表不纳入自己的散列。[核验程序](../../tools/r39/wz_check.py)还查 Markdown 相对链接、脚本可编译性、表头、分母、不同根与族的加总、成对控制投影、误差恒等式、换后缀、时序和控制总数。只用于检测不一致，不宣称远程签名或防篡改。
- [真实阶段](wz_stages.csv)列出各图的输入、完成和失败回执摘要、计时与输出计数。[训练阶段](wz_training.csv)从每次训练回执及曲线核对步数。[上层队列](wz_queues.csv)按启动计划和退出状态核对。汇总、数据提取、原分数校验和训练是不同工作，不能把图或节点数量当成独立样本量。
- 两张 SVG 的数据源在本仓库。可用 [wz_effects.py](../../tools/r39/wz_effects.py) 与 [wz_figure.py](../../tools/r39/wz_figure.py) 检查从表到图的绘制。需要 Matplotlib。无参数时输出 PNG 预览的 Base64，`write` 仅在目标 SVG 尚不存在时创建。

## 核对原 D57 的受控结果

在原受控目录运行，只读已落盘内容。计划和日志在 `$RUN/r39/abcnext` 下，和权重、依赖环境及详细轨迹一起保留。不得将整套运行目录提交到公开仓库。

```bash
source ../env.sh
export CODEX_HOOK=0
export PYTHONPATH="$RUN/mj:$CODE:$CODE/tools:$CODE/tools/r36:$CODE/tools/r39"
python -B tools/r39/zz_audit.py --private
python -B tools/r39/wz_check.py --private
python -B tools/r39/wa_pool.py verify matchedpanels
python -B tools/r39/wa_pool.py verify fastclock
```

除上面 4 张表，还会遍历图描述、每个节点的实际命令、输入内容、依赖回执、返回状态与输出文件的实际散列。已公开的 CSV 与 JSON 须逐项能在受控成功节点中找到相同内容。失败原件保留。原始测量、未授权第三方资产、机器环境和模型权重不公开。

## 在新的受控区域复算

1. 按 [Z、QX、QY](zz_runbook.md)向前准备相同基准、受控数据、已编译依赖与自研模型。尤其需要 KV 训练与传感输入、执行器仿真、六轴几何、历史训练回执和相同的 CPU/GPU 软件环境。独立的新 RUN 须指向自己的工作目录，不能覆盖已有原件。只拥有公开仓库时可完成公开检查，无法由汇总表恢复每条测量历史。
2. 先查看 `python -B tools/r39/wz_replay.py plan`。[复算入口](../../tools/r39/wz_replay.py)按 47 组组织 110 个图，省去三个废弃图，使用两次已更正的汇总。所用分组是从前置依赖重建的顺序，和本轮分批实际启动的进程表分开。
3. 在空的本批运行命名空间，按上节设置环境后用 `python -B tools/r39/wz_replay.py start`。tmux 会话 `as39-wzfresh`。图内按照 [mx_flow](../../tools/r39/mx_flow.py) 的回执继续，[wa_pool](../../tools/r39/wa_pool.py)、[wa_follow](../../tools/r39/wa_follow.py) 和 [wa_link](../../tools/r39/wa_link.py) 处理并发与后续依赖。上限 25 个 CPU 工作者、4 个 GPU 槽，视现场负载与存储可用性动态准入。后台未设完成倒计时。控制时钟约束只用于判断本次已计算动作能否及时使用。
4. `python -B tools/r39/mx_flow.py status 图名` 或 `verify 图名` 查看状态与结果。单独重训的数值、时钟及按结果选择的诊断病例可能改变，须记录新的输出及差异。完整重训后应独立检查新回执，不得将原批历史清单当作新批字节承诺。原图均按实际启动及下列更正回读。本轮没有在另一个空白区域重复全部 110 个图。复算入口不代替 GitHub 发布与储存清理。

## 原始失败及更正

|图|保留的历史|后续采用|
|---|---|---|
|wbaxis|漏导入 sys，16 个任务失败，阻断 1 项|wbaxis2 全部重算|
|wcstream|图已运行完，读取时点与所需四包不一致|wcfour 重算、wcverify 核对，见[更正](wc_correction.md)|
|wgtrial|288 个生成和执行有回执，汇总轴序不合|重新读取 288 份，见 wgfinal 和 wgaudit|
|wgsummary|仅一次修订缺少 ROOTS 导入|wgfinal 传入两根，复算版在原汇总步骤使用修订|
|wtresponse|139 份形成回执，11 个任务触发限幅导数不一致，阻断 1 项|整批弃用，wtbasis 从限幅后分离偏导，wtgrade 重评|
|wwgrade|8 批物理计分通过，汇总条件轴次序异常|wwfinal 对全部原计分明确按轴取样并恢复分解|

上层的 axis、ramp、rampsum、anchors、countbrake 和两次关联 join 非零退出仍记录。科学负结果、程序失败和求解后无法通过物理判据是三类不同状态。
