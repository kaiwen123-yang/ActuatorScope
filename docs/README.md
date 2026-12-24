# 先看当前问题，再查历史资料

**AS-R37P1X · 2026-12-24 · D57 合成开发进行中。** [运行登记和结果](../experiments/r37/README.md) · [B 机电学习](../experiments/r37/learning.md) · [P1 时序](../experiments/r37/cross.md) · [P2 闭环预报参照](../experiments/r37/baselines.md)。预载位置与静置长度已独立控制。未见反馈律基准已实跑，新模型仍须单独计分。先查 python -B tools/r37/queue37.py status 和已有 tmux，不重复运行。实物与正式封存关闭。

**AS-R37A0 · 2026-12-24 · 已恢复 D57 离线开发。** [R37 进度与六项任务](../experiments/r37/README.md) · [联合协议](../experiments/r37/protocol.md) · [交接](../docs/17_并行执行提示词.md)。P1 预载与持续状态、P2 未见反馈律并行。实物和正式封存关闭。

## R36 及更早记录，状态按原日期理解

**AS-R36P1I · 2026-12-22 · 多机理 P1 已完成本批离线复核。** [研究结果和图](../experiments/r36/p1i_summary.md) · [统一证据图算法](../experiments/r36/p1h_method.md) · [时钟边界](../experiments/r36/p1h_review.md)。已完成 45 份训练和 12 个主评估根，冻结复核未稳定超过同输入普通网络。只读 50 Hz 合成报文，不推断已获真实台架增量。实物、外检和 P2 继续关闭。

**AS-R36P1F · 2026-12-22 · D57 离线 P1 本批已结束。** [69 份权重、16 个开发根和 200 ms 曲线](../experiments/r36/p1_final.md) · [原登记](../experiments/r36/p1_plan.md)。保留增强物理为强对照，GRU 校正为预测候选。专用 Transformer 未通过稳定优胜判据。没有接入硬件、开封外检或进入 P2。

**AS-R36ABC3I · 2026-12-22 · 原暂停阶段。** 合作目标是让控制器在下发新命令前，预报负载会怎样运动、电流和轴矩会怎样变化，并用闭环执行证明预报有用。

|想弄清楚什么|先读哪里|
|---|---|
|用一个例子理解研究目的|[首页](../README.md)和[两组同史反例](../experiments/r36/abc3_audit.md)|
|50 Hz 能测什么、历史为什么有用|[观测边界](../experiments/r36/abc3_sampling.md)和[解析换向例](../experiments/r36/abc3_memory.md)|
|三个研究问题与一套算法|[研究主线](../RESEARCH.md)和[联合算法](../experiments/r36/abc3_joint.md)|
|现在的证据和反例|[按 A/B/C 查论文及实验](../experiments/r36/abc3_map.md)和[分项索引](../experiments/r36/README.md)|
|下一轮具体交付什么|[现行实验计划](09_研究主线与执行计划.md)和[开发前清单](../experiments/r36/abc3_ready.md)|
|新对话如何接手、可以执行什么|[项目约定](../AGENTS.md)和[只读接续说明](17_并行执行提示词.md)|

编号记录了研究历史。01–45 中的旧建议、事件编号和日期不能替代现行计划。46–52 在[单电机设计分支的固定版本](https://github.com/kaiwen123-yang/ActuatorScope/tree/a3064045b165c0f7aab334ebceea024590f065b5/docs)，其中 52 明确第一部分包含单电机和机械臂。

## 原始 AS-R36B 协议怎样复算

[原登记](../RESEARCH.R36B.md)和本目录 R36B_ 开头的四份文件保留 2026-12-21 原文，54 和 56 仍用原路径。七份冻结内容的摘要均未替换。旧实验读取 [r36.json](../config/r36.json) 的 sha256 路径，T5/T6 只定义来源试验。现行 53、55、57、58 是说明页，分别指向冻结原文。按原文件布局复核时使用[本次文档变更前的固定版本](https://github.com/kaiwen123-yang/ActuatorScope/tree/07ff021fa2be36f867bce9cee5f66d2f3632054f)。

旧文档里的作业命令、旧授权和设备计划仅供追溯。历史结果及更正按[每日日志](../logs/daily/)原日期查阅。
