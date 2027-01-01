# 先看当前问题，再查历史资料

**AS-R39UZ1 · 2027-01-02**　[六路结果与图](../experiments/r39/uz_summary.md) · [证据与复算](../experiments/r39/uz_runbook.md) · [下一阶段](../experiments/r39/uz_next.md)。保留 A、B、C 原定义与原基线。D57 开发仿真已完成。用相同低层控制器在估计装置上预演，原 775 对漏报仍余 193 对。纳入全部拒绝样本未稳定减少超过 5% 的增负。未见传动 475、476 各 144 个系统，双参考完整通过分别为 3 对原 16、15 对原 15。A 未证实主动辨识净收益。接续优先检验首段可恢复性与同通道风险。正式外检未开，实物另议。

**AS-R39VZ1 · 2027-01-01　历史结果**　[六路结论与图](../experiments/r39/vz_summary.md) · [复算与更正](../experiments/r39/vz_runbook.md) · [下一阶段](../experiments/r39/vz_next.md)。保留 A、B、C 原定义与原基线。464 全未见传动中任务 71→80，完整 14→14。末版实钟 96/96 接收，单条件完整 1/32。原输出有增负风险，仅开发仿真。接续优先检查实际低层反馈与双参考余量。迁移用 vppair，信息上界用 vmcorrect，实物另议。

**AS-R39YZ1 · 2027-01-01　历史结果**　[六路结果与边界](../experiments/r39/yz_summary.md) · [ABC 控制回路](../experiments/r39/yx_loop.md) · [复算与故障](../experiments/r39/yz_runbook.md) · [下一阶段](../experiments/r39/yz_next.md)。D57 开发仿真。原 720 个系统同条件完整 105 对 85，未见传动 29 对 29。[仅替换非线性反馈](../experiments/r39/yy_outcome.md)在 144 个系统前两份完整 19 到 16，十份均为 0。保留基线，优先让 B 的有限响应参与 C 的轨迹生成，对 A 单独核算净收益。未开封正式外检，实物另议。

**AS-R39WZ1 · 2027-01-01　历史结果**　[W 轮六路总结](../experiments/r39/wz_summary.md) · [跨九组比较](../experiments/r39/wz_pool.md) · [复算与失败](../experiments/r39/wz_runbook.md) · [近邻论文](../experiments/r39/wz_prior.md)。共同项支配总误差，动作增量主导机电均方误判。估力与状态读出改善，完整控制仍未稳定超过简单缩步。所有结果为开发仿真。

**AS-R39ZZ1 · 2026-12-31　历史结果**　[六路结论](../experiments/r39/zz_summary.md)与[受控复核](../experiments/r39/zz_runbook.md)。Z 系列开发仿真已结束。共同命令误差 99.98292%，B 缩小了动作力差误差。四批同配置完整 37/576，未见驱动 12/288，尚未稳定胜过宽基。A 额外探测未获沿面净收益支持。

**AS-R39QY2 · 2026-12-31　历史结果**　[QX 与 QY 六路总结](../experiments/r39/qy_summary.md)。恢复反馈使沿面收益预报误差降低约 42%。软件实钟 48/48 次按期维持改令，跨未来双菜单各 1/24 完整，大幅均为零。已签收 19 图。三项定义不变，实物与外检未启动。

[四格反馈归因](../experiments/r39/qx_cross.md) · [提前介入与主动辨识](../experiments/r39/qx_intervention.md) · [指令预报](../experiments/r39/qy_command.md) · [八格与误差分解](../experiments/r39/qy_factor.md) · [实钟及复验](../experiments/r39/qy_clock.md) · [复算和队列](../experiments/r39/qy_runbook.md) · [签收表](../experiments/r39/qy_stages.csv)

**AS-R39QA1 · 2026-12-31　历史基线**　以下为 OF8 签收后、QX 开始前的证据与方案索引。后续进展按本页首项及其回执核对。

[全史与证据](../experiments/r39/abc_audit_of8.md) · [逐系统复核](../experiments/r39/abc_pairs_of8.md) · [联合算法和下一批建议](../experiments/r39/abc_design_after_of.md) · [论文对照](../experiments/r39/abc_prior_dec.md) · [事件索引](../experiments/r39/abc_events_of8.csv)

**AS-R39OF8 · 2026-12-31**　[签收六路结果与第 48 父的真实选令复查](../experiments/r39/of_summary.md)。多机理 B 未稳定同时降低漏报和误报。原主策略两组大幅均零，GRU 时序修正为 0/72、1/72，固定命令另取 32 个未来通过 30 次。仿真，实物另议。

[反例](../experiments/r39/of_cases.md) · [分布](../experiments/r39/of_response.md) · [多机理](../experiments/r39/of_drive.md) · [新父复验](../experiments/r39/of_rep.md) · [联合控制](../experiments/r39/of_control.md) · [反馈与实钟](../experiments/r39/of_quarter.md) · [时效和迁移](../experiments/r39/of_speed.md) · [时序修正](../experiments/r39/of_swap.md) · [下一步](../experiments/r39/of_next.md) · [复核](../experiments/r39/of_runbook.md)

[前批 NR 案例](../experiments/r39/nr_revisit.md) · [能量分解](../experiments/r39/nr_model.md) · [两批漏报与误报](../experiments/r39/nr_trade.md) · [按幅度加权](../experiments/r39/nr_cost.md) · [稳定选令](../experiments/r39/nr_confirm.md) · [实钟](../experiments/r39/nr_clock.md) · [NR 当时计划](../experiments/r39/nr_next.md) · [复核](../experiments/r39/nr_runbook.md)

[前批 LH 共同演化](../experiments/r39/lh_model.md) · [电机增减判别](../experiments/r39/lh_risk.md) · [同关节排序](../experiments/r39/lh_rank.md) · [扩大动作空间](../experiments/r39/lh_move.md) · [独立复验](../experiments/r39/lh_confirm.md) · [实钟](../experiments/r39/lh_clock.md) · [LH 当时计划](../experiments/r39/lh_next.md) · [核验](../experiments/r39/lh_runbook.md)

[前批 KV 关节共享与估力](../experiments/r39/kv_observer.md) · [分歧融合](../experiments/r39/kv_blend.md) · [反馈与峰值](../experiments/r39/kv_preview.md) · [实际选令](../experiments/r39/kv_control.md) · [三种子复验](../experiments/r39/kv_matched.md) · [实钟](../experiments/r39/kv_clock.md) · [KV 当时计划](../experiments/r39/kv_next.md) · [复核](../experiments/r39/kv_runbook.md)

[JX 实测力对照](../experiments/r39/jx_omx.md) · [方向失效原因](../experiments/r39/jx_bridge.md) · [前批 JX 闭环](../experiments/r39/jx_fast.md) · [JX 当时计划](../experiments/r39/jx_next.md) · [复算与签收](../experiments/r39/jx_runbook.md)

**研究约定**　[三项科学问题与实验分工](../experiments/r39/research_questions.md) · [前期诊断](../experiments/r39/arm_review.md) · [联合算法提案](../experiments/r39/arm_protocol.md) · [文献对照](../experiments/r39/arm_prior.md)

[前批 DX 结论与原计划](../experiments/r39/dx_summary.md) · [四张证据图](../experiments/r39/dx_evidence.md) · [原始研究问题](../experiments/r39/dx_research.md) · [复算与恢复](../experiments/r39/dx_runbook.md) · [阶段签收](../experiments/r39/dx_stages.csv) · [公开文件索引](../experiments/r39/dx_public_index.csv)

**现行入口**　[R39 联合研究与权限](../experiments/r39/README.md) · [AS-001 至 R37 证据及附件](../experiments/r38/history.md)。下文中的暂停、运行和计划按原日期理解，不据此启动旧任务。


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
