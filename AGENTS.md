# ActuatorScope 协作约定

**AS-R39TK1 · 2027-01-02**　[相容性与首轴补偿](experiments/r39/tk_results.md) · [四任务](experiments/r39/tl_design.md) · [整臂求解](experiments/r39/tj_design.md) · [主动辨识](experiments/r39/tf_results.md) · [全史](experiments/r39/ta_review.md) · [三项计划](experiments/r39/ta_protocol.md)。原 884,929 项不相容在 1,707,264 项校准条件中按同一容差已为零，风险命中仍未解决。482 第 24 拍速度改善，估力与轴矩需继续查。保持 ABC、权重 3、0.36 缩步和旧约束。D57 仿真，实物另议，正式外检封存。

**AS-R39UZ1 · 2027-01-02　历史结果**　[六路结果与图](experiments/r39/uz_summary.md) · [证据与复算](experiments/r39/uz_runbook.md) · [下一阶段](experiments/r39/uz_next.md)。保留 A、B、C 原定义与原基线。D57 开发仿真已完成。用相同低层控制器在估计装置上预演，原 775 对漏报仍余 193 对。纳入全部拒绝样本未稳定减少超过 5% 的增负。未见传动 475、476 各 144 个系统，双参考完整通过分别为 3 对原 16、15 对原 15。A 未证实主动辨识净收益。接续优先检验首段可恢复性与同通道风险。正式外检未开，实物另议。

**AS-R39VZ1 · 2027-01-01　历史结果**　[六路结论与图](experiments/r39/vz_summary.md) · [复算与更正](experiments/r39/vz_runbook.md) · [下一阶段](experiments/r39/vz_next.md)。保留 A、B、C 原定义与原基线。464 全未见传动中任务 71→80，完整 14→14。末版实钟 96/96 接收，单条件完整 1/32。原输出有增负风险，仅开发仿真。接续优先检查实际低层反馈与双参考余量。迁移用 vppair，信息上界用 vmcorrect，实物另议。

**AS-R39YZ1 · 2027-01-01　历史结果**　[六路结果与边界](experiments/r39/yz_summary.md) · [ABC 控制回路](experiments/r39/yx_loop.md) · [复算与故障](experiments/r39/yz_runbook.md) · [下一阶段](experiments/r39/yz_next.md)。D57 开发仿真。原 720 个系统同条件完整 105 对 85，未见传动 29 对 29。[仅替换非线性反馈](experiments/r39/yy_outcome.md)在 144 个系统前两份完整 19 到 16，十份均为 0。保留基线，优先让 B 的有限响应参与 C 的轨迹生成，对 A 单独核算净收益。未开封正式外检，实物另议。

**AS-R39WZ1 · 2027-01-01　历史结果**　[W 轮六路总结](experiments/r39/wz_summary.md) · [跨九组比较](experiments/r39/wz_pool.md) · [复算与失败](experiments/r39/wz_runbook.md) · [近邻论文](experiments/r39/wz_prior.md)。共同项支配总误差，动作增量主导机电均方误判。估力与状态读出改善，完整控制仍未稳定超过简单缩步。所有结果为开发仿真。

**AS-R39ZZ1 · 2026-12-31　历史结果**　[六路结论](experiments/r39/zz_summary.md)与[受控复核](experiments/r39/zz_runbook.md)。Z 系列开发仿真已结束。共同命令误差 99.98292%，B 缩小了动作力差误差。四批同配置完整 37/576，未见驱动 12/288，尚未稳定胜过宽基。A 额外探测未获沿面净收益支持。

**AS-R39QY2 · 2026-12-31　历史结果**　[QX 与 QY 六路总结](experiments/r39/qy_summary.md)。恢复反馈使沿面收益预报误差降低约 42%。软件实钟 48/48 次按期维持改令，跨未来双菜单各 1/24 完整，大幅均为零。已签收 19 图。三项定义不变，实物与外检未启动。

[四格反馈归因](experiments/r39/qx_cross.md) · [提前介入与主动辨识](experiments/r39/qx_intervention.md) · [指令预报](experiments/r39/qy_command.md) · [八格与误差分解](experiments/r39/qy_factor.md) · [实钟及复验](experiments/r39/qy_clock.md) · [复算和队列](experiments/r39/qy_runbook.md) · [签收表](experiments/r39/qy_stages.csv)

**AS-R39QA1 · 2026-12-31　历史基线**　以下为 OF8 签收后、QX 开始前的证据与方案索引。后续进展按本页首项及其回执核对。

[全史与证据](experiments/r39/abc_audit_of8.md) · [逐系统复核](experiments/r39/abc_pairs_of8.md) · [联合算法和下一批建议](experiments/r39/abc_design_after_of.md) · [论文对照](experiments/r39/abc_prior_dec.md) · [事件索引](experiments/r39/abc_events_of8.csv)

**AS-R39OF8 · 2026-12-31**　[签收六路结果与第 48 父的真实选令复查](experiments/r39/of_summary.md)。多机理 B 未稳定同时降低漏报和误报。原主策略两组大幅均零，GRU 时序修正为 0/72、1/72，固定命令另取 32 个未来通过 30 次。仿真，实物另议。

[反例](experiments/r39/of_cases.md) · [分布](experiments/r39/of_response.md) · [多机理](experiments/r39/of_drive.md) · [新父复验](experiments/r39/of_rep.md) · [联合控制](experiments/r39/of_control.md) · [反馈与实钟](experiments/r39/of_quarter.md) · [时效和迁移](experiments/r39/of_speed.md) · [时序修正](experiments/r39/of_swap.md) · [下一步](experiments/r39/of_next.md) · [复核](experiments/r39/of_runbook.md)

[前批 NR 案例](experiments/r39/nr_revisit.md) · [能量分解](experiments/r39/nr_model.md) · [两批漏报与误报](experiments/r39/nr_trade.md) · [按幅度加权](experiments/r39/nr_cost.md) · [稳定选令](experiments/r39/nr_confirm.md) · [实钟](experiments/r39/nr_clock.md) · [NR 当时计划](experiments/r39/nr_next.md) · [复核](experiments/r39/nr_runbook.md)

[前批 LH 共同演化](experiments/r39/lh_model.md) · [电机增减判别](experiments/r39/lh_risk.md) · [同关节排序](experiments/r39/lh_rank.md) · [扩大动作空间](experiments/r39/lh_move.md) · [独立复验](experiments/r39/lh_confirm.md) · [实钟](experiments/r39/lh_clock.md) · [LH 当时计划](experiments/r39/lh_next.md) · [核验](experiments/r39/lh_runbook.md)

[前批 KV 关节共享与估力](experiments/r39/kv_observer.md) · [分歧融合](experiments/r39/kv_blend.md) · [反馈与峰值](experiments/r39/kv_preview.md) · [实际选令](experiments/r39/kv_control.md) · [三种子复验](experiments/r39/kv_matched.md) · [实钟](experiments/r39/kv_clock.md) · [KV 当时计划](experiments/r39/kv_next.md) · [复核](experiments/r39/kv_runbook.md)

[JX 实测力对照](experiments/r39/jx_omx.md) · [方向失效原因](experiments/r39/jx_bridge.md) · [前批 JX 闭环](experiments/r39/jx_fast.md) · [JX 当时计划](experiments/r39/jx_next.md) · [复算与签收](experiments/r39/jx_runbook.md)

**研究约定**　[三项科学问题与实验分工](experiments/r39/research_questions.md) · [前期诊断](experiments/r39/arm_review.md) · [联合算法提案](experiments/r39/arm_protocol.md) · [文献对照](experiments/r39/arm_prior.md)

[前批 DX 结论与原计划](experiments/r39/dx_summary.md) · [四张证据图](experiments/r39/dx_evidence.md) · [原始研究问题](experiments/r39/dx_research.md) · [复算与恢复](experiments/r39/dx_runbook.md) · [阶段签收](experiments/r39/dx_stages.csv) · [公开文件索引](experiments/r39/dx_public_index.csv)

见 [ABC 目标与执行顺序](experiments/r39/README.md)、[历史与原始分母](experiments/r39/history.md) 和 [R38 同前缀勘误](experiments/r38/prefix_u.md)。原始 U12 与 M 递归表须按更正值解释。正式封存、实物接入及新采集仍关闭。旧版的计划与暂停只对应当时批次。

## 当前交接优先级

先读[六路复核](experiments/r39/zz_summary.md)及[运行说明](experiments/r39/zz_runbook.md)。Z 系列已停止计算，95 图只读。D57 原工作树核验 `python -B tools/r39/zz_audit.py --private`。原失败保留，按表中更正版本引用。接续另起前缀，勿重用开发父作外检。三项定义和 12 格判据不变。仅 D57 开发仿真，实物、正式外检和投稿另议。

## QY 交接基线

QX 与 QY 均已结项，D57 原队列只查状态。先执行 python -B tools/r39/qy_audit.py，原受控环境可加 --private。主链与补充图合计 19 图，参照 [运行说明](experiments/r39/qy_runbook.md)。旧 qxdelta 分组错误，可引用的分根与区间为 qxscore/correct 和 held。实钟采用 qygpu，稳定性用 qyrepeat，不能从早先迟交版本或只从一次 3/24 判断通过。qygpu 使用 QX coupled，QY 返回命令修正仅离线验证。

新批另起前缀。按 [下阶段问题](experiments/r39/qy_summary.md)推进，保留原 ABC、逐项容差和 12 格交集。已见 4070031/32 与 4070051/52 及诊断案例不能改称新外检。设备、真实采集和正式外检仍须另议。

## QX 开始前的交接

先读 [QA1 逐系统复核](experiments/r39/abc_pairs_of8.md) 和 [联合算法设计](experiments/r39/abc_design_after_of.md)。区分原八槽、软件实钟两方向、固定平滑和时序修正。固定平滑和时序修正在原八槽命中的大幅案例相同。不能用一例或签收数替代跨父、真实时限与实物验证。QA1 的仅审查阶段已结束，QX 仅恢复开发仿真。正式外检与实物仍关闭。

[OF 六路](experiments/r39/of_plan.md)已完成。原批见 [OF 总结](experiments/r39/of_summary.md)、[OF 当时建议](experiments/r39/of_next.md)和 [12 月 31 日记录](logs/daily/2026-12-31.md)。新任务另起前缀，保留原 A/B/C、1e−7 逐项判据和 12 条件交集。第 48 父和三个早期病例只能作为开发诊断。不要把未来数量、时钟重复或初始化数当作独立系统。

公开核对 `python -B tools/r39/of_registry.py`，受控 D57 加 `--private`。队列查 `python -B tools/r39/of_handoff.py status`。ofworld 已由 ofbranch 更正，不复跑故障图。历史 offset 属其他阶段。继续用 D57 自动衔接，不设任务完成时限。控制器的 50 ms 期限不变。全部系仿真，实物、采集和正式外检另议。

## 前批 NR 记录

本批 [NR 计划](experiments/r39/nr_plan.md)已结束。先核对 [NR 总结](experiments/r39/nr_summary.md)、[NR 当时计划](experiments/r39/nr_next.md)和[12 月 31 日记录](logs/daily/2026-12-31.md)。公开复核 `python -B tools/r39/nr_registry.py`，原 D57 受控目录加 `--private`。原队列查 `python -B tools/r39/nr_handoff.py status`。nrjoint 的两个选择节点由 nrresult 读取，nrrevisit 已由 nrvisit 修正。后续换独立前缀，不重复启动已签收图。

保留 ABC 原定义、原逐轴容差和三种子双未来双密度交集。候选上限、实际命中与软件计时分别报告。漏报次数下降不保证漏掉的负担总量下降。四方向计时和紧凑两方向分开。实物、新采集和正式外检另议。

## 前批 LH 记录

[LH 六路计划](experiments/r39/lh_plan.md)已结束。当时参照 [LH 实际判定](experiments/r39/lh_summary.md)、[下一批建议](experiments/r39/lh_next.md)和当日日志。公开检查用 `python -B tools/r39/lh_registry.py`，原 D57 受控目录加 `--private`，作业状态用 `python -B tools/r39/lh_handoff.py status`。禁止从已签收图重复启动。后续实验另用前缀。

主判据同一系统在三种训练种子、两种未来和两档积分密度均须合格。分别记录候选上限、实际选择、软件时钟和独立复验。4040031 的平滑 4/72 未在两批新父复现。压力检验是已选个例，不替代整个分母。实物、采集与正式外检另议。

## 前批 KV 记录

[KV 计划](experiments/r39/kv_plan.md)六路已结束。当时参照 [KV 总结](experiments/r39/kv_summary.md)和最新日志。公开复核执行 `python -B tools/r39/kv_registry.py`，D57 受控环境可加 `--private`，原图核对用 `python -B tools/r39/kv_handoff.py verify`。kvcauses、kvpaired、kvpairfix 走 kvcounter 有效统计，kvmatch 走 kvmatched 与 kvrepeat。不得从已知失败图直接重启。下一批换新前缀，保留原图与封存索引。

既有 NAD 验证属于开发，区分单模型与集成。软件提前计划按时和逐包反馈无晚到分开。三个创新点与原逐轴判据不变，设备、真实采集和正式外检单独确认。

## 前批 JX 交接记录

本批公开核验用 `python -B tools/r39/jx_registry.py`，仅在 D57 原受控环境加 `--private`。保留 jxcal 和 jxomxfit 的原失败记录，采用 jxcal2 和 jxomxfit2，jxangles 首次命令行在建图前退出 2，后续有效签收退出 0。完成的任务不重开。后续使用新图名，不覆盖已签收图和本批索引。

40/72 是已知仿真对象的诊断。四轴开发数据上的向量误差、六轴仿真同历史估力、按实际时钟完成全部任务是三种证据。不得将前两种当作联合控制已过关。设备、新采集及正式外检仍需另议。

JX 已在 D57 完成本批离线仿真和已有记录复算。后续研究仍以 B 的机电状态和候选后果为核心，保持 ABC 三项定义。比较传统物理、普通时序和神经物理状态修订时，必须对齐可用历史、监督、控制律、预算和时钟。完整控制计至交还反馈与任务结束。旧 MX 签收不代表新任务或实物通过。

前批查 [JX 总结](experiments/r39/jx_summary.md)、[JX 方案](experiments/r39/jx_plan.md)及当日日志，JX 用独立图名 jx 开头。DX 状态查询只覆盖上一批。历史对照见 [DX 原判断](experiments/r39/dx_summary.md)、[复算与更正](experiments/r39/dx_runbook.md)和[最新工作日](logs/daily/2026-12-30.md)。D57 原环境仅查 DX 状态用 `python -B tools/r39/dx_registry.py --status`。不要重启已完成批次。检查 7 个旧失败版本与修订图的对应关系，尤其 dxissueclock 的旧记录和 dxissuegrade 的有效汇总。设备、正式外检和原始数据公开权限不变。

**MX 历史接续。** 查 [MX 首批结论](experiments/r39/mx_summary.md)、[完整运行与纠错路径](experiments/r39/mx_runbook.md)及 [日志](logs/daily/2026-12-29.md)。MX 旧批程序已结束。只查 MX 用 `bash tools/r39/mx_suite.sh status`。MX7 原 feedback 汇总失败，用 recheck 签收，新副本走 dualcheck。MX11 原 full3 实际重复十包，采用 full3_corrected。MX11 的 411/512 只对应 200 ms 仿真，不可替代 MX13–17 的恢复、失配及单流证据。公开文档核验用 `python -B tools/r39/mx_public.py`。不要用完成数签收算法，不自动重开旧任务。

先按 B20 区分三项科学主张与各任务的证明范围。B19 先导规模只适用于接触分项。MX 系列获准在 D57 开展并行离线仿真、既有开发数据核验、训练与联合算法开发。按最新登记和实际签收接续，实物与正式留出另行决定。保留无交接持续承重、名义接触刚度失配和峰值反例。区分位置指令约 20 Hz 的 PiPER-H 与 50 Hz 单轴示例。传感器作为输入或只作评分须声明。不得用记录中的未来目标、努力量或仿真真值代替反馈预演。在给定计划的条件回放中才可按约定提供目标。每项控制结论查同一算法在同一信息、预算和约束下的实发结果。

历史基线按 B18、[Franka 实测](experiments/r39/support_results.md)、[多轴条件预报](experiments/r39/wholearm_results.md)与 [ABC 推导](experiments/r39/handover_plan.md)接续。物体参数和当前传力分开。A 控制相关的可辨识性与主动辨识，B 部分可观测的神经物理机电世界模型，C 机制与动作双重干预学习及约束闭环控制。以机械臂主验证，单轴作先验机理。B18 仅为传统物理六轴仿真，有负结果。B18 未验证主动辨识。MX 允许仿真探测，未接入设备或开封正式留出。

1. 查旧任务时读 [M8 核算](experiments/r39/menu_verdict.md)、[科学审查](experiments/r39/joint_review.md) 和 [下一阶段草案](experiments/r39/next_design.md)。H8 是训练完成、后台未结束时的旧截面。M5 九图 320 项已经签收，换库 1/3、主动 4/5，均未通过。只读查询用 `bash tools/r39/menu_pipeline39.sh status`。不要把汇总成功解释为联合算法过关。
2. 先区分 M5 纯位置、E 系列弹性外矩、单轴历史回放与六轴实测回放。保持 B 为核心，A 限制证据写入并决定是否需要主动辨识，C 检验机理动作交互、约束与真实控制后果。固定控制器换 B，再固定 B 换 C。区分预期读包与实收后的连续状态修订。相同可见信息须同决策。报告强物理、同历史时序、固定系数和去交互对照。
3. 已预留 4,096 个 follow_check 历史，仅有输入，未用于后续选时刻或调参。若恢复，先在学习侧查接合后、命令仍可改变时的行动空间。保留 R38、R39 有效回执和失败记录。服务器受控原始测量、逐帧输出、模型与恢复依赖不得因发布摘要而删除。R38 的 Release 是清单。R37 的 1 项失败与 3 项受阻见[跨波次核验](experiments/r38/r37_ledger.json)。

## R37 数据与更正

[主结果](experiments/r37/primary.md)、[A 时序](experiments/r37/evidence.md)、[独立复算与更正](experiments/r37/validation.md)、[C 代价](experiments/r37/control_main.md) 已经完成。不能用三种子内部重复扩大父数。新增 [B6 区间转移](experiments/r37/physics.md)、[与 B4 的组合](experiments/r37/fresh.md)、[新控制交叉](experiments/r37/fresh_control.md)、[单实例](experiments/r37/online.md) 和 [计算延迟](experiments/r37/two_rate.md) 按独立表判读。R37 中 full 是 B1 转移加 B4 状态，composed 用 B6 预演且仍用 B1 恢复历史。不能把主动探测、B2、C15、等待实验以及不同外环的结果拼成已验证的一套控制器。单实例 CPU 的第一版两份 6101 报告作废，改查 wave78。旧的进程成功状态不能替代数值核验。

## 研究目标与本轮范围

在下发命令前，仅凭已发命令和已到报文，预报电机怎样带动负载，并在相同控制与计算权限下改善实际闭环。B 的机电动力学学习和 C 的反馈预演为当前重点，A 评估证据、行动与时间。三者必须使用同一条信息时间线和可持续状态。旧菜单、强制写入上限、七个相位或特定网络均可被对照淘汰。第一部分仍为单电机与六轴机械臂。未经新证据不宣称 T-RO 贡献已成立。

1. 仅用 SSH 在 D57 工作，保持 CODEX_HOOK=0。先对齐远端 main、受控 RUN 的 base/tree、独立索引与现有进程。局部检出中未展开的路径不属于待删文件。按本次明确路径暂存，对发布树检查差异，禁止整树提交。
2. R36 S/T/U 的暂停已结束其研究批次。[结果](experiments/r36/p1_final_review/README.md)、[联合方法](experiments/r36/p1_joint.md)与[旧协议](experiments/r36/abc3_protocol.md)保留，旧作业不重启。五项旧 E26 未跟踪文件已单独复算并发布，见 [AS-R37H1](experiments/r37/legacy26.md)。
3. 在既有 RUN 下使用 r39 隔离新数据、检查点和回执。先查状态，再续现有任务。让 tmux 按真实依赖和成功回执推进，失败保留日志并隔离受影响的后项。主机 25 核是总配额，与其他项目共享。没有后台完成时限。严禁停止其他项目。
4. 每批先列假设、机理和动作、测量与监督、分组、控制权限、基线和反例。把固定计划、只改变第一拍、反馈预报与真实独立闭环收益分开。先存预报，再核对真实轨迹。原负结果和追加结果分开。按北京时间记日志、同步状态并推送核验，下一次事件记录已完成的远端核对。

## 三项研究假设与顺序

- **A　控制相关的可辨识性与主动辨识。** 先判别已到证据能否区分影响控制的机理，再看分歧能否改变可行动作。补测要算等待、扰动、恢复及全程负担。不可预知的未来事件保留为不确定性。
- **B　部分可观测的神经物理机电世界模型。** 这是核心。用历史和合法标定形成可继续推进的状态，多种相容解释按需保留。当前状态与当步生效指令查询历史残差，按机电方程生成未来。完整未来响应差与权重变化的乘积只作对账和可撤回的辅助方案。禁止先用待预测结果构造必需输入。
- **C　机制与动作双重干预学习及约束闭环控制。** 一个机制两种动作，改变一个机制后再做两种动作。每条分支沿自己的虚拟报文继续。恢复原参考、按既有轨迹固定后缀、共同反馈续策、换案后交还强控制器、各自整段执行必须分表。对完全相同的部署输入，不强迫网络输出两个真值。
- P1 检验给定命令的自主预报、预载位置与静置长度、单臂与交互误差和重启可辨时间。P2 并行检验未见反馈律下的闭环预报，真实未来命令、测量与隐含机理只能进入教师和评分。P3 固定控制器只换 B，再固定 B 换 C。P4 以 AK60-6 与 PiPER-H 分别验证机理和六轴组合。P1 未全面通过，不能因启动 P2 把 P1 写成完成。
- **归因边界。** 跨窗记忆能够保留旧事件。知道正确滞回规律的传统模型也能精确解教学题。固定短窗或有界注意力的条件下界不能推广到任意 Transformer。冻结首版研究接口，不预设神经结构优胜。
- **数据边界。** 同一切点锁住时钟、已发队列、信念、历史峰值和平方积分。重复包只用一次。分支只更新各自副本。未来实际位置、电流、真实反馈生成的后续命令、模拟机理与未观测真值只作教师或计分。区分电磁力矩、传动轴矩和外力。没有独立测量的量标未验证。
- **归因。** 强物理单点、物理多解、等信息普通时序和去专用结构都要保留。等标定、等候选和等时间分别比较。跟踪及任务段和全段的电流、轴矩峰值与 RMS 分开验收，保留尾部和个体反例。工作目标固定，Transformer、八世界、T5/T6、特定损失和控制器均可被对照淘汰。

## 版本与日常操作

- 每个实际工作日按北京时间维护 `logs/daily/YYYY-MM-DD.md`。当天按已完成的小任务追加，保留失败和更正。没有开展工作的日期无需填充。
- 每项记录写明目的、输入与版本、原问题、判断依据、采取措施、修改位置、复算命令、结果与分母、未解决事项和下一项实验。实验注明仿真或实物、参数、数据切分与对照条件。
- 完成一项即可复核的工作时，连同日志及时提交并推送。先检查 git status 和暂存差异，避免混入无关改动。正常推送后用 git ls-remote 核对远端分支与本地提交，出现远端并发更新先检查差异，禁止强推覆盖。
- 提交标题和日志使用相同的事件编号。可用 git log --oneline --grep=事件编号 查询提交。后续日志记录已完成的远端核验，禁止预填尚未发生的推送结果。失败时保留本地提交并说明原因。
- 仓库公开。严禁提交凭据、本地用户信息、未获授权的数据或第三方实现。原始测量和大权重留在受控存储中，并记录可复现实验所需的版本与摘要。
- 2026-12-20 用户更新。研究开发、计算、训练、测试、发布和清理均放在 D57。除非明确需要本机 MATLAB 等本地工具或用户另有要求，不在个人电脑开展工作或同步副本。后台以完成、失败或用户停止为准，不设固定完成时间。保留训练、续跑和复算必需的唯一数据、环境、检查点和失败证据。逐项核验 GitHub 后清理可再生或重复的无用文件，不重复归档。GitHub 直连使用 AutoDL 官方学术加速，无法访问时可用 GitHub 连接器核对分支并发布。原始测量和权重仍遵守公开边界。下述双盘约定仅在需要本机工作且获用户授权时使用。
- G 盘 ActuatorScope 是随身工作仓库，H 盘 ActuatorScope 是完整归档和实验仓库。两者使用独立的 Git 对象库和相同的 GitHub origin。优先使用用户打开的已核对仓库。只有 G 盘时直接在此继续，不依赖 H 盘路径。禁止在同名空目录或日期任务目录另建副本。
- 项目文件留在当前仓库内。原始与逐帧数据、数据包放在 `data/raw/<设备>/<北京时间日期>/<实验编号>/`，本机工作放在 `local/`，权重放在 `checkpoints/`。设备端临时采集须回传核验。
- 换盘按[双盘开发与离线复算](docs/双盘开发与离线复算.md)执行。用 `python -B tools/portable.py status` 核对当前版本、未提交改动、最近日志和所需私有输入。双盘同时在线且任务已提交、推送核验后，从当前工作盘执行对应方向的 `depart` 或 `return`。离线时本地提交并记录待推送项，联网后先检查分叉，再补推并核对远端。未跟踪文件逐项判断，不自动纳入提交。不得镜像工作目录、覆盖冲突文件或将私有数据推至 GitHub。
- 研究阶段与选刊按 README 执行。初步仿真、已辨识模型、台架实测和真实机器人迁移分别标记。任何投稿均需作者另行决定。

## 接续已有研究

- 新对话按本页开头的顺序核对。按用户最新指示更正，历史记录保留原日期。若发现结论冲突，写清适用版本、证据和更正位置。
- 变更研究结论、实验权限或下一步时同步更新首页入口。区分已锁方案、已实跑、负结果和仍待验证，标明是原版复算、单轴适配还是自研对照，注明训练标签与预测输入。不要从较旧的局部报告重新选定主基线。
- 开发使用明确列出的开发折。正式外检按协议冻结后另记开封与用途。引用数字时带上单位、独立分组和结果表，新增脚本给出从干净工作副本开始的复算顺序。
