# ActuatorScope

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

## 现在要解决的问题

电机内部驱动与外载不完全已知，哪些已经到达的关节报文足以改变下一条控制命令？以 **B 的持续机电状态和预演**为核心，A 判断是否值得额外取证，C 学习机制和动作对后果的共同影响，在约束下发令。单电机验证机理和理论，机械臂验证整套控制。带载制动、承重交接、压靠与牵引各自提供部分证据。

## Z 系列的控制证据

[相同配置四批回顾](experiments/r39/zj_shared.md)中，完整通过 37/576，既有 NR 为 16，宽基为 46。未见族只有 12/288，大幅为零。共同误差、控制增量及机电风险须分别建模。单次及时交付不能代替跨条件结果。

## QY 时的判断

[两批新开发仿真](experiments/r39/qy_summary.md)共 288 个新父。QX 五槽主选择完整 5/144、大幅 1/144，固定 NR 也能命中同一例。QY 七槽主选择完整 5/144、大幅 0/144。指令共同误差下降，动作之间的差异仍难预报。主动脉冲没有净优势。软件实钟成功接收与跨扰动完整改善分别验收。下一步保留强物理、同信息 GRU、固定平滑和拒判对照，检验预测的末端力与各轴变化能否直接改善有约束的动作生成。

## OF 与此前判断

[原执行表的配对复查](experiments/r39/abc_pairs_of8.md)显示，冻结多机理选择和时序修正完整通过分别为 5/144 和 8/144，单看任务从 49/144 变为 39/144。下一步重点对齐预演与实际反馈，在接触前后分别评估可行机会。单电机承担机理验证，整臂用制动、支撑转移、沿面与牵引共同验证。

[OF 总结](experiments/r39/of_summary.md)与[每日日志](logs/daily/2026-12-31.md)。同一过去下跨机理预演有助于发现反向响应。两批固定误报预算复验中，按父等权和按事件合计的结论不完全一致。GRU 时序修正命中一例，但联合选择器尚不能在原全部约束下稳定降低沿面力误差超过 0.01 N。

![任务可行与真实选令](experiments/r39/of_coverage.svg)

## 前批 NR 的判断

[NR 六项结果](experiments/r39/nr_summary.md)和[最新日志](logs/daily/2026-12-31.md)。旧菜单在两批各 72 父的完整交集为零，新主方案为 2 和 1。另两组固定五情景平滑各 3，全部重复里仍没有一例的沿面改善都超过 0.01 N。漏报次数、漏掉的物理量级和末端任务收益必须分开。

![可行与实际选中的递减关系](experiments/r39/nr_coverage.svg)

## 前一批 LH 的判断

[LH 总结](experiments/r39/lh_summary.md)。同一电机的候选风险排序 AUC 0.6254。扩大动作空间后有可重复合格的单例，但固定平滑方向和联合排序在两批各 72 个新系统都未重复通过全部要求。应继续研究负担变化方向、峰值切换和可辨识的未来不确定性。

![逐轴上升检出与误报](experiments/r39/lh_motor.svg)

## 前一批 KV 的判断

[KV 六路结果](experiments/r39/kv_summary.md)。六轴同历史估力 0.05369 → 0.04200 N，未来力轨迹 0.08302 → 0.07067 N。复验中同输入普通残差接近共享校正。最后 72 次计划全部接收，但 4608 拍反馈有 2 拍超时。三种子与两个未来下尚无可重复的完整联合改善。

![同一批系统上的重复检验和平均跟踪](experiments/r39/kv_transfer.svg)

## 前一批 JX 的判断

同一份六轴仿真报文，B 估力误差 0.08390 N，局部辨识 0.13987 N，同信息 GRU 0.08427 N。四轴实测开发记录的三维力误差低于作者发布权重，力大小误差仍较高。下一步按完整时间窗口预测每个候选动作对逐轴峰值和 RMS 的影响。

![实测估力的两种口径](experiments/r39/jx_forces.svg)

## 前一批 DX 证据和边界

- [同预算校正](experiments/r39/dx_head.md)。384 个新仿真系统，神经物理模型的瞬时力误差为 0.08718 N，普通 GRU 为 0.10780 N。驱动与动作交互未证明更准。
- [识别和选令](experiments/r39/dx_banktest.md)。四包新证据使 213/288 个条件改变了方案。严格合格从 9 到 10，两个强反馈参照下仍缺少合格动作。
- [实际可改时间](experiments/r39/dx_prefixbarrier.md)。另一批 96 个系统、三种未来中，等到 1250 ms 才改令，已有 229/288 无法全面追平局部辨识。先保持原强反馈再修订可找到少量合格动作。
- [DX 联合时钟](experiments/r39/dx_bank_clock.md)与[未来噪声检验](experiments/r39/dx_multinoise.md)独立验收。所有 DX 新控制均为合成开发仿真，未启动实机闭环或正式外检。

![首条可修改命令之前的历史代价下界](experiments/r39/dx_prefix.svg)

[当日记录](logs/daily/2026-12-30.md) · [前一工作日](logs/daily/2026-12-29.md) · [执行顺序](docs/09_研究主线与执行计划.md) · [协作与边界](AGENTS.md)

## 上一批 MX 的历史对照

- [接触时多问一次是否值得](experiments/r39/mx_factor.md)。按信息价值选小减压，128 个新仿真父中 125 个全程力误差改善，峰值和负担仍有代价。普通 GRU 很强，机制计价未改变选案。
- [制动以后还能否保持改善](experiments/r39/mx_tail.md)。同一组 96 父、两个时刻，把剩余运动也纳入求解，匹配组的三窗合格数从 13 提高到 119/192。库外只有 34/192。另见 [独立新父与拒判](experiments/r39/mx_timing.md)。
- [空载实测](experiments/r39/mx_piper.md)只支持离线预报。没有实物带载闭环、过载预警或真人对拉结论。正式留出未开。

![制动与接触的两个控制反例](experiments/r39/mx_panel.svg)

[MX 阶段结果和当时的计划](experiments/r39/mx_summary.md) · [当时的日志](logs/daily/2026-12-29.md) · [研究顺序](docs/09_研究主线与执行计划.md) · [协作与边界](AGENTS.md)

## B20 及更早研究记录，按原日期理解

**先看一条失败记录。** 保持载荷、没有交接时，B18 的名义接触模型在增益 0.90 的父 15 上，持续更新将后段峰值由 1.34 N 推到 4.77 N。交接时，同一增益、名义观测下，900 N/m 组 8/8 改善压力 RMS，1,200 N/m 组 0/8 改善。分组仅作诊断。下一步先把接触标尺、驱动误差和反馈动态分开，再验证 B 能否在相同强控制下改善力、运动及负担。单电机用于机理与前验，机械臂承担主要验证。

[多轴实测与小网络](experiments/r39/wholearm_results.md) · [目标与 ABC 方程](experiments/r39/handover_plan.md)。Franka 的质量标签不能代替实际作用。用相同控制器和感知权限检验不同 B，单列法向压力、峰值与逐轴代价。

[BAM 停靠前史](experiments/r39/bam_return.csv)中，已知载荷与标定时，利用第一次平衡余量的解析对照可将第二次停靠绝对误差中位数从 43.30 降至 17.53 mrad。仅用单个先前平台估重力比时未见同等收益。

在时间、跟踪、超调和负担约束下，下一条位置参考究竟该提前、减小还是保持？[一条真实回零与一对仿真实发指令](experiments/r39/control_sources.md)展示问题。[原 B7 诊断](experiments/r39/field_plan.md)保留，未启动。

[两条换向前史](experiments/r39/b_necessity.md)解释何时必须在第一条新反馈到达之前行动。将同一教学任务放宽一拍，控制器就有机会通过共同起步再判断。给出带记忆的传统解和 GRU 反例。专用神经结构的独立收益仍待检验。

先看[从旧数据识别实际短板](experiments/r39/real_evidence.md)。自采 AK 的旧电流预测在切点已经偏离，PiPER-H 的全轴输入出现明显的训练范围外推，公开测力中沿向与横向误差出现相反的变化。普通 GRU 仍是单轴强参照。

理解原理可看[一条回包怎样改变换向制动](experiments/r39/b_reversal.md)。同一制动下，两个假定惯量在 20 ms 时角度几乎相同，40 ms 时已位于零点两侧。再读[神经网络应该学什么](experiments/r39/b_design.md)。带载数字来自已知线性方程，当前 AK60-6 自采证据是空载报文。

从已发命令和已收的低频报文估计未知驱动下的机电状态，预报传动轴矩、外部作用和负载运动，用实际执行后的控制效果检验预测。**B 是核心。** A 研究控制相关的可辨识性与主动辨识，B 维护部分可观测的神经物理机电世界模型，C 学习机制与动作的双重干预并实施约束闭环控制。三者共用同一条实际历史。

- **力与状态。** [弹性外载 E11](experiments/r39/elastic_result.md) 在同一实际策略的 4,096 个仿真父上，将当前负载角误差从 1.871 降到 1.105 mrad，未来外矩 RMS 从 65.53 降到 57.57 mN·m。概率修订与连续状态修订的作用不同。[有载时的位置损失](experiments/r39/elastic_feasibility.md)仍在。
- **控制。** [M5 的 8,192 个独立仿真父](experiments/r39/menu_verdict.md)中，早换载主动相对同库直接的合格跟踪改善多 0.02491 mrad，增负担多 1.556 个百分点。晚换载该改善差为 −0.06689 mrad。换库 1/3、主动 4/5，均未过关。后台已于 00:53:52 读取[最终签收](experiments/r39/motion_closed.json)。
- **下一步仅为提案。** 接合后让同一控制器利用真正到达的报文更新状态，先检查还有哪些合格控制，再分离 B 的独立收益。第一部分保留 AK60-6 与 PiPER-H。实物独立估力、六轴控制收益和正式外检未完成。T-RO 是研究深度目标，尚无投稿决定。

[本轮逐项记录](experiments/r39/README.md) · [代码](tools/r39/) · [当日日志](logs/daily/2026-12-29.md) · [长期规划](docs/09_研究主线与执行计划.md) · [接续规则](AGENTS.md)

## R37 及更早记录，按原日期理解

[单电机调用与计时](experiments/r37/stream.md) · [控制方案替换与重演](experiments/r37/suffix.md) · [运行与复算](experiments/r37/handoff.md) · [工作日志](logs/daily/)

[P1/P2 配对差图](experiments/r37/b1_paired.svg) · [帧内筛选的收益和负担图](experiments/r37/c6_tradeoff.svg) · [单轴联合接口](experiments/r37/online.md) · [计算期间的控制](experiments/r37/two_rate.md)

## R37 当时要回答的问题

能否从低频历史恢复驱动、传动与负载的多种可信状态，由模型自行生成反馈，让未参与辨识的控制律接续运行？同时比较首拍、延后动作和完整回合代价，检验电流与轴矩。R37 在五组无额外等待的开发任务中，full 相对 GRU 的跟踪改善成立。固定 80 ms 生效时刻，跟踪未超过同样预演等待段的强物理。负担不增加和实机有效性仍待验证。

## R36 及更早记录，状态按原日期理解

**AS-R36P1Z · 2026-12-24 · 本轮全部完成，研究暂停，等待用户审查。** [总审查](experiments/r36/p1_final_review/README.md) · [A 信息](experiments/r36/p1_final_review/A.md) · [B 预测与消融](experiments/r36/p1_final_review/B.md) · [C 收益和风险](experiments/r36/p1_final_review/C.md) · [核验与数据](experiments/r36/p1_final_review/evidence.md)。63/63 份权重、75/75 份预报、33/33 份两阶段决策已签收。禁止自动续训、开启新批次、外检或实物。

## P1 已得到的证据

同一份状态贯通了可见证据、十拍自主预报与风险学习。T 的预测在 15/17 个条件超过同信息 GRU，但同换案率的决策优势未成立。放开分方向硬上限，15/17 个条件的均值反而更低。U 对采样与帧间差异的建模改善了相位预报，仍有静置四变和发令后未知事件越界。全部证据限于合成单轴 P1。

![本轮的运动与选案对照](experiments/r36/p1_final_review/overview.svg)

## 研究出发点

**机械臂要把一件东西停在目标位置。现在就刹，还是再走一点再刹？** 同一条指令，空载时可能刚好，换了重物就会冲过头。我们想让控制器在指令发出前，先预演几种做法，选出能停得更准、又不额外增加电流和传动轴矩负担的做法。

**同样是停在零位，先前的运动会影响下一次启动吗？** 两段前史可以留下相反的内部形变，最近 12 帧却完全一样。解析算例中，弱动作的未来重合，强动作在约 67 ms 后分开。这是检验历史记忆的教学题，尚未在 AK60-6 实物上证实。

[50 Hz 能辨识什么](experiments/r36/abc3_sampling.md) · [带载换向推导](experiments/r36/abc3_memory.md) · [联合算法](experiments/r36/abc3_joint.md) · [开发前清单](experiments/r36/abc3_ready.md)

[用两个仿真反例看懂问题](experiments/r36/abc3_audit.md) · [研究主线与算法](RESEARCH.md) · [下一轮具体怎么做](docs/09_研究主线与执行计划.md) · [接续规则](AGENTS.md)

## 从一次带载换向看懂联合算法

[用同一条历史走完 A、B、C](experiments/r36/p1_joint.md) · [S 的冻结结果](experiments/r36/p1s_first.md) · [T 的机理解释](experiments/r36/p1t_physics.md) · [U 的采样与帧间反例](experiments/r36/p1u_diagnosis.md)

A 判断新报文可否区分换载、摩擦与形变。B 让同一份机电状态连续向前走，按不同动作预报十拍。C 比较每种解释下的跟踪收益和电流、传动负担，也把错误后果反馈给运动模型。主动探测先让三个部分一起算，随后只吸收选中分支的报文。每次按相同对象、相同时间和相同动作权限核查是否值得。

![S 阶段相对同条件 GRU 的优势与失败](experiments/r36/p1s_structured.svg)

## 历史 P1R 连续预报

过去的命令和 50 Hz 报文只写入一次。保留八种惯量解释，同一个机电转移先走过 112 拍真实时间顺序的模拟历史，再从三个切点独立预演四案。探测报文的收益与探测动作成本分别核算。换载后的重复修正显著减轻，长静置和约束风险未解决，未稳定超过同条件 GRU。

[完整结果](experiments/r36/p1r_review.md) · [主表](experiments/r36/p1r_tables.md) · [探测与等待](experiments/r36/p1r_decision.md) · [固定探测比较 B](experiments/r36/p1r_cross.md) · [在线接口](tools/r36/p1r_online.py) · [复算](experiments/r36/p1r_run.md)

![P1R 连续预报与换载](experiments/r36/p1r_outcomes.svg)

## 历史 P1P

[主组逐项成绩](experiments/r36/p1p_tables.md) · [连续换载与静置](experiments/r36/p1p_first.md) · [额外新根复核](experiments/r36/p1p_supplement.md) · [代码与复算](experiments/r36/p1p_run.md)

![P1P 主结果和连续换载](experiments/r36/p1p_overview.svg)

用 50 Hz 历史生成未来 200 ms 的动作响应。当前带载组合和更远外推已优于两套原物理预测，480 ms 静置时仍会多保留预压影响，连续变载还存在重复修正的风险。尚未用未见控制器或实物验证。

## 历史 J–O

给定过去 48 帧已发位置指令与量化的驱动角、转速和电流，先从同一段历史重估未知负载、弹性、回差、摩擦和时延，再预报四个新参考未来 200 ms 的负载角、电流和传动轴矩。不同控制动作从同一个切点出发。

[上一批 J–O 结论与反例](experiments/r36/p1o_review.md) · [四案换向曲线](experiments/r36/p1o_branches.svg) · [当前复算入口](tools/r36/p1jo.py)

![参数与数据扫描](experiments/r36/p1o_scale.svg)

## 早期 P1G–I

**AS-R36P1I · 2026-12-22 · 多机理 P1 已完成本批离线复核。** [研究结果和图](experiments/r36/p1i_summary.md) · [统一证据图算法](experiments/r36/p1h_method.md) · [时钟边界](experiments/r36/p1h_review.md)。已完成 45 份训练和 12 个主评估根，冻结复核未稳定超过同输入普通网络。只读 50 Hz 合成报文，不推断已获真实台架增量。实物、外检和 P2 继续关闭。

[旧版判决](experiments/r36/p1i_summary.md) · [原研究登记](experiments/r36/p1g_plan.md) · [推理代码](tools/r36/p1h_forward.py) · [自动队列](tools/r36/p1ghi.sh)

![50 Hz 多机理预测对照](experiments/r36/p1h_summary.svg)

## 历史单一松弛结果

**AS-R36P1F · 2026-12-22 · D57 离线 P1 本批已结束。** [69 份权重、16 个开发根和 200 ms 曲线](experiments/r36/p1_final.md) · [原登记](experiments/r36/p1_plan.md)。保留增强物理为强对照，GRU 校正为预测候选。专用 Transformer 未通过稳定优胜判据。没有接入硬件、开封外检或进入 P2。

- **预载历史。** 已知总惯量与滑块结构时，删除早期路径会显著损害换向预报。该作用能由传统物理记忆恢复。[预载与采样反例](experiments/r36/p1c_review.md)
- **模型比较。** [冻结复核](experiments/r36/p1d_review.md)中，物理模型平均加 GRU 相对原物理对照的动作差曲线误差降低 11.26%–12.33%。显式考虑不松弛后，[最后一批](experiments/r36/p1_final.md)的 GRU 均值优势只剩 1.97%–3.96%，存在个体与尾部反例。不同批次分别判读。尚无真实控制收益证据。
- **下一项。** 强化 P1 的历史测量与模型失配验证，不继续扩大相同题目的注意力网络。实物需要独立参照和单独授权。上一阶段 [ABC2 的 60 项比较](experiments/r36/abc2_review.md)及原结论保留。

## 一套算法，三个问题

|环节|用换向说明|下一步交给谁|
|---|---|---|
|A　判断信息是否够用|看过去的电流和角度，分清哪些历史有用。确实看不出来时，判断补测是否值得|给 B 可用证据、尚存歧义与时钟|
|**B　机电动力学世界模型，论文核心**|在同一个起点上分别试算弱刹和强刹，自己生成电流、轴矩、运动和传感报文|给 C 每种做法的整条响应和不确定性|
|C　用模型改善控制|比较负载改变前后，两种刹车的效果如何变化。检查负担，只执行本拍，收到反馈后重算|真实新报文回到 A、B，仿真配对后果用于训练与检验|

第一部分用 **AK60-6 单电机**查清机理，再用 **PiPER-H 六轴机械臂**验证共同载荷与关节耦合。单电机权重能否帮助机械臂另做对照。实物实验和正式外检均未启动，须分别获得授权。

[按 A/B/C 查历次证据与论文](experiments/r36/abc3_map.md) · [旧实验分项与复算](experiments/r36/README.md) · [每日记录](logs/daily/) · [P15 评分附件](https://github.com/kaiwen123-yang/ActuatorScope/releases/tag/d57-history-20261221) · [只读接续词](docs/17_并行执行提示词.md)

<details>
<summary>展开历次结果和原版入口。以下提到的“当前”“下一步”和权限均属于各自登记日</summary>

**[B 的专用 Transformer　用一次换向手算 Q、K、V](experiments/r36/abc3_b_case.md)** · [算法与物理耦合](experiments/r36/abc3_b_algorithm.md) · [学习目标和创新边界](experiments/r36/abc3_b_evaluation.md) · [研究接续规则](AGENTS.md)

AS-R36ABC3B1 是讨论稿。先用实际已经到达的反馈形成状态，预测新指令下的电流、传动轴矩和运动，再检验未见控制律及真实闭环价值。可手算的证据重权只作对账。事件记忆、动力学修正和专用结构仍须分别验证。项目保持暂停。

**[AS-R36ABC3D　一次电机换向，从发指令到预测再到闭环](experiments/r36/abc3_loop.md)** · [研究设计总览](experiments/r36/abc3_design.md) · [世界生成与更新](experiments/r36/abc3_worlds.md) · [峰值与双重干预](experiments/r36/abc3_control.md) · [实验方案](experiments/r36/abc3_protocol.md)

2026-12-22 讨论稿。先让 B 仅凭已到反馈和未来指令，独立生成电流、传动轴矩和负载运动。再接入未参与辨识的控制律，预报完整闭环，最后固定外层控制器检验换用 B 的实际价值。[五档分歧和峰值误拒](experiments/r36/abc3_evidence.md)保留为原因诊断。滚动参考整形与新的读写结构均为提案。开发、训练、仿真、正式外检与实物保持暂停。

**2026-12-22　单轴联合研究已暂停。** [本轮检查页](experiments/r36/abc2_review.md) · [60 项配对结果 CSV](experiments/r36/abc2_comparisons.csv) · [逐日记录](logs/daily/2026-12-22.md)

本轮全部离线模拟、训练与评分已结束。完整反馈预演有明确的平均控制收益。三种表示下，专用 Transformer 均未证明可以在六种过渡中稳定超过同表示强物理模型，并使电流和轴矩负担同时不升。分项结果见[整机分布](experiments/r36/b4_posterior.md)、[均值点](experiments/r36/b4_point.md)、[八个整机世界](experiments/r36/b4_cloud.md)、[相容限幅区间](experiments/r36/b4_interval.md)、[主动辨识全程](experiments/r36/b3_paid.md)和[一次干预后交回原策略](experiments/r36/b4_recourse.md)。

**[非同步变化的配对诊断](experiments/r36/b5_pairs.md)** · [整机更新协议](experiments/r36/b4_model.md) · [真实参数及未来噪声的诊断](experiments/r36/b3_privileged.md) · [连续分布核验](experiments/r36/b3_calibration.md)

非同步换载与漂移只完成同历史配对诊断。预留的新训练根未启动，正式外检和实物保持未启用。以下按各阶段的策略版本与样本范围阅读。

**[联合后验与首次控制分歧](experiments/r36/b3_disagreement.md)** · [连续世界生成](experiments/r36/b3_law.md) · [同史条件几何](experiments/r36/b3_geometry.md) · [主动辨识的全段核算](experiments/r36/b3_recovery.md)

已见两组各 2048 个模拟父。直接用联合后验替换原八世界均值，跟踪多 0.04303、0.01198 mrad，在固定未来命令的分解中，多数平均损失落在首处分歧之后。改为交回原策略重新规划后，首拍本身也能通过反馈改变后续命令。增加一次性交接规则后，物理和学习方法均能改善部分指标。六工况与负担同时检验仍未证明专用 Transformer 稳定领先。

**[持续反馈中的多次干预和 24 个读出模型](experiments/r36/b3_closed.md)** · [联合限幅与漂移方案](experiments/r36/b3_protocol.md)

两组开发模拟中，把未来的真实控制步骤放进物理预报可降低跟踪和负担。最坏差反复干预相对逐拍点拟合改善 1.31033、1.16794 mrad。相同反馈预演权限下，相对单点只改善 0.01540、−0.01153 mrad。保留点、均值、最坏差和低限幅四个对照。联合读出仍未稳定超过物理策略。

**[ABC2 接受还是等待的真实控制结果](experiments/r36/b2_clock.md)**

在已见的开发与校准池，专用表示选择时机相对物理首次合格策略平均改善 0.01896、0.01987 mrad，六种工况分别有四种、五种均值满足跟踪改善和八项负担不升。只用机电拟合和预报特征的前馈网络获得更大跟踪改善。尚无专用 Transformer 稳定领先的证据。

**[ABC2 十二拍持续更新](experiments/r36/b2_live.md)** · [机制和动作干预](experiments/r36/b2_suffix.md) · [多世界虚拟反馈](experiments/r36/b2_virtual.md) · [时机与专用学习器](experiments/r36/b2_timing.md) · [条件余量](experiments/r36/b2_wait_room.md)

已见两组各 2048 个模拟父。相容世界内让控制器接收自己产生的报文再重算，比逐拍点重拟合平均改善 1.08929 和 0.97455 mrad，八项负担均值下降。开发组仍有 538/12288 个条件至少一项升高。收益来自虚拟闭环控制，专用网络的稳定增量待检验。

**[ABC2 两个新根的固定复核](experiments/r36/b2_results.md)** · [程序及权重签收](experiments/r36/b2_registry.md) · [多拍接续](experiments/r36/b2_long_plan.md)

同一物理级联下，专用决策读出在两批各 2048 个模拟父的跟踪 RMS 多 0.01202 与 0.00958 mrad，八项零增负担条件未通过。保留两批反例。延伸的连续更新与多拍控制见上。

**[AS-R36ABC2 连续机电世界与控制判据](experiments/r36/b2_stable.md)** · [当前协议](experiments/r36/b2_protocol.md) · [强物理拟合](experiments/r36/b2_points.md) · [主动探测](experiments/r36/b2_probe.md) · [连续提议](experiments/r36/b2_worlds.md) · [新反馈](experiments/r36/b2_online.md) · [限幅相容区间](experiments/r36/b2_censoring.md) · [信息价值](experiments/r36/b2_bound.md)

从 1892602 启动新离线阶段。复位误差、换载、参数漂移与连续运行配对，电流及轴矩分别检查任务段、含辨识的全段峰值和 RMS。开发组的控制规则已有改进，专用网络相对强物理基线尚未获得稳定增益。反馈后按逐世界差值作双精度汇总，早期数值更正见当前报告。实物与正式封存仍未启用。

**[2026-12-22 单轴联合研究结论与复算](experiments/r36/abc_conclusion.md)** · [七变量信息分解与同史下界](experiments/r36/abc_orthogonal.md) · [连续十拍及反馈归因](experiments/r36/abc_closed.md) · [世界范围与抽样](experiments/r36/abc_lattice.md) · [直接物理拟合和自适应加权](experiments/r36/abc_adaptation.md)

AS-R36ABC1 已完成一轮离线仿真。相同历史下，参考修正越大，不能由原观测分开的内部限幅越可能改变控制。独立复位标定可降低大动作选案遗憾，但增加标定负担。十拍中使用反馈改善平均综合代价，峰值电流和轴矩略升。专用学习器相对稳健物理尚无稳定控制优势。继续保留后验均值与直接拟合对照，下一项优先检验标定与使用之间的初态、负载和时变失配。未接入实物或正式外检。

**[AS-R36ABC1 首轮结果](experiments/r36/abc_frozen.md)** · [单轴信息价值](experiments/r36/abc_value.md) · [24 个模型与复算](experiments/r36/abc_finite.md) · [连续变化补充登记](experiments/r36/abc_support_plan.md)

已进入离线开发。合成单轴 32 个世界，两个新根各 4,096 父。完整联合版的动作代价差预测比稳健物理更准，实际选案收益区间仍含零。一次新反馈对两者均有帮助。支撑覆盖和物理加权的后续对照见上。尚未进入实物或正式外检。以下方案的开发状态按各自登记日期阅读。

**[下一阶段联合研究方案 · AS-R36ABC1](experiments/r36/abc_design.md)** · [B 的世界生成与新反馈更新](experiments/r36/abc_worlds.md) · [训练、干预与闭环验收](experiments/r36/abc_protocol.md)

2026-12-22 方案登记时限于讨论。以 B 为核心，A 识别有限历史中的有效证据及剩余歧义，B 生成相容的整机解释并从同一切点推演，C 通过机制与动作双重干预学习，并在相同控制器下检验整段控制增量。先看单轴信息价值与多解必要性，再验证六轴组合。跨设备权重迁移单列。原 R36B 冻结文件与实验记录保留，实际实现范围见单轴联合研究结论。

**[2026-12-22 阶段审查 · AS-R36REV1](experiments/r36/science_review.md)** · [E26J 十秒牵引](experiments/r36/e26_reserve.md) · [动作差与控制归因](experiments/r36/review_effects.json)

当前要检验的是有限反馈能否支持对未执行控制的运动、受力与电流差异作出可靠判断，并改善闭环。AK60-6 用于分离机电机制，PiPER-H 用于验证多关节组合。T5/T6 单列检验加入 AK 实测数据的增量。

E26 已有六轴合成仿真。新根 96 个系统，加退出余量的六轴 B 比单方向多 0.691 N，GN3 也能从换姿得到 0.824 N。固定六轴控制器时，B 相对 GN3 的差为 +0.216 N，区间含零。未证实专用结构的稳定独立收益。阶段 2、3 和 6a 的离线验证仍有缺项。审查中的下一轮建议没有更改冻结协议、试验权限或外检状态。

**[固定算法与阶段](RESEARCH.md) · [开发进展及复算](experiments/r36/README.md) · [源域与迁移判据](docs/58_AK60-6到PiPER-H迁移验证.md)**

**[2026-12-22 E20–E25 当时判决与接续](experiments/r36/e20_summary.md) · [独立复核](experiments/r36/e20_recheck.md) · [六轴双侧方程](experiments/r36/e21_arm.md) · [六维协同分配](experiments/r36/e25_allocation.md) · [今日记录](logs/daily/2026-12-22.md)**

E26 之前，阶段 2、3 和 6a 的离线开发推进到 E20F / E25R。单轴把受力起点、幅度、卸载时刻和两项机电偏差共同纳入筛选。新根 4,096 父、同 17 案参照下，动作改变率 9.17%，平均遗憾 0.26721 降至 0.22528 mrad 等价。这一批网格上没有观察到峰值上升，未证明连续域保护。

六轴已把独立电驱与弹性传动接入一个多体动力学系统。新根带载 128 父，允许使用每轴剩余合成容量的 5% 时，单方向改变 34 父，六维改变 78 父。要求每一轴峰值都不升时改动为零。下一项在整臂仿真标定不确定性并检验逐轴负担与卸载。未验证真实可牵引力、电流限额或热边界。新实物、受力交互与正式外检仍须另行安排。

[前期 E0–E19](experiments/r36/e_summary.md) · [单轴测点加权](experiments/r36/e_retest.md) · [AK 首块迁移](experiments/r36/e_holdfamily.md) · [持续时间反例](experiments/r36/e_grid.md)。新六轴结果没有把 AK 参数移交给 PiPER-H，也未证明专用 Transformer 普遍领先。

[上轮 D 系列](experiments/r36/revision.md) · [轨迹与峰值双输出](experiments/r36/tworeads.md) · [AK 同机换波形](experiments/r36/wave.md) · [H 短时电流跨运动族](experiments/r36/samehorizon.md)。下方保留原始登记与历史判决。

**Control-oriented neural actuator identification and sim-to-real validation**

研究执行器在负载、速度和频率变化时的动力学，尤其关注时延、摩擦、限幅和恢复。目标是根据可获得的历史测量和后续指令，预测输出轴响应，以及仿真控制器移到实机后会出现多大偏差。

## 设计登记　AS-R36B · 2026-12-21

**[研究总纲与阶段任务](docs/53_B阶段研究总纲.md)** · **[异构执行器与可组合机电世界模型](docs/57_异构执行器与可组合机电世界模型.md)** · **[AK60-6 到 PiPER-H 的迁移验证](docs/58_AK60-6到PiPER-H迁移验证.md)**

从第一版就让同一套执行器建模方法适配不同硬件。A 从有限反馈恢复设备、负载和动态状态。B 共享机电时序主干，逐轴重建传感、驱动和传动参数，通过关节轴矩与速度连接单轴负载或六轴机械臂。C 用整段后果优化运动、受力和全臂牵引，同时跟踪最吃力关节和外力感知能力。

**原迁移分支的比较。** 此项不再作为主问题。 在同一份目标标定数据、同样的计算预算和同一个控制器下，对比不含 AK 实测的 T5 和含 AK 实测的 T6。先预报两种姿态方案的负担差，再在独立实物区组检验控制。共用方程、迁移权重、节省标定与提高控制性能分别判决。

[单轴换向算例](docs/54_AK60-6换向与控制算例.md) · [B 的七层计算与结构反证](docs/55_机电耦合Transformer与结构审查.md) · [六轴牵引与受限阻力交互](docs/56_PiPER-H全臂牵引与受限交互.md)

**登记时仅完成研究方案。** 新结构、T0–T7 和双平台确认尚未实施，当时完成的主实验是 P33。原版规定从 [53 的阶段 0](docs/53_B阶段研究总纲.md) 开始，先核对双平台测点、数据来源、标定预算和控制收益空间。历史报告保留原始判决。

## 历史研究结论　2026-12-21

**[P33 六项结论和研究取舍](docs/45_P33耦合辨识与六拍风险.md)** · [结果图](results/p33_overview.svg) · [复算入口](tools/p33_verify.py)　机械更新改善了动作差预测，联合版未获得稳定控制收益。受限六拍把大额退步工况从 27/1,024 降至 11/1,024，首批传动偏移仍有尾部反例。保留仅学权重对照，尚未实机验证。

<details>
<summary>P33 预先登记、分组比较、反例和独立复核</summary>

**[P33 风险预算与独立复核](experiments/phase1/p33_veto.md)** · [异步计时](experiments/phase1/p33_timing.md)　受限规则使四组大额退步父数由 27 降为 11，独立复核两个组通过，首批偏移组尾部仍弱于未筛选六拍。

**[P33 实录校正](experiments/phase1/p33_real.md)**　十面板中 23/24 项位置预测改善。扫频与多正弦 Iq RMS 分别降低 26.79% 和 27.98%，后者高值漏报由 8/19 增至 10/19。

**[P33 连续误差与第 110 父](experiments/phase1/p33_state.md)**　同前缀中有 897 个点出现动作差更准、选案损失更高。该反例的主要退步可随历史重建状态转移，整组不能统一归因。

**[P33 物理梯度和分组训练](experiments/phase1/p33_gradient.md)**　偏移组动作差 RMS 下降 0.77%，控制代价却增加 0.0646。机械更新再现主要预测收益。另行登记[风险与状态校正复核](experiments/phase1/p33_repeat_plan.md)。

**[P33 追加风险预算](experiments/phase1/p33_budget_plan.md)**　原校准目标放行全部 4,028 次提议。保留该结果，按已见校准工况单列大额退步限制和同数量对照。

**[P33 六项预先登记](experiments/phase1/p33_protocol.md)**　分开检验物理导数、连续状态和六拍干预的尾部风险。已见第 110 父用于解释，新根用于开发验收。

</details>

**[P32 六项结论、适用范围和下一步](docs/44_P32慢快控制与联合辨识.md)** · [结果图](results/p32_overview.svg) · [复算](tools/p32_verify.py)　六拍在两批新工况复现小幅平均收益，独立复核的最差 13 个工况均值仍上升。联合辨识未稳定胜出，保留仅学权重对照。慢进程可独立更新，144 次同段交接有 10 次超期。尚未实机验证。

<details>
<summary>P32 实验登记、逐项对照和反例</summary>

**[P32 首次分歧复演](experiments/phase1/p32_first.md)**　三套世界中 38,158 条发生改案的轨迹全部复现。联合与仅学权重各自交换第一次不同的动作，最坏工况仍有明显后续损失。

**[P32 20 ms 独立复核](experiments/phase1/p32_replica.md)** · [平均与尾部结果图](results/p32_overview.svg)　六拍平均代价降幅 0.059% 和 0.161%，两个最差 13 父均值均变差。联合六拍在两个新组的三个种子上都未超过仅学权重。

**[P32 滚动控制、慢快分离与时序](experiments/phase1/p32_execution.md)**　17 ms 联合相对仅学权重的合并代价差 +0.0251，偏移 −0.0163，均未证明改善。144 次同段状态交接均完成，10 次切换超期。

**[P32 追加复核方案](experiments/phase1/p32_replica_plan.md)**　原开发组中，20 ms 六拍读出两组均值与尾部有改善，一个种子方向相反。冻结模型后独立复核，原 17 ms 主判决不变。

**[P32 联合训练与执行一致性](experiments/phase1/p32_train.md)**　重新训练六份世界模型、九份动作价值读出。重载与偏移组的候选动作差改善，标称组未获改善。448 个强制分叉复演通过，整段价值仍有坏换案。

**[P32 追加诊断](experiments/phase1/p32_extra_plan.md)**　已见 17 ms 主组和首轮时序，登记权重与物理参数交叉替换、超期保持和同一历史的状态追赶。

**[P32 真实记录回放](experiments/phase1/p32_real.md)**　保持末两帧后 19 项公开驱动峰值 MAE 有 13 项上升，按同样滞后重拟合只有 4 项比未重拟合改善。

**[P32 六项登记](experiments/phase1/p32_protocol.md)**　固定慢辨识与快速控制交接、17/20 ms 节拍、三种价值时域、仅学权重和联合回写的公平比较。

</details>

**[P31 六项结果、反例和下一步](docs/43_P31多步价值与实时性.md)** · [结果图](results/p31_summary.svg) · [复算](tools/p31_verify.py)　三负载仿真中三目标基线比只跟踪的平均峰值 Iq 和轴矩低 2.71%、4.44%。保留三目标基线，精简风险头继续验证。未通过跨工况升级与 17 ms 实时性要求。

**[P31 收包与超期对照](experiments/phase1/p31_clock.md)**　重载加脉冲下，按后测超期记录保持指令，精简风险头平均代价增加 0.485，超过其在理想时序下约 0.189 的改善。

**[P31 新重载复核](experiments/phase1/p31_confirm.md)**　精简风险头在新重载及突加外载平均改善 0.120% 和 0.111%，最差 13 个工况均值仍恶化。

**[P31 实时性审计](experiments/phase1/p31_timing.md)**　后测保留状态单拍中位 1.05 ms、P99 24.54 ms。按实际反馈间隔定周期回放有 89/864 拍超期，目前不能保证 17 ms。

**[P31 不同负载下的滚动结果](experiments/phase1/p31_load.md)**　三拍风险读出实际介入约 19%–29%，轻载和基准工况小幅改善，重载与偏移组未确认全面获益。

**[P31 三拍学习](experiments/phase1/p31_forks.md)**　独立诊断组换案 25.75%，三拍遗憾降低 29.61%。首拍模型仍全部回退。这个分叉结果不等价于全程闭环收益。

**[P31 实测与公开通道](experiments/phase1/p31_real.md)**　现有 AK60 应用时钟按 17 ms 读取约 15% 会重复使用上一条反馈。加入历史辅助量后，19 项驱动峰值预报中 15 项 MAE 降低。

**[P31 预先登记](experiments/phase1/p31_protocol.md)**　在不同惯量和传动条件下检验三拍换案损失、跟踪与电流轴矩，并实测 D57 每拍延时。

**[P30 六项结果与复查图](docs/42_P30滚动控制与风险校准.md)** · [离线入口](tools/p30_predict.py) · [综合核验](tools/p30_verify.py)　风险网络在常规组完全回退。两批新父 17 ms 滚动仿真中，计入电流和饱和后平均峰值 Iq 下降 3.34%、3.35%，少数工况仍恶化。

**[P30 两组复核](experiments/phase1/p30_repeat.md)**　固定代价系数后，短反馈年龄下两组模拟平均峰值电流分别降低 3.34%、3.35%。直接学习 21 对动作仍选择回退。

**[P30 多拍滚动仿真](experiments/phase1/p30_roll.md)**　17 ms 重选比只选首拍跟踪误差低 3.40%，峰值电流升高。独立追加组将电流和饱和计入代价后峰值降低 3.06%，仍有反例。

**[P30 预测与选案分离](experiments/phase1/p30_policy.md)**　常规风险规则选择全部回退，稀疏换案未改善。更新解释覆盖未稳定获益。

**[P30 峰值与幅度标定](experiments/phase1/p30_real.md)**　AK60 目标波形标定减少漏报，同时明显增加误报。公开面板逐支法标定后 23/24 项误差下降，召回率也下降。

**[P30 试验登记](experiments/phase1/p30_protocol.md)**　固定预测分支，独立校准小分差换案风险，并检验多次重选和实测反馈。

**[P29 六项结论、对照图与验收边界](docs/41_P29逐世界计价与联合训练.md)** · [单条离线预测](tools/p29_predict.py) · [综合复核](tools/p29_verify.py)　追加四批中，P28 逐世界计价降低选案遗憾 7.44%，P29 联合预测相对同损失投票降低动作差 0.66%。联合版仍未胜过投票的选案表现，尚未达到部署条件。

**[P29 冻结复核](experiments/phase1/p29_recheck.md)**　追加 1,024 个独立常规模拟父，逐世界计价使遗憾降低 7.44%，联合训练使动作差降低 0.66%。两项校正区间低于零，联合对投票的选案收益未成立。

**[P29 多物理解释与价值训练](experiments/phase1/p29_joint.md)**　两批常规联合预测误差分别降低 1.35%、0.41%，第二批配对区间仍跨零。保留负结果并追加独立复核。

**[P29 逐世界计价与共同续策](experiments/phase1/p29_prices.md)**　冻结 P28 后两批常规遗憾分别下降 6.50%、11.65%，第一批区间跨零。首 17 ms 之后更换续策会改变首拍的价值。

**[P29 实测与公开数据](experiments/phase1/p29_real.md)**　AK60 遮掉末两帧会增加跨波形电流误差。10 个公开面板逐支计算运动幅度后 24 个划分的绝对误差均上升，召回提高同时误报也增多。

**[P29 试验登记](experiments/phase1/p29_protocol.md)**　固定 P28 逐世界代价的两根主比较。另查未见动作与传动条件、共同反馈续策、动作影响筛选和控制价值训练。

**[P28 六项结论与后续取舍](docs/40_P28多假设与动作价值.md)** · [单条离线推理](tools/p28_predict.py) · [公开表复核](tools/p28_verify.py)　联合训练主对照未通过。两批追加仿真中，保持同一预测和门控，逐世界计算成本后再加权，常规选案遗憾降低 10.10% 和 8.75%。属于事后诊断，尚无闭环或实机安全结论。

**[P28 追加复查](experiments/phase1/p28_follow.md)**　从 1,024 步投票出发再训练 256 步，连续修正仍没有稳定领先。新增两根逐条分歧规则减少约 6.7% 常规选案遗憾，第一根区间跨零。

**[P28 八世界与候选风险](experiments/phase1/p28_results.md)**　新两批常规下分阶段训练比同候选投票多 0.0638 和 0.0608 mrad。风险规则平均遗憾下降但区间跨零，追加复核单条世界分歧规则。

**[P28 AK60 实测复算](experiments/phase1/p28_ak.md)**　71,794 个正常状态帧，另计 94 条失能回执。单加收包时间没有稳定优势，人工遮挡增强对部分电流预报有益。

**[P28 新激励和公开数据重训](experiments/phase1/p28_external.md)**　未见组合的四项辨识率 22.46%。同时移除两项限幅并重训后，24 个公开划分仅 9 个变差，冻结后直接去掉时为 24 个。

**[P28 六项工作与验收规则](experiments/phase1/p28_protocol.md)**　登记了两个新模拟开发根。主问题是互补物理解释与分阶段更新能否超过同候选投票，并在控制换案次数后减少高代价误选。

**[第三阶段当前结论与 P28 建议](docs/39_耦合辨识与联合回写复盘.md)** · [离线预测](tools/p27_predict.py) · [完整复核](tools/p27_verify.py)　限幅与动作敏感性已接入神经物理预测，99 份有效新拟合、35 张复算表。两批主对照均未稳定超过只学权重。保留投票基线，优先解决候选解释不足和小差距下的高代价误选。

**[混合采样率校正](experiments/phase1/p27_mixed.md)**　稀疏视图四项同时命中率恢复到 8.12%、7.75%，常规下降。附加辨识分数仍不宜直接修改已有权重。

**[普通历史与七案验证](experiments/phase1/p27_natural.md)**　事件版四项命中率降至 18.23%、19.86%。仅以常规反馈训练时两组稀疏命中率约 1%，直接重分权重使动作差退步。

**[公开数据的两对驱动干预](experiments/phase1/p27_public.md)**　10 个面板、24 个划分。冻结权重后去除两项限幅，24 项误差均值都升高。原驱动模型只在 7 项优于直接读出。

**[等行程激励与联合辨识](experiments/phase1/p27_order.md)**　独立开发根 27122104，四项档位同时正确率从普通 Transformer 的 22.97% 到 38.96%，相对仅响应增加 3.18 个百分点。

**[P27 固定新投票后的修正方向](experiments/phase1/p27_direction.md)**　冻结分支的物理更新重复改善动作差 0.20%–0.44%。错配动作门控影响很小，绝对角尾部与选案仍需单独控制。

**[P27 追加复查](experiments/phase1/p27_follow.md)**　新 256 父，锁定旧投票的动作差小收益重复。相对新投票常规选案遗憾多 0.0255 mrad，未通过。

**[P27 两对机制的辨识与切换分析](experiments/phase1/p27_excitation.md)**　小幅波动改善整体滞后预报，但不能有效区分限幅。放大最强的三组历史中，93%–98% 的线性估计超过实际重演变化十倍。

**[P27 主对照及激活分层](experiments/phase1/p27_results.md)**　24 个末步、两视图、20 项预测与干预。常规联合版 7.9137 mrad，对匹配投票多 0.0140，粗观测多 0.0290，均未确立优势。加速度限制漏报较多，候选间读出差异很小。

**[P27 冻结权重复查安排](experiments/phase1/p27_confirmation_plan.md)**　主根 27122101 中联合版相对四解释改善 4.58%，相对匹配投票多 0.0140 mrad。锁定旧投票有小幅增益，单列新根复查。

**[P27 回写为什么打平](experiments/phase1/p27_cross.md)**　冻结旧模型交叉替换。粗反馈中权重变化先增加 0.0520 mrad，连续回写追回 0.0308 mrad。三种视图中约 36%–41% 的局部线性估计超过实际有限更新十倍。

**[P27 联合可辨识性与候选敏感性](experiments/phase1/p27_protocol.md)**　先区分后验和连续回写的贡献，再将实际激励与候选的因果敏感性加入历史查询。新 256 父开发根和匹配投票对照已登记，尚未评分。

**[第三阶段联合训练与验收](docs/38_第三阶段联合训练与验收.md)** · [单条离线推理](tools/p26_predict.py) · [完整复核](tools/p26_verify.py)　联合训练、驱动辨识与物理推演已运行。四遍联合模型对四解释基线在第二、第三个常规根改善 5.02%、5.87%，差异未稳定超过同预算投票，10% 门槛未过。暂缓部署。

**[P26 联合档位和预测证据](experiments/phase1/p26_identification.md)**　第三个 256 父根上，联合分类降低时延和限幅误判，滤波估计变差，四项完全命中仅 13.75%。长训练联合回写比 grid 改善 5.87%，与同预算投票差异区间跨零。保留识别失败和控制反例。

**[P26 四遍训练和稀疏复查](experiments/phase1/p26_repeat.md)**　另一批 256 父上，分支梯度版常规和稀疏反馈分别改善 4.34% 和 4.94%。四遍交互版稀疏改善 6.58%，仍未超过同预算投票的配对判据。下一项只用已到达历史复查驱动联合档位。

**[公开数据开发实验](experiments/phase1/p26_public.md)**　D57 使用已有公开原件，10 面板 24 个划分共 330 份新拟合。对齐 P11 训练设置后，简化驱动结构仅 7/24 胜匹配直接读出。五档温度结果用于摩擦机制研究，不作为 AK60 转矩真值。

**[P26 新模拟父上的联合辨识](experiments/phase1/p26_results.md)**　主模型平均动作差误差比 grid 低 2.43%，未过 10%。只改权重为 5.17%，分支梯度对照为 5.41%，后两者差异区间跨零。[新根复查计划](experiments/phase1/p26_repeat_plan.md)已冻结。

**[可训练的神经物理状态重演](experiments/phase1/p26_training.md)**　完成 15 份预设训练及 3 份梯度对照。每次回写连续参数后重新积分，时延按离散解释学习。尚需新父评分。

**[P26 第三阶段联合训练方案](experiments/phase1/p26_protocol.md)**　建立四种时延假设，联合辨识滤波和两项限幅。通过物理重演误差训练，与只改组合权重和相同预算的低阶方法比较。已登记，结果待复核。

**[当前阶段、创新缺口和下一步](docs/37_当前阶段与实验顺序.md)** · [P25 回写干预与公开数据](experiments/phase1/p25_results.md) · [单电机 GRU](experiments/phase1/p24_gru.md) · [多数据集归档](experiments/phase1/h08_public_archive.md)

D57 已将网络估计写回四个物理假设，重演已发指令并重建 19 维内部状态。新 256 模拟父上，物理混合的动作差误差 8.905 mrad，冻结网络全量回写 10.283。仅修改加速度上限就达到 10.068。最小推演流程已贯通，效果不合格。先验证驱动参数联合辨识、重演轨迹监督和单台同前史配对。未证明实物轴矩精度、专用注意力优势或闭环迁移。


**[研究进展、创新判断与下一步](docs/35_研究进展与下一步.md)** · [事件 1–127](docs/18_全量事件索引.md) · [128–235](docs/28_P08R至P17事件索引.md) · [236–277](docs/36_P17Z至P24事件索引.md) · [每日日志](logs/daily/2026-12-20.md)

**[P24 单电机 GRU 与早期 P18 补录](experiments/phase1/p24_gru.md)**　36 份 GRU 和 4 组二阶对照已复算。同台跨波形角反馈 RMS 比指令 FIR 低 4.47% 和 8.54%，两方向第十帧均未优于只给命令的 GRU。仅为开发记录。[P25](experiments/phase1/p25_plan.md)开始检验参数回写与物理状态重建。

**[只有一台 AK60 时的替代实验方案](experiments/phase1/h07_single_motor.md)**　原空载装置做动作差可行性试验，PACE 等公开记录另测跨负载及传感器问题。初步方案不要求新购硬件。外部记录不能验证这台 AK60 的带载精度。

**[公开数据归档与离线复核](experiments/phase1/h08_public_archive.md)**　主面板 995 个记录单元的输入和划分已从本地原始文件逐字节复现。NAD 有一组 Franka 跨训练与测试重复，按内容分组时单列。原始数据保留在指定归档盘。

单台 AK60 已完成空载动态采集及跨波形反馈预报。下一阶段的主问题是，哪些内部机制虽能解释已收历史，却会把不同指令的效果或排序预测错。并行推进真实配对、跨日重复、独立参照和模拟状态生成的训练。新模拟结果不支持扩大当前网络或继续只调一个缩放系数。仍未证明专用 Transformer 优于强基线，未完成实机负载角、轴矩和闭环迁移验证。

**[P24 四世界重加权复查](experiments/phase1/p24_worlds.md)**　仅校准 465–1,185 参数的共享打分器，完成 27 份拟合。带动作信息的版本在校准组降 13.69%，在已开新组反而增 5.93%。没有兑现事后界限。保留物理基线，暂停扩大现有打分器。

**[P24 现有修正的上限与选案代价](experiments/phase1/p24_results.md)**　新 256 个 L2 模拟开发父上，物理混合 7.475 mrad，P22 完整版 7.581，末段校准后 7.479。即使逐段读真值后缩放现有修正，最多改善 2.93%，低于 10% 目标。四世界事后最优凸组合有 26.49% 空间，只用事前信息的检验见上方复查。四世界均赞成才换动作减少受损段，但平均遗憾增加 0.129 mrad。停止单一缩放路线，保留物理基线。

**[P24 速度一致性复查](experiments/phase1/p24_velocity.md)**　同号加 5 ERPM 在多圈、扫频、多正弦的 200 ms 局部窗口均缩小积分差，却增大六段往返波形的整段净位移差。原始反馈保留，未给驱动或控制器应用补偿。

**[AK60 低速跨圈实测](experiments/phase1/p23_turns.md)** · [六次过界](results/p23_boundaries.csv) · [速度积分](results/p23_integral.csv)　空载正、反、正各两圈。驱动位置反馈连续跨过 360° 和 720°，未出现模 360° 回绕。半格修正在两圈净位移上有效，扫频和多正弦的净位移误差却增大。未验证独立角度精度或更多圈数下的计数范围。

**[P24 跨波形预报](experiments/phase1/p24_wave.md)**　空载实测。用多正弦预报扫频、用扫频预报多正弦，第三轮十帧角度反馈的指令 FIR 误差分别为 0.03594°、0.03806°。三路历史改善 Iq 预报，角度收益随波形而变。没有独立轴矩或成对的反事实真值。

**[AK60 对数扫频与七频多正弦](experiments/phase1/p23_band.md)** · [分段结果](results/p23_band_windows.csv) · [扫频](results/p23_chirp.csv) · [多正弦](results/p23_tones.csv)　同台空载实测 0.10 至 2.00 Hz，各完成三轮。1.6 和 2.0 Hz 的多正弦分量小于一个位置计数，不能据此判定机械带宽。

**[P24 速度反馈的增量与未见档位](experiments/phase1/p24_bench.md)**　已知速度档位时，模板对 36 个短程的第 11–20 帧位置反馈误差为零。留出 50 档后从其他两档内插，误差为 0.0483°。同幅、变幅连续换向保留已发目标和位置后，加入速度使三轮合并的后十帧角度误差降低 8.13%、4.25%。同台同晚的离线诊断，未证明负载角精度或模型结构优势。

**[P24 单轴算法检验计划](experiments/phase1/p24_protocol.md)**　实物速度消融及三种模拟视图的方向检验已完成。沿用物理混合主对照，暂停扩大网络。实机已进入空载动态采集，以下旧阶段的权限与结论按当时条件理解。

**[AK60 空载四种运动重录三轮](experiments/phase1/p22d_repeats.md)** · [逐轮汇总](results/p22d_rounds.csv) · [分档到达时间](results/p22d_timing.csv)　2026-12-20 完成 84/84 个控制窗口，含 3 段复位。连续往返的 108 个单程均触及或越过目标。短程 36 次正向试验在请求后 200 ms 截止前的最后位置读数相同，速度可区分三档。首轮中间有停顿，三轮来自同一台、同一晚。未验证跨日、加载和独立轴矩。

**[AK60 首次空载动态实测](experiments/phase1/p22d_dynamics.md)** · [42 项通道核验](experiments/phase1/p22d_channels.csv) · [当日日志](logs/daily/2026-12-20.md)　2026-12-20 已完成短程重复、30° 单向和连续三档往返 12 次，保留首次单帧提前停车及两次流程中断。5,838 个控制记录事件与 CAN 日志逐条匹配。一台空载模组的反馈，未测独立负载角或轴矩。

**[先前 AK60 静态接收实测](experiments/phase1/p22_ak60_rx.md)** · [验货流程](docs/33_AK60首次计量与采集.md)　NX 用 can1 收到 ID 104 的伺服周期反馈。1 Mbps，约 50 Hz，3,753 条状态帧故障字段均为零。该阶段没有主动运动。

## 历史阶段入口

[双盘开发与离线复算](docs/双盘开发与离线复算.md) · [操作脚本](tools/portable.py)　进入当前仓库后运行 `python -B tools/portable.py status`。只有随身盘时，可读取研究记录，在本地提交并复算已携带的开发数据。

**[NX 驱动与实机记录](docs/34_NX常驻与实机记录.md)**　已安装 peak_usb、配置设备接入服务并留存环境快照，未重启复验。实测到达间隔已用于 D57 仿真敏感性分析，该页只覆盖静态接收，后续运动见上方三轮实测。

**[P22 结果及复算](experiments/phase1/p22_results.md)** · [实验登记](experiments/phase1/p22_protocol.md) · [训练与现场日志](logs/daily/2026-12-20.md)　D57 完成 27 份新模型训练及三种观测密度评分。新 256 个 L2 模拟父上，正常观测的完整引导版相对纯物理混合多 0.1314 mrad。惯量和延迟估计较上轮改善，仍未超过物理先验。保持物理基线，重点复查错误修正。

**[第二阶段 P21 结论与复算](docs/32_P21可辨识性引导实验与接续.md)** · [交互查看消融](docs/P21可辨识性引导消融.html) · [事前登记](experiments/phase1/p21_protocol.md) · [当日日志](logs/daily/2026-12-20.md)　2026-12-20 在 D57 完成 132 份训练，未设实时截止。L1、L2、L3b、L4a 混合开发组上，引导 Transformer 的动作差误差比同信息融合低 2.09%，未达到 10% 目标。相对 GRU 和物理混合均未确立优势。

[主结果](experiments/phase1/p21_main.md) · [留出整层](experiments/phase1/p21_transfer.md) · [门控与偏置](experiments/phase1/p21_gate.md) · [物理投票](experiments/phase1/p21_vote.md) · [另一批父组](experiments/phase1/p21_shift.md)　按机制控制修正幅度值得保留。留层优势不稳定，另一批 L2 的两种摩擦下均落后于物理混合。下一步优先确认实际可观测量和重复误差，并行检查证据不足时怎样回到物理预测。P21 本身没有实机或神经闭环验证。

**[MATLAB 四层仿真交付](docs/31_MATLAB单电机仿真交付.md)** · [一键示例 P20_AK60.m](matlab/P20_AK60.m) · [运行结果](experiments/phase1/p20_results.md) · [AK60 的 28 项标注](experiments/phase1/p20_ak60_channels.csv)　L1–L4 和 L0 刚性参照已运行。L4 包含 PMSM、离散 FOC、平均逆变器及小批开关级机电闭环。主批次每档 14,336 条路径。没有连接样机或开展 L5。

**[第一阶段交付与模型选择](docs/30_单电机基准交付与模型选择.md)** · [交互查看单、双、三惯量](docs/P19单电机模型阶次对照.html) · [统一数据集与复算](experiments/phase1/p19_dataset.md)　已完成单电机离线基准。双惯量为当前主模型，刚性与三惯量用于阶次对照。P19 只完成仿真基准，后续训练见 P21。

**P19-RK4-64-v1**　1,536 个不同模拟父、100,352 条候选轨迹。MATLAB 和 C++ 全量复核通过。64→128 子步有 1 条量化边界样本超诊断阈值，0 次最优案变化。[模型阶次与原始超限记录](experiments/phase1/p19_order.md) · [实验登记](experiments/phase1/p19_protocol.md) · [每日日志](logs/daily/2026-12-20.md)

**[联合算法主线](docs/29_单电机世界模型研究方案.md)**　根据物理参数的可辨识性，决定神经网络应该读取什么历史信息，保留哪些可能的内部动力学状态，并根据不同控制动作对这些隐藏状态的敏感程度，自主预测未来电流、力矩和运动响应。

**[P18 单电机算法登记](experiments/phase1/p18_protocol.md)**　2026-12-20 已确认 AK60-6 V3.0 KV80 模组和线束到货。优先开发单轴算法，登记时电源与调试器尚在选型。后续已通过 NX 采集实机数据，PiPER-H 与实时压缩仍后置。

**[P17 研究复盘与下一阶段](docs/27_P17研究结论与下一阶段.md)** · [十个极端案例的离线轨迹复演](docs/P17闭环误差复演.html) · [事件 1–127](docs/18_全量事件索引.md) · [事件 128–235](docs/28_P08R至P17事件索引.md) · [每日日志](logs/daily/2026-12-20.md)

**[P17 固定切换的新 512 父复查](experiments/phase1/p17_repeat.md)**　最近历史残差不超过 GN4 的 1/4 时整段采用联合辨识，原工况与双偏移平均跟踪改善 0.510、0.488 mrad，受损父组上界 8.48%、7.81%。仅在本次模拟总体判据下成立，T1 和 T4 分任务风险仍未解决。

**[P17 四工况、神经读出和失败反例](experiments/phase1/p17_shift.md)**　同 256 个开发父的原工况、增惯量、增摩擦和双偏移均保留平均改善。卷积读出更准地识别时延，直接接入世界权重后未进一步改善闭环。起点按历史残差选择整段控制器进入新开发复查。

**[P17 新验证与旧模型配对](experiments/phase1/p17_control.md)** · [七路算法](experiments/phase1/p17_drive.md)　联合辨识驱动时延、滤波、限速和限加速度，在 256 个模拟验证父上相对 GN4 降低动作差误差 39.6%，闭环跟踪改善 0.876 mrad（0.55%）。38/256 父至少一段额外损失超过 1 mrad，风险目标未达。采用已知模拟档位先验，无硬件或网络结构优势结论。

**[P17 指令生效与控制实验](experiments/phase1/p17_protocol.md)** · [分层诊断](experiments/phase1/p17_lag.md)　复查 768 段，17 ms 内驱动已接收不同指令的有 768 段，限速后目标速度不同的有 299 段，最终收到可区分回包的有 67 段。暂停计算截止和 NX 适配，保留原 17 ms 因果控制时序。

**[P16 复查结论与接续](experiments/phase1/p16_recheck.md)** · [启动方案](experiments/phase1/p16_protocol.md) · [33 项对照](experiments/phase1/p16_design.csv) · [算法](experiments/phase1/p16_model.md) · [数据与判据](experiments/phase1/p16_validation.md) · [P15 交接](experiments/phase1/p16_start.md)

另外 96 个模拟父组上，预测反馈相对等搜索无新测量的平均跟踪差为 +0.061 mrad，95% 区间跨零。与错配反馈的 768 段首拍选择相同。17 ms 内仅有 67 段的有效回包可区分动作。按登记停止扩大当前方案，保留负结果。优先研究指令处理与可见信息的延迟。

**[C 组首批 32 父反馈推演](experiments/phase1/p16_shadow.md)**　同预算下预测反馈比无新测量平均降低 0.192 mrad，与错配反馈、原 GN4 的差值区间跨零。首 17 ms 的有效反馈仅在 17/256 段可区分动作。此结果为先导，未与后续 96 父合并。

**[A/B 离线复算与 43,008 个单拍干预](experiments/phase1/p16_ab.md)**　完成八遍模型和物理对照 61,440 个原生选择核对。增载增摩擦组中，1.44M 相对 GN4 的静态遗憾少 0.380 mrad，其中 0.267 来自首段确定后的尾段。只改第一拍、后续交回 GN4 时，两种容量均未获稳定改善。

**[P15 模型容量、隐状态与闭环收益](docs/26_P15模型容量与闭环研究结果.md)** · **[离线交互页](docs/P15模型规模与反事实预测.html)** · [四世界推演](experiments/phase1/p15_world.md) · [训练量对照](experiments/phase1/p15_exposure.md) · [128 组闭环复查](experiments/phase1/p15_replay.md) · [指令通道辨识](experiments/phase1/p15_drive.md)

P15 以 1.44M 为参照，实训 0.10M 至 14.40M 五档模型。用 4,096 个模拟训练组训练八遍后，在 128 个新开发组上，1.44M 和 14.4M ForkFormer 的闭环跟踪误差分别比 GN4-49 低 0.272 和 0.407 mrad。14.4M 相对同规模普通 Transformer 和 GRU 的差值区间仍跨零。收益集中于第一类任务，部分回合出现高代价误选。下一步保留两档容量，重点检验驱动时延、滤波和限幅的辨识能否减少这些误选。

在干净副本运行 `python -B tools/p15_verify.py --jobs 6` 可复核公开结果。P15 是不设计算截止时间的闭环仿真。实时对照仍见 P14。正式留出保持隔离，未操作单电机、PiPER-H 或 NX。

<details>
<summary>P14 实时闭环与交互页</summary>

**[P14 实时闭环结果与接续](docs/24_P14实时闭环结果与接续.md)** · **[离线交互页](docs/P14实时闭环对照.html)** · [逐拍干预](experiments/phase1/p14_cause.md) · [轻量读出](experiments/phase1/p14_lite.md) · [真实反馈重训](experiments/phase1/p14_refit.md) · [完整输入预计算](experiments/phase1/p14_cache.md) · [独立时钟](experiments/phase1/p14_clock.md) · [风险](experiments/phase1/p14_risk.md)

P14 以 GN4-49、同头普通 Transformer 和 GRU 为对照，已完成 42 份末步训练与 270,336 个主机模拟时钟决策。保留 200 槽观测、预计算已承诺指令的响应后，轻量主模型与 GN4 各有 3,004/3,072 拍主解按时。实际跟踪差的区间跨零。提前冻结辨识虽能提高及时率，却增加了跟踪误差。继续保留 GN4-49 和 200 槽对照，不据此宣布实物或结构优势。

在干净工作副本运行 `python -B tools/p14_verify.py --jobs 6`。打开仓库内的 P14 HTML 即可切换任务、时窗、读出与风险条件。未开封正式留出；单电机和 PiPER-H 现场运动仍须另行确认。

</details>

<details>
<summary>P13 开发记录与交互页</summary>

**[P13 主要结果与接续](docs/23_P13研究结果与接续.md)** · **[离线对照任务、模型、时钟和风险](docs/P13决策与闭环对照.html)** · [Gate A](experiments/phase1/p13_contact.md) · [同预算闭环](experiments/phase1/p13_control.md) · [共享修正新根复查](experiments/phase1/p13_locked.md) · [真实时钟](experiments/phase1/p13_paced.md) · [风险](experiments/phase1/p13_switch.md)

P13 在自由运动、原生参考、配对共用时钟和新七档下，4,096 个模拟父的严格与容差判据均达到 4/4。独立收包时钟下 0/16,384 对匹配，无法估计。四世界共享偏差在新根降低了一次选案的平均遗憾，实际时限内仍没有超过强基线的稳定证据。下一轮保留 GN4-49，对齐真实接口时间、回退与强对照；正式确认继续隔离，实物运动由现场单独启动。

在干净副本运行 `python -B tools/p13_verify.py --jobs 6` 可重算公开结果。离线交互页直接用浏览器打开本仓库中的 HTML。

</details>

<details>
<summary>P11 和 P12 的研究入口与原始执行计划</summary>

**[P12 主要结果与证据边界](docs/22_P12研究结果与下一步.md)** · **[交互查看时钟与判据](docs/P12决策实验对照.html)** · [锁后四任务重复](experiments/phase1/p12_repeat.md) · [神经模型与物理方向](experiments/phase1/p12_neural.md) · [两段预测控制](experiments/phase1/p12_control.md)

P12 在 512 个新开发父上复验任务判据，另在 Q 的 256 个新父上复验风险和控制。两组都已开封。继续研究先核对传输时效、已发命令和隐状态的区别，再比较相同搜索范围和相同实际时限。原 v1 与预留固件确认仍隔离。

**[P11 六线结果与下一步](docs/21_P11联合结果与接续.md)** · **[离线查看 38 种预测读出、风险和控制结果](docs/联合结果浏览器.html)** · [完整训练与复算](experiments/phase1/p11_final.md) · [滚动预测控制](experiments/phase1/p11_control.md)

P11B 的离线工作已按新协议执行。继续研究先读上方汇总和最新日志，核对已有权重及完成摘要。下方原始启动词保留设计与判据。已经开封的开发数据不可重作独立确认。

**[只读接续说明](docs/17_并行执行提示词.md)** · **[P11 联合方案与执行判据](docs/19_联合方案与执行判据.md)** · [P10 方法推导](docs/16_一篇论文的联合实验计划.md) · [立项至 P08R 的 127 项事件与实验入口](docs/18_全量事件索引.md)

[执行器世界模型原型](docs/12_执行器世界模型.md) · [离线交互图](docs/动作预测演示.html) · [长期规划与历次决定](docs/09_研究主线与执行计划.md)

</details>

**未知内部驱动下的执行器世界模型。** 关节换向时，多给或少给一段指令，未来 200 ms 的负载运动会改变多少？当历史不足以确定这次动作的后果，什么额外观测有用？

| 同一个问题的三个环节 | 检验方法 |
|---|---|
| Ⅰ　辨识状态和参数时保留尚无法区分的解释 | 看哪种不确定性会改变动作效果，比较单点估计、简单角速修正和联合估计 |
| Ⅱ　从同一状态自主推演不同指令 | 同时考核命令生效前的不变性、响应差误差和绝对轨迹误差 |
| Ⅲ　用实际执行过的反馈排除解释 | 在另一次试验检验预测改善，计入标定代价。未见控制器的选型留作下游验证 |

[分阶段计划](docs/05_第一阶段执行计划.md) · [最初立项](docs/01_独立立项建议.md) · [主基线与证据边界](docs/08_主基线与三项研究假设.md) · [按日检索事件](logs/daily/) · [原 43 次提交与 187 个文件索引](docs/history.md) · [复查、更正与分母](docs/10_证据复查与更正.md)

新对话从本页顶部的最新实验、相关计划和最近日志开始。完整克隆后执行 `python tools/check_history.py` 可核对记录、提交及相对路径。

**台架准备**　[当前接线与检查顺序](docs/25_AK60数显供电与接线验收.md) · [到货前核对与协议依据](docs/11_AK60到货前核对.md) · [实测采集字段模板](experiments/phase1/bench_channels.csv) · [参数换算与未标定量](docs/07_AK60参数核对.md)

**[AK60 三项台架实验准备单](docs/AK60三项台架实验.html)**　空载跨日测温、外部角度与轴矩测量、同温变惯量的设计草案。含安装示意、量级计算与空白 CSV 导出。未进行新实机试验。

## 同一篇论文中的研究问题

| 原规划层次 | 核心问题 | 需要的证据 |
|---|---|---|
| 1 · 机电辨识 | 在内部固件未知时，怎样识别暂态和隐状态？ | 独立转矩测量，按工况留出的自主多步预测，与灰箱模型和轻量网络公平比较，冻结控制器后做实机验证 |
| 2 · 闭环理论 | 如何把动态模型误差传递到不同控制器的性能指标？ | 明确假设、可计算的误差界、未参与训练的外环控制器和实测失效条件 |
| 3 · 跨系统学习 | 同一方法能否适应新硬件和不同传动机理？ | 整类硬件留出，零样本、短时校准、全量重训分别评价 |
| 4 · 长期研究 | 学习规则能否跨不同物理机制推广？ | 额外动力系统上的独立复现和适用边界 |

机电辨识、闭环验证和跨系统适配按一项联合研究组织，保留原有长期问题。当前以 T-RO 为研究深度目标，投稿由作者另定。以下为早期选刊记录。按核心贡献从 IEEE/ASME Transactions on Mechatronics、IEEE Transactions on Industrial Electronics、Mechanical Systems and Signal Processing 中择一投稿。目前只考虑中科院大类一区目标。其他分区论文仍是学术对照。不会将相同成果并行投给多刊。

## 历史阶段记录（P15 及以前）

**2026-12-19 · AS-P15Z**　[P15 总表与复算](docs/26_P15模型容量与闭环研究结果.md)。0.10M 至 14.40M 五档均已实训。新开发组上两档大模型相对 GN4-49 有小幅仿真闭环收益，物理敏感度注意力的独立优势仍待验证。

<details>
<summary>P15 的 12 项开发记录与逐项证据</summary>

**2026-12-19 · AS-P15V**　[P15 离线交互页](docs/P15模型规模与反事实预测.html)可切换数据分布、任务、容量、训练次数及反馈对照。新增 [P15 公开复核入口](tools/p15_verify.py)。

**2026-12-19 · AS-P15H**　[八遍模型的三种子滚动复查](experiments/phase1/p15_replay.md)。新 128 父上 1.44M 与 14.4M 相对 GN4 的全段 RMS 分别少 0.272 与 0.407 mrad。相对普通 Transformer 仍无稳定优势。

**2026-12-19 · AS-P15X**　[两遍、四遍、八遍与状态直接传播](experiments/phase1/p15_exposure.md)。较长训练改善响应误差；八遍大模型仍未稳定超过 1.44M。强制状态传播的负结果保留。

**2026-12-19 · AS-P15Q**　[指令通道辨识与重算](experiments/phase1/p15_drive.md)。新同分布组 1.44M 读出遗憾 0.585 对 GN4 的 0.837 mrad，简单线性历史也有收益，未在增载组稳定重复。

**2026-12-19 · AS-P15O**　[误差来源上限诊断](experiments/phase1/p15_oracle.md)。真实指令时延、滤波、速度及加速度限制有较大价值。特权结果不计入同权限排名。

**2026-12-19 · AS-P15P**　[三种子闭环和机制检验](experiments/phase1/p15_paths.md)。旧结构的预测收益主要来自重加权，显式状态和物理强度偏置对决策的影响很小。

**2026-12-19 · AS-P15R**　[逐拍反馈与物理回代](experiments/phase1/p15_feedback.md)。26 路真实反馈仿真完成，主模型相对 GN4 区间跨零。直接采用学习参数在两组方向不同。

**2026-12-19 · AS-P15T**　[锁后新根和参数偏移](experiments/phase1/p15_transfer.md)。1.44M 在增载增摩擦组的遗憾低于 GN4，未稳定超过同头普通 Transformer。14.4M 在当前更新预算下没有规模优势。

**2026-12-19 · AS-P15F**　[长训练、四倍数据和分布损失](experiments/phase1/p15_budget.md)。已冻结 132 份末步模型，累计 153,600 次更新。验证组能量分数改善，选案收益仍待检验。

**2026-12-19 · AS-P15M**　[五规模与消融](experiments/phase1/p15_scale.md)。统一预算的 69 份主训练已完成，动作差下降未可靠转化为更低遗憾。继续检验数据量、训练量与世界过度集中。

**2026-12-19 · AS-P15D**　[四世界生成与隐状态学习](experiments/phase1/p15_world.md)。完成 451,584 案数据和 11 种结构通路自检。1.44M 参照网络实际 1,441,068 个参数。

**2026-12-19 · AS-P15A**　[P15 多规模性能试验登记](experiments/phase1/p15_protocol.md)。先验证切点状态、动力学与 49 案分叉预测。保留 1.44M 参照、14.4M 大模型与同权限对照。

</details>

**2026-12-16 · AS-P14Z [本轮结果与复算](docs/24_P14实时闭环结果与接续.md)**。同核向量化和预计算改善了控制时序，完整闭环未证明物理注意力独立优势。干净副本的 P11、P13、P14 复核通过。

<details>
<summary>P14 的 11 项开发记录与逐项证据</summary>

**2026-12-16 · AS-P14V [离线切换任务、时窗与回退](docs/P14实时闭环对照.html)**。同时提供 [14 项公开复核入口](tools/p14_verify.py)，无需服务器权重即可重算配对结果。

**2026-12-16 · AS-P14B [完整历史预计算](experiments/phase1/p14_cache.md)**。保留 200 槽，主模型首拍及时由 11/256 提高至 204/256。全程与 GN4 同为 3,004/3,072 拍，跟踪差区间仍跨零。

**2026-12-16 · AS-P14W [截止窗口与同核计时](experiments/phase1/p14_window.md)**。新 64 父提前拟合首拍 510/512 及时，跟踪退步。单核配对下向量推演为同一主模型降低 1.482 mrad，尚无稳定结构优势。

**2026-12-16 · AS-P14S [向量推演与时序交换](experiments/phase1/p14_runtime.md)**。单核推演逐点一致且中位时间缩短。四批的选择贡献区间均跨零，时序差异可改变均值方向。

**2026-12-16 · AS-P14E [真实干预目标与重训](experiments/phase1/p14_refit.md)**。344,064 个分支按新反馈重算，3,473 个边界的最优案与近似标签不同。改换标签未稳定提升理想或实测闭环。

**2026-12-16 · AS-P14R [轻量闭环与实际截止](experiments/phase1/p14_roll.md)**。主读出连同末包更新 P99 为 0.466 ms，高负载下主解及时 1,617/3,072 拍，物理阶段积压明显。未稳定超过 GN4、普通 Transformer 和 GRU。

**2026-12-16 · AS-P14I [独立时钟重排与可见性](experiments/phase1/p14_clock.md)**。新 2,048 父原规则零匹配。3 ms 重排缓冲有 529 对容差匹配，沿支撑观测回溯命令后仍归零。

**2026-12-16 · AS-P14Q [高代价误选与风险](experiments/phase1/p14_risk.md)**。相对大额伤害从 87 降为 23 段，最坏 1% 退步。64 父闭环均值受少数误选支配，十万次守门中 7 次超过 1 ms。

**2026-12-16 · AS-P14N [轻量读出与干预诊断](experiments/phase1/p14_lite.md)**。主读出含编码中位 33.91 微秒，24,576 次导出同选。旧组单拍干预优势尚不稳定。

**2026-12-16 · AS-P14C [逐拍替换与 GN4 接管](experiments/phase1/p14_cause.md)**。旧 HM128 中 bridge 前三拍约降低 0.115 mrad，完整 12 拍的区间跨零，前三拍未稳定超过 GRU。

**2026-12-16 · AS-P14A [逐拍对照登记](experiments/phase1/p14_protocol.md)**。优先检验共享误差的一次收益能否转化为含回退的闭环收益，分离注意力、训练标签和计算时钟。

</details>

**2026-12-16 · AS-P13Z [本轮总表、限制与下一步](docs/23_P13研究结果与接续.md)**。已对齐新鲜反馈、收益归因、真实时钟和改案风险。P13 的 81 份末步训练与仿真已完成。D54 干净副本的 9 项原检查及 21 项新增公开检查通过。

<details>
<summary>P13 的 23 项开发记录与逐项证据</summary>

**2026-12-16 · AS-P13V [离线切换任务、时钟和风险](docs/P13决策与闭环对照.html)**。可在本地浏览器打开。使用 [P13 复核器](tools/p13_verify.py) 重算 21 项公开检查和慢状态父表。

**2026-12-16 · AS-P13QS [收益排序和较大改案损害](experiments/phase1/p13_switch.md)**。追加 1,024 个新父，较 GN4 多损失超过 1 mrad 的段数从 110 降到 68。常数筛查几乎全拒绝，新规则的校准阈值为零。

**2026-12-16 · AS-P13RT [绝对时钟与高负载回退](experiments/phase1/p13_paced.md)**。新菜单 73,728 拍全有某层输出，纯割线按时 2,756/3,072，神经割线 565/3,072。余时检查减少预置依赖，未证明优于末包 GN4。

**2026-12-16 · AS-P13NRL [学习模型逐拍闭环](experiments/phase1/p13_roll.md)**。HM 理想闭环优于精确 signed，相对 GN4 的区间跨零。单条 CPU 末包 1 ms 全部迟到。单列 186 次 CPU 与 GPU 编号分歧。

**2026-12-16 · AS-P13NR [新根一次选案复查](experiments/phase1/p13_locked.md)**。1,024 个新开发父中，平均遗憾较 GN4 降低 17.26%，418 父改善、492 父退步，收益集中于 T1。保守筛查仅批准 1/8,192 段。

**2026-12-16 · AS-P13NM [四世界共同误差](experiments/phase1/p13_common.md)**。同一新菜单上的 512 开发父，一次选案遗憾由 GN4 的 0.852 降为 0.702 mrad。共享修正有益，物理偏置的独立贡献仍不清楚。

**2026-12-16 · AS-P13NX [物理分歧与后验](experiments/phase1/p13_neural.md)**。18 次追加训练显示，分歧偏置加大了世界权重变化，未稳定超过 GRU。

**2026-12-16 · AS-P13QF [四世界 49 案校准](experiments/phase1/p13_joint_risk.md)**。七案阈值直接扩到 49 案使 H 整父覆盖由 407/512 降至 340/512。改用整菜单相对界出现零批准。

**2026-12-16 · AS-P13CM [Gate A 新菜单闭环](experiments/phase1/p13_control.md)**。128 父无截止 GN4-49 相对七案少 0.733 mrad，附加 signed 未稳定改善。T1 去负档对照另列，27/32 父受益于保留负档。

**2026-12-16 · AS-P13N [有符号敏感度与同头消融](experiments/phase1/p13_neural.md)**。27 份模型末步逐项复核。重加权改善预测，未证明物理投影稳定降低选案遗憾。四世界一致错选时，原读出两批都未能挽回。

**2026-12-16 · AS-P13CS [预置回退与单方向求解](experiments/phase1/p13_control.md)**。Q 的 24,576 拍主机回放均有输出。四父绝对时钟试跑主策略按时 202/384，单方向 333/384。原高负载缺失和条件重放分开。

**2026-12-16 · AS-P13C [七控制器同预算闭环](experiments/phase1/p13_control.md)**。两批两截止共 129,024 条模拟路径。忽略迟到时 GN4 的 49 组合相对七案少 2.12–2.43 mrad。Q200 加有符号修正反增 0.113 mrad，超时未完成单列。

**2026-12-16 · AS-P13HMR [锁后新鲜反馈 4,096 父](experiments/phase1/p13_contact.md)**。同钟、自由运动及新菜单下严格和容差均 4/4，独立读出噪声保持。独立收包时钟 0/16,384 对匹配，T3 容差区间下界 10.17%。

**2026-12-16 · AS-P13QD [独立候选与排序](experiments/phase1/p13_diverse.md)**。新 S 批 23 段所有解释都漏掉最优动作，异构动力学提名命中 14 段，最终挽回 0 段。强制采用使 256/256 父变差。

**2026-12-16 · AS-P13Q [全量风险与共同失配](experiments/phase1/p13_risk.md)**。新 R 批七案覆盖 461/512 父，筛查加回退后仍有 37/4,096 段超 5 mrad。相对 GN4 的平均遗憾区间跨零。

**2026-12-16 · AS-P13HM [T1 松弛菜单](experiments/phase1/p13_contact.md)**。512 个已见开发父的严格与容差判据均 4/4。T1 选案遗憾上升，独立时钟仍无分母，另锁 4,096 父。

**2026-12-16 · AS-P13E [四世界联合求解器](experiments/phase1/p13_engine.md)**。GN4、末包反馈、有符号修正和两段 49 组合共用已实现历史。两个截止的 12,544 个模型分支完成核对。

**2026-12-16 · AS-P13HP [新鲜反馈的机理核查](experiments/phase1/p13_contact.md)**。2,048 个新模拟父容差 4/4，严格 3/4。148 对严格匹配而无共同最优，其中 142 对曾受扭矩限幅遮蔽。独立时钟下原匹配分母为零。

**2026-12-16 · AS-P13BR [慢状态重复和新菜单登记](experiments/phase1/p13_duty.md)**。原降额仍为 0/4，强化压力 T4 复现，容差异选 27/212。另登记保守松弛增益对照。

**2026-12-16 · AS-P13HR [新鲜反馈的锁后重复](experiments/phase1/p13_contact.md)**。新 512 父再次得到自由原生容差 4/4、严格 3/4。T1 严格集中度超标，T3 容差异选仅 6/55，需扩大分母。

**2026-12-16 · AS-P13B [用力与慢状态](experiments/phase1/p13_duty.md)**。原热降额未让任务过线。强化压力 T4 的开发折容差异选 42/241，独立于等能量次序组。

**2026-12-16 · AS-P13H [新鲜反馈的等能量次序开发](experiments/phase1/p13_contact.md)**。自由运动、原生参考条件在开发折容差 4/4、严格 3/4。有效配对偏少，已先锁定重复与独立复核。

**2026-12-16 · AS-P13A [新鲜反馈和联合闭环登记](experiments/phase1/p13_protocol.md)**。主时钟恢复为 1–3 ms 包龄，保持原门槛，联合比较连续辨识、物理修正和两段控制。

</details>

**2026-12-16 · AS-P12Z [本轮结论与复算](docs/22_P12研究结果与下一步.md)**。额外反馈延迟 16 或 24 ms 且增强激励时，新开发重复的四个任务均达到 Gate A 点估计要求，部分区间仍跨阈值，原包龄 0/4。有符号修正小幅改善动作差，几何注意力偏置无稳定优势。Q 的 256 父在理想时序下，49 组合滚动比七案少 2.5414 mrad 跟踪误差，实际计时仍有无输出时段。硬件结论待验证。

### P12 分项结果

**2026-12-16 · AS-P12S [有符号修正的等预算消融](experiments/phase1/p12_signed.md)**。三个新时钟上单系数物理读出的选案损失都低于 signed 网络。几何偏置不具有稳定增益。

**2026-12-16 · AS-P12J [命令记忆的最小对照](experiments/phase1/p12_command.md)**。24 ms 延迟组，仅知道脉冲方向和预定时段就挽回大部分抹除损失。完整记录仍比方向一位少损失 0.1543 mrad。

**2026-12-16 · AS-P12CEL [相同控制器的两次时序回放](experiments/phase1/p12_control.md)**。第二时段 Q 批 172,032 拍到软件队列均及时，第一时段权重 49 组合仍有 96 回合无输出。两时段使用同一批父，不能据此认定硬实时。

**2026-12-16 · AS-P12N [新头的 36 次训练及物理方向诊断](experiments/phase1/p12_neural.md)**。有符号修正降低了新三时钟的动作差，单独重写注意力偏置没有稳定收益。新激励下选案仍未胜过纯物理四解释。

**2026-12-16 · AS-P12CE [两段搜索重复与精确压缩](experiments/phase1/p12_control.md)**。新 Q 批 256 父在不计耗时时复现两段搜索的收益。固定搜索范围后，权重单独收益区间跨零。高负载时部分回合无输出。

**2026-12-16 · AS-P12R [新 512 父的四任务重复](experiments/phase1/p12_repeat.md)**。新激励加额外 16/24 ms 传输延迟时，四任务点估计同时达线，部分区间仍跨门槛。原时钟 0/4。延迟组证实较早命令有用，未证实神经结构必要。

**2026-12-16 · AS-P12HF [新鲜反馈的参考状态分解](experiments/phase1/p12_filter.md)**。原生固件全组严格规则 3/16 个条件通过，容差规则 0/16。机械限幅能遮住内部参考差，但模型总体收益有时来自无需换案的样本。

**2026-12-16 · AS-P12C [两段滚动和反馈重排](experiments/phase1/p12_control.md)**。在原 128 个验证父上，49 组合和权重更新各有跟踪收益，搜索空间贡献更大。固定节奏有三次回退，实时时钟小批存在无输出。

**2026-12-16 · AS-P12D [主动激励与连续辨识](experiments/phase1/p12_identify.md)**。同一开发折新激励下，四解释连续估计在额外 16、24 ms 的两层均得到四任务达线。原时钟仍未过。已锁定后续开发重复，硬件结论不变。

**2026-12-16 · AS-P12Q [新 256 父的风险复验](experiments/phase1/p12_risk.md)**。平均代价优于平均轨迹的方向复现。筛查相对不筛的均值差区间跨零，最坏 1% 遗憾反而上升。

**2026-12-16 · AS-P12H [夹持释放与积分记忆](experiments/phase1/p12_alt.md)**。反向释放 T4 的 PID 配对出现明确选择冲突，但固定结构与已知方程差距不足。全量没有联合通过。

**2026-12-16 · AS-P12B [四任务时效和匹配](experiments/phase1/p12_gate.md)**。额外 16 ms 模拟传输延迟下，开发折 T1、T3、T4 达到点估计门槛，T2 的模型损失差不足。原时钟仍未通过，尚未复验。

**2026-12-16 · AS-P12A [Gate A 与下一轮实验登记](experiments/phase1/p12_protocol.md)**。针对配对缺失、机制权重与实际决策不一致做新开发试验。保留 P11 原有结论和全部封存边界。

**2026-12-16 · AS-P11Z [六线结果与 A–E 判据](docs/21_P11联合结果与接续.md)**。单轴模拟 768 父、43,008 条目标，25 个配置各三种子，75 个作业完成 150 万步。验证 128 父，ForkFormer 滚动比一次选择少 1.0216 mrad 跟踪误差，相对普通 Transformer 与物理滚动的区间均跨零。四个任务均未通过 A。单轴实物、PiPER-H 实机、NX 及真实闭环尚未验证。原 v1 和预留确认继续隔离。

**2026-12-16 · AS-P11W [75 项完整训练与校准](experiments/phase1/p11_final.md)**。全部 150 万次更新完成。ForkFormer 预测动作差优于 G0，选择损失却更高，未超过同头 GRU 和普通 Transformer。三种子双尺度界均未确认最优。

### P11 分项结果

以下各条按事件发生时的阶段记录，较早的运行状态以最新汇总为准。

**2026-12-16 · AS-P11Y [固定权重的结构干预](experiments/phase1/p11_route.md)**。去掉物理偏置后动作差少 0.0122 mrad，四解释改等权则多 0.5738 mrad。该后验诊断与重训分开，尚未证明敏感度先验有效。

**2026-12-16 · AS-P11T [同预算主机读出](experiments/phase1/p11_cost.md)**。25,600 次中期读出交叉核对，未改选。已备好物理特征时，ForkFormer 与普通 Transformer 的 CPU P99 分别为 3.231 与 2.230 ms。

**2026-12-16 · AS-P11PT [8 个公开实测面板的编码器迁移](experiments/phase1/p11_transfer.md)**。冻结历史状态配逐轴读出后，22 个开发拆分中无一同时优于差分岭、随机同结构、普通 Transformer 和 GRU。该比较不含未执行动作的真值。

**2026-12-16 · AS-P11L [重放原 P07 九份权重](experiments/phase1/p11_legacy.md)**。已在新验证折复用原 91 维头、原编码器与 80 项遮罩对照。与 wide2 相比，四种读出的动作差与跟踪差区间均跨零。

**2026-12-16 · AS-P11V [提前信息、缓存精度与闭环误差](experiments/phase1/p11_closed.md)**。提前计划未补回末包信息。从单精度缓存续推会放大少数轨迹误差，P11F 一条有界 RLS 选择有变。T1 局部雅可比单步估计有 17 个反例。

**2026-12-16 · AS-P11U [96 个物理解释和灵敏度对照](experiments/phase1/p11_world.md)**。按平均代价选案，八解释损失 0.2210 mrad，全部 96 个解释反而为 0.8492。另见[五种外部方法的适用边界](docs/20_外部方法与接口核对.md)。

**2026-12-16 · AS-P11S [四线程主机截止回放](experiments/phase1/p11_control.md)**。末包到完整选案 P99 为 11.775 ms，首发 1 ms 全部超时。提前 17 ms 后可用完整模型，平均跟踪反而多 0.4943 mrad。

**2026-12-16 · AS-P11IS [24 条标定记录的等量强对照](experiments/phase1/p11_interfaces.md)**。相同 192 个 PiPER-H 模拟评分父上，源预选编码器的全程跟踪在 24 个标定子集都优于随机编码器，均未优于逐轴 ARX。

**2026-12-16 · AS-P11IT2 [编码器停止步数敏感性](experiments/phase1/p11_interfaces.md)**。预选和末步权重在 24 条原案短标定后均改善模拟跟踪，动作差变化方向相反。零标定跟踪均退步。

**2026-12-16 · AS-P11R [滚动闭环与全链路计时](experiments/phase1/p11_control.md)**。完整预算的 ForkFormer 在 128 个仿真验证父上，单次选择与滚动跟踪为 30.1143 与 29.0927 mrad。普通 Transformer 和四解释物理模型滚动结果相近。主机整链 P99 为 20.861 ms，NX 未测。

**2026-12-16 · AS-P11IB [单轴只读导入及异常演练](experiments/phase1/p11_interfaces.md)**。已将独立角度参照和时钟触发接入配对评分。3,072 次合成试次核验通过，真实复位与计量能力待测。

**2026-12-16 · AS-P11H [早期指令与积分记忆](experiments/phase1/p11_memory.md)**。复用训练父，1,231 对严格匹配中 225 对积分不同。严格最优换案 19 对，考虑模拟 A/A 容差后没有一对必须换案。

**2026-12-16 · AS-P11IT [单轴到 PiPER-H 编码器迁移](experiments/phase1/p11_interfaces.md)**。零标定动作差退步。用 24 条模拟原案短标定后，六种留出上的动作差均低于随机初始化。尚无实机结论。

**2026-12-16 · AS-P11P [公开实测多平台横评](experiments/phase1/p11_public.md)**。10 个主面板、24 种拆分、198 次神经训练，另做物理辨识和对时。普通 Transformer 在 7/24 种拆分优于 GRU。记录轨迹只验证已执行未来。

**2026-12-16 · AS-P11M [75 项中期训练和整父风险](experiments/phase1/p11_mid.md)**。验证 128 个模拟父上，2,500 步三种子 ForkFormer 动作差 4.0462 mrad，GRU 3.9151。双尺度未确认任何最优案，回退后的结果来自 G0。完整预算仍在运行。

**2026-12-16 · AS-P11IG [PiPER-H 关节图对照](experiments/phase1/p11_interfaces.md)**。18 项模拟训练完成。联合留出组相邻图优于本轴门控，波形留出跟踪退步。全连接图的动作差在六组都低于相邻图。

**2026-12-16 · AS-P11F [使用实际执行过的仿真反馈](experiments/phase1/p11_feedback.md)**。共同执行 85 ms 后再分叉，仅更新解释权重的平均选案损失由 0.2112 降至 0.1635 mrad。只更新状态时绝对预测改善，选案反而退步。仅为 128 父开发诊断。

**2026-12-16 · AS-P11K [预测控制、主机回放与 ONNX](experiments/phase1/p11_control.md)**。独立简化仿真 128 父中全量 CEM 优于快筛精排。四解释物理头含细化时，1,024 次选案全部超过 1 ms 首发预算。主机导出已比对，NX 未测。

**2026-12-16 · AS-P11X [跨实现校验和反馈诊断登记](experiments/phase1/p11_cross.md)**。JAX 复算 1,792 案，MATLAB 复算其中 224 案，无选案翻转。限幅拐点的左右导数不同，局部注意力偏置仍需动作结果验证。

**2026-12-16 · AS-P11I [单轴回包、重复性和 PiPER-H 仿真](experiments/phase1/p11_interfaces.md)**。弱信号合成试验未通过计量演练。H 型 384 个模拟父、8,064 条分支。邻轴信息有时降低动作差误差，六种留出均未确立跟踪改善。实物未测。

**2026-12-16 · AS-P11E [可训练 ForkFormer 和同头试跑](experiments/phase1/p11_training.md)**。四种配置已在新开发折训练 500 步，首个种子没有显示 ForkFormer 动作差优势。已登记三种子扩大比较，正式确认仍隔离。

**2026-12-16 · AS-P11D [未知固件四任务与 Gate A](experiments/phase1/p11_tasks.md)**。已在 768 个模拟开发父上生成 43,008 条目标。训练折四项均未通过联合筛查，匹配后异选不足。后续网络与控制仅作开发诊断。

**2026-12-16 · AS-P11C [联合开发登记与拆分](experiments/phase1/p11_protocol.md)**。九项离线检查通过。按整父分开训练、验证和校准，预留独立确认。实机运动须现场单独启动。

**2026-12-16 · AS-P11B [六项工作、七个结构组件与五项检查](docs/19_联合方案与执行判据.md)**。P11B 接续原 H1–H3 和 P10 的物理敏感度方案。按[第 17 号文档](docs/17_并行执行提示词.md)推进。用 `python -B tools/p11_dag.py --run-id p11-preflight --jobs 6 --resume` 只读验证 9 项离线检查。检查通过后仍需实施未知驱动族、可训练 ForkFormer、实物重复、NX 与控制对照。当前没有完整新网络训练或实机控制结果。

**2026-12-16 · AS-P11A [P07 余量复算](experiments/phase1/p11_headroom.md) · [割线分叉与校准检验](experiments/phase1/p11_coverage.md)**。同一 P09B 已开封模拟批次按 64 父校准、64 父评分。前四名物理解释下，双误差界同时覆盖 60/64，确认最优 0/64。改为直接校准代价差，能确认最优 9/64。仅比较是否优于原案可接受 26/64，计回退后仍输给无筛选。结构测试用手设非线性函数，未训练新网络。

**2026-12-16 · AS-P10 [方法与并行验证](docs/16_一篇论文的联合实验计划.md)**。用候选动作对内部状态的灵敏度决定 Transformer 应重点读取哪些历史证据，所有分支共享对过去的判断。这是待验证的结构假设。单轴重复、PiPER-H 迁移、Orin NX 16 GB 实时预测与控制服务同一篇论文。当前已实现机理世界模型、单状态注意力探针与三未知参数试验，尚无完整新架构、本人硬件闭环或 NX 性能证据。

**2026-12-16 · AS-P09B [负载、频率、限幅三项同时未知](experiments/phase1/p09_bank.md)**。复用已开封 128 父，27 个解释共推演 24,192 条分支。按历史匹配将中央参数的动作差误差从 2.2633 降至 0.9675 mrad。保留前四名的额外动作差收益未确定，平均代价与平均轨迹发生两次不同选案。仅为已知方程的离线诊断。

**2026-12-16 · AS-P09N [128 个新模拟父的注意力筛查](experiments/phase1/p09_new.md)**。主判据未通过。单状态注意力 0.02107 mrad，静态时间混合 0.01749，16 项岭回归 0.01944。全部主时钟模型均选对 128/128。其余状态与机制给真值，不可视作完整控制。

**2026-12-16 · AS-P09A [恢复积分状态的注意力与物理对照](experiments/phase1/p09_attention.md)**。强预载组清零改选 113/128，量化静态近似改选 5/128，16 项岭回归已能做到 0/128。只替换一个隐状态，其余状态和参数给真值。[23 篇方法对照与菜单实验](docs/13_方法查新与动作方向.md) · [新模拟筛查规则](experiments/phase1/p09_new_protocol.md)。

**2026-12-16 · AS-P09V [电机与传动数据](docs/14_电机与传动数据.md) · [机械臂数据](docs/15_机械臂数据.md) · [两段作者录像与分段复核](experiments/phase1/p09_segments.md) · [PiPER-L 跨文件试算](experiments/phase1/p09_piper.md)**。复算 171 份遥操作 CSV，另外核验双摆 43 份、电机 7 份、机械臂历史快照 5 份。数据分别用于跨运动、时序、控制量外推与记录目标条件试验，均未提供本项目实机同史分叉真值。

**2026-12-16 · AS-P09 [限幅前后与控制选择复查](experiments/phase1/p09_audit.md)**　重建 H/N 全部 3,584 条原响应并核对摘要。额外标定帮助的是过去未触及限幅的弱组，两批弱组各 64 对的七案最优均不随限幅变化。N 强组清除电流环积分后 113/128 段改选。后续恢复试验见 AS-P09A 与 AS-P09N。[高比例反例与区间敏感性](experiments/phase1/p09_strata.md)。均为单轴模拟诊断。

### 前次汇总

**2026-12-16 · AS-P08R 已完成局部世界模型原型与四批单轴模拟。** [算法与调用](experiments/phase1/p08_method.md) · [主线和文献](docs/12_执行器世界模型.md) · [当日日志](logs/daily/2026-12-16.md)

- [相同历史下的不可区分性](experiments/phase1/p08_identifiability.md)。32 个匹配父的六通道历史相同，模拟修正由一倍增至五倍，两个限幅等权时动作差单点预测的平均误差下界从 0.0017 增至 0.6715 mrad。
- [相同假设数的机制对照](experiments/phase1/p08_comparison.md)。64 个新父、两种预定组合条件等权，组合机制比单项加密的动作差误差从 1.401 降至 0.882 mrad。高比例组的尾部与选择损失反而升高。额外摩擦失配组未稳定胜出。
- [独立限幅复验](experiments/phase1/p08_repeat_result.md)。另取 64 父，历史打平才用标定为 1.086 mrad，仅历史 1.223，始终采用同份标定 1.132。综合判据未通过。[先前观测列错误已更正](experiments/phase1/p08_calibration.md)。

[一次推演、追加反馈和风险区间](experiments/phase1/p08_results.md) · [同头旧网络对照](experiments/phase1/p08_encoder_score.md) · [两臂实测记录与作者录像](experiments/phase1/p08_public.md) · [历史匹配](experiments/phase1/p08_interaction.md) · [首发时钟](experiments/phase1/p08_timing.md) · [代价差回退](experiments/phase1/p08_bounds.md)

**下一项是检验实物中的动作差能否超过复位与测量误差。** 保留 NeuralActuator 为主文献对照，wide2 为冻结数值基准，暂停扩大网络。无 AK60 实测、硬实时保证或整机迁移结论。原 v1 的 108 条正式外检响应继续隔离。下文按历史轮次保留当时的结论。

### 前一轮 AS-P07

**2026-12-16 · AS-P07 独立仿真已收尾。** [主结论和对照表](experiments/phase1/p07_results.md) · [事前判据](experiments/phase1/p07_protocol.md) · [台架对照与离线入口](experiments/phase1/p07_gray.md) · [研究计划](docs/09_研究主线与执行计划.md) · [当日日志](logs/daily/2026-12-16.md)

**保留两步扩展灰箱作为下一阶段台架基线，停止本轮扩网。** 全新 64 个父试验、双换向目标、两种训练未见控制器。标称留出摩擦机理下，共享 240 ms 标定后，Transformer 选后跟踪 59.814248 mrad，灰箱 59.818666 mrad。按父配对差 −0.004418 mrad，95% 区间 [−0.012062, +0.000779]，未通过稳定胜出条件。差值占两控制器共用固定增益可改善余量的 0.542%，占分开固定的 0.605%，实际跟踪均值仅下降约 0.0074%。同机理摩擦倍率 MAE 也未胜过灰箱。

- [新工况与时序](experiments/phase1/p07_axis.md) · [软正交和闭环代价差](experiments/phase1/p07_method.md) · [价值探测](experiments/phase1/p07_active.md) · [力矩输出单轴适配](experiments/phase1/p07_torque.md) · [评分前冻结与复算](experiments/phase1/p07_freeze.md)
- [按父查看错选](experiments/phase1/p07_influence.md) · [四种探测事后回放](experiments/phase1/p07_menu.md) · [单路耗时和超时](experiments/phase1/p07_latency.md) · [MATLAB 核验](experiments/phase1/p07_verify.md) · [34 组判决](results/p07_verdict.csv)

仅用公开数据可运行 `python -B tools/p07_verdict.py`，MATLAB 运行 `addpath('matlab'); verify_p07()`。没有实测或整机实时性结论，P07 已开封的父试验只能用于诊断。

![新外环下的控制与摩擦结果](results/p07_results.png)

### 上一轮 AS-P06

**2026-12-16 · AS-P06 已完成单轴仿真。** [研究决策与下一批验收](docs/09_研究主线与执行计划.md) · [事前判据](experiments/phase1/orth_protocol.md) · [主结果](experiments/phase1/orth_results.md) · [五增益闭环](experiments/phase1/feedback_results.md) · [日记与提交编号](logs/daily/2026-12-16.md)

本轮新增 48 个独立父试验，交叉八类物理条件。主模型加入局部正交约束和九案决策损失，并用独立探测结果更新估计。**未达到摩擦和决策同时改善的条件。** 同机理摩擦倍率 MAE 加 240 ms 标定后由 0.14834 降至 0.03185，但两种观测下信息探测都与固定指令相同。在留出机理上，九案预测由 3.372 降至 2.920 mrad，选择损失均值却由 0.01030 升至 0.01467 mrad。五个闭环增益的选择损失从 0.01959 降至 0.01222 mrad，仍高于同标定两步扩展灰箱的 0.00569。两项选择损失的前后差区间都含零。没有实测或编码器独有优势的证据。

- 从[传动与电流滤波](experiments/phase1/orthogonal_axis.md)、[刚度、阻尼与间隙](experiments/phase1/transmission_parts.md)追到[摩擦估计收缩](experiments/phase1/orth_bias.md)与[三项标定开关](experiments/phase1/orth_channels.md)。
- 查[网络、预算与冻结摘要](experiments/phase1/orth_network.md)、[梯度和投影](experiments/phase1/orth_gradients.md)、[同头及力矩对照](experiments/phase1/orth_controls.md)、[信息探测](experiments/phase1/orth_probes.md)、[等指令用量探测及重放差异](experiments/phase1/equal_probes.md)和[实际批量耗时](experiments/phase1/orth_latency.md)。
- 查[共同偏移与候选排序](experiments/phase1/decision_error.md)、[选错增益的代价](experiments/phase1/feedback_misses.md)、[九案复算](experiments/phase1/orth_score.md)和[闭环复算](experiments/phase1/feedback_score.md)。MATLAB 从公开表复核和出图可用 `addpath('matlab'); verify_orth(); run('matlab/plot_orth.m')`。

![单轴模拟的四个独立指标](results/orth_results.png)

### 更早的 AS-P05

**2026-12-16 · [物理失配与自适应辨识的确认结果](experiments/phase1/mm_results.md)**　新取 96 训练父、48 确认父。对训练未见的两种摩擦工况，标称九方案角度 RMSE 为普通两步灰箱 4.018、扩展两步灰箱 2.916、完整模型 2.508、同求解头的官方编码器 2.473 mrad。相对扩展两步灰箱的 14.0% 降幅主要来自传动与滤波同时失配。相同求解头的比较尚未证明专用 Transformer 更好。[六步复查](experiments/phase1/mm_six.md)中，扩展灰箱的选择损失更低。

[摩擦恢复压缩](experiments/phase1/friction_audit.md) · [旧网络初值逐块替换](experiments/phase1/prior_audit.md) · [惯量起点与正则中心](experiments/phase1/prior_split.md) · [AS-P05 判据](experiments/phase1/mismatch_protocol.md) · [新模拟源](experiments/phase1/mismatch_axis.md) · [自适应网络和冻结记录](experiments/phase1/mm_architecture.md) · [官方与核对照](experiments/phase1/mm_controls.md) · [可微核验](experiments/phase1/mm_gradients.md) · [评分复算](experiments/phase1/mismatch_score.md) · [参数与残差混淆](experiments/phase1/mm_recovery.md) · [当日日志](logs/daily/2026-12-16.md)

![物理失配确认结果](results/mm_comparison.png)

**下一项**　分开改变传动与传感滤波。固定强扩展灰箱和官方编码器对照，先检验低速激励和摩擦残差正交约束能否改善真实倍率恢复，再评价选择与时延。当前都是模拟，不宣称已恢复真实电机参数、实现实时闭环或迁移。

## 前一轮 · 四因素配对与联合估计

**2026-12-16 · [四因素干预、分组查询 Transformer 和可微联合辨识](experiments/phase1/joint_results.md)**　已在本机实际运行。单轴仿真，新取 48 个父试验，各含 24 格与 A/B，九方案共 20,736 个响应。在同一双惯量传播器和两轮 Gauss–Newton 下，标称九案平均位置误差为固定灰箱初值 1.425、GRU 1.487、官方编码器 1.656、分组查询 1.805 mrad。数值优化有效，当前专用查询没有超过同求解器对照。

[事前设计](experiments/phase1/joint_protocol.md) · [惯量、摩擦、电流环、起步](experiments/phase1/factorial_axis.md) · [独立切点重置](experiments/phase1/state_interventions.md) · [架构与冻结摘要](experiments/phase1/joint_architecture.md) · [数值层](experiments/phase1/joint_dynamics.md) · [参数恢复](experiments/phase1/latent_results.md) · [局部可辨识性](experiments/phase1/projected.md) · [评分复算](experiments/phase1/joint_score.md) · [日志](logs/daily/2026-12-16.md)

![八种模型的预测误差与选择损失](results/joint_comparison.png)

**当时计划**　先用固定初值灰箱 2/6 步复查未见摩擦机理、不同源包时钟和负载变化，再检验学习初值、权重或受限残差的增益。摩擦增加 0.25 时当前分组查询平均只恢复 0.0735。未做实物标定、闭环外检或 AK60 实机迁移，全部 6 种延迟测试都有超出 17 ms 的记录。

## 前一轮 · 时钟一致性和固定融合

**2026-12-16 · [训练与执行时钟统一后的最终对照](experiments/phase1/transfer_results.md)**　另取 96 个父试验。所有模型共用 17 ms 指令保持、共同驱动与 1 ms 机械传播。标称下，改变训练标签后，融合自身的选择损失从 0.2953 降至 0.2306 mrad。同频重训的因果核为 0.2605，差分网络为 0.2214。融合对核的选择损失仅 18/96 父改善，73 父相同，5 父退步，九案位置误差 76/96 父退步。**整体优势未成立。** 后续已分开检查域外起步状态与恢复段误差。尚无 AK60 实机验证。

[第二批新父试验](experiments/phase1/held_training.md) · [冻结记录与复算](experiments/phase1/transfer_score.md) · [当日日志](logs/daily/2026-12-16.md)

![同批新历史上比较两种训练时钟](results/matched_clocks.png)

**第一批 · [全尺寸适配与新工况确认](experiments/phase1/matched_results.md)**　使用[官方网络与相同驱动](experiments/phase1/matched_axis.md)重新训练，48 个新校准父、96 个新确认父。[原案和动作效应的融合](experiments/phase1/crossed.md)未通过同时改善九案平均轨迹与方案选择的判据。后续复查见上图。原 v1 的 108 条测试响应未使用。

[官方发布模型与三个平台复算](experiments/phase1/release_panel.md) · [SO-101 缺失配置诊断](experiments/phase1/so101_sensitivity.md) · [事前判据](experiments/phase1/matched_protocol.md) · [新数据](experiments/phase1/new_conditions.md) · [同频模拟源](experiments/phase1/new_held_source.md) · [评分复核](experiments/phase1/matched_score.md)

**第一层，仿真开发。** [AS-009A 单轴适配与五种模型的同条件比较](experiments/phase1/axis.md)完成 30 次训练。相同输入下，加入分支差分损失有帮助。对训练脉冲，因果核的效应误差更低。换脉冲后联合模型领先，但绝对轨迹与选择损失未全面改善。两个面板各复用 96 个验证父试验，未通过独立外检或台架验证。

![不同预案下响应差的预测误差](results/axis_effects.png)

**第一主基线为 NeuralActuator。** [官方 OMX 负载任务复算](experiments/phase1/omx.md)已完成 9/9。按作者发布页口径，整轨四个关节和单指运动 MAE 在显示精度内一致。论文表 V 的七任务分窗外力数值未复现。该协议使用录制遥测，与未执行指令的单轴预测分表。AS-009M 为自研直接预测，无法证明 Transformer 必要。

**分叉对照。** [按历史拟合的因果卷积](experiments/phase1/causal_kernel.md)在固定四脉冲开发组上的动作效应平均误差为 0.908 mrad（9 帧、间隔 10 ms、标称）。它利用了训练脉冲的半段分界。[改变起点和宽度的检验](experiments/phase1/shifted.md)复用已有开发历史，另生成八种新指令。

**同史分叉已可复算。** [AS-009B 数据与权限](experiments/phase1/branches.md) · [14 组摘要](results/branch_manifest.csv)。训练 192 个父试验、验证 96 个父试验，五种指令另加四种验证后缀。7,296 条仿真响应共用 1,152 段历史。

[原版复算与单轴适配边界、三项待验证假设](docs/08_主基线与三项研究假设.md) · [能量与采样时钟](experiments/phase1/power_balance.md) · [候选指令前段一致性](experiments/phase1/prefix.md) · [选错指令的代价](experiments/phase1/choice.md)

**AS-009 已完成连续参数与运动起步的首轮开发验证。** 生成了 1,152 条仿真窗口，比较了连续辨识、初值修正、电流反馈、抗干扰拟合和等参数量的多时间尺度注意力。当前证据支持把电流与初态估计列为重要因素。没有实物标定或正式测试结论。原 v1 测试折不参与本轮。

[v3 结果与复算入口](experiments/phase1/development_v3.md) · [显卡实测与扩容判断](experiments/phase1/compute.md) · [连续参数设计](experiments/phase1/continuous_v3.md) · [多尺度模型](experiments/phase1/multiscale_v3.md)

![连续参数模拟与未来两百毫秒预测](results/continuous_summary.png)

## v2 开发记录

**已完成 v2 仿真扩展和 AS-008 首轮开发比较。** 新增采样电流 PI、384 条随机换向指令的双源响应、灰箱辨识与失配对照、48 次小网络训练和 16 项基线设置。J 开发验证提示，50 ms 历史有帮助，但单块自注意力没有取得最低的平均误差。新增 96 对 F 命令复查后，线性均值加核残差能减少大误差，也可能损失典型工况精度。没有实体标定、真实迁移或架构首创结论。v1 的 108 条测试记录继续封存。

[v2 阶段结论与复算](experiments/phase1/development_v2.md) · [采样内环](experiments/phase1/current_loop.md) · [灰箱失配](experiments/phase1/outside_catalog.md) · [模型对照](experiments/phase1/forecast_panel.md) · [新指令复核](experiments/phase1/fresh.md)

![J 采样电流环上的开发对照](results/forecast_summary.png)

上述问题在 v3 中继续验证。物理方法仍假设已知大部分动力学结构与常数，模型间的条件差异见 v3 报告。

## 单轴仿真版 v1

以 CubeMars AK60-6 V3.0 KV80 带驱动板版的公开资料作参考。双惯量非线性仿真、27 组工况的 236 条配对轨迹和 12 条额外激励均已生成并回读。

| 入口 | 内容 |
|---|---|
| [直接打开非线性模型](matlab/ActuatorScope_AK60.slx) | 自带开发波形 A，无需外部变量。运行后在 Telemetry → Position scope 查看位置指令、转子折算位置和负载位置 |
| [AK60 参数核对](docs/07_AK60参数核对.md) · [方程与假设](experiments/phase1/plant.md) | 区分厂商规格、换算假设、未标定控制器和传动参数 |
| [数据读取与重建](experiments/phase1/dataset.md) · [逐条清单](results/ak60_manifest.csv) | 96 条训练、32 条验证、108 条封存测试。大文件不进 Git，按脚本可本地重建 |
| [独立激励](experiments/phase1/probes.md) · [训练对照](results/train_controls.csv) | 阶跃、反向脉冲、扫频、多正弦、低速和热循环，另有 14 组控制器与物理干预 |

在 MATLAB R2025b + Simulink 的仓库根目录运行下列脚本即可重建并验证本批数据。若已经打开演示模型，先保存自己的改动并关闭模型。脚本不发送硬件指令，也不对测试集做模型评分。

```matlab
run('matlab/reproduce_phase1_v1.m')
```

![强预载换向的第一对训练记录及积分对照](results/paired_reversal.png)

32 对强预载记录在换向前最后 10 ms 的可见量相同，随后 200 ms 的角度差均方根中位数约为 0.46°。条件积分下差异消失。该现象来自所设的仿真控制逻辑，下一阶段须检验更简单的历史特征能否解释。

**第一阶段入口**　[执行计划和首周安排](docs/05_第一阶段执行计划.md) · [实验协议](experiments/phase1/README.md) · [27 个计划工况](experiments/phase1/scenarios.csv) · [单轴台架国内选型与询价清单](docs/06_单轴台架国内选型.md)

从仓库根目录用 MATLAB 运行 `run('matlab/plan_phase1.m')` 可重建原始计划表。计划状态与实际执行清单分开保存。运行 `run('matlab/pilot_noise_check.m')` 可重算已完成的[噪声诊断](results/pilot_noise.csv)。

[每日日志](logs/daily/) · [第一天的决策与核验](logs/daily/2026-12-15.md)

## 研究资料

[立项建议](docs/01_独立立项建议.md) · [文献与分区核对](docs/02_文献与分区.md) · [候选方向取舍](docs/03_候选方向与评分.md) · [数学推导和试验设计](docs/04_理论算例与验证.md)

[闭环频响交互演示](docs/闭环误差演示.html) 可在下载后用浏览器离线打开。两个开环频响误差接近的模型在不同控制增益下可能互换排名。该例为专门构造的稳定线性系统。

## 首个可运行实验

[实验说明、模型和原始轨迹](results/README.md) · [MATLAB 源码](matlab/run_pilot.m) · [Simulink 文件](matlab/ActuatorScope_PI.slx)

在仓库根目录运行 `run('matlab/run_pilot.m')`。已在 MATLAB R2025b 和 Simulink 上验证。三种抗积分饱和反算增益下，两种早期历史导致的换向过零时间差为 55、21 和 0 ms。模型采用人为给定的归一化参数。该预实验仅验证对照设计。后续网络训练见 v2 和 v3。

![配对换向响应](results/pilot_response.png)

### 简单灰箱对照

运行 `run('matlab/fit_pilot.m')` 可以从每对轨迹的 A 估计三个系数，用 B 的指令独立预测另一条响应。[结果](results/pilot_fit.csv)显示，在已知正确模型结构、无噪声且真值落在参数网格内的条件下，简单递推已能恢复响应。后续要检验在结构失配、测量误差和未知负载下，学习模型能否提供额外价值。

</details>
