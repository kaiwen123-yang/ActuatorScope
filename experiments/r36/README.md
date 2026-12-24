# ActuatorScope 实验记录与复算入口

**AS-R37REV1 · 2026-12-24 · 科学审查完成，研究暂停。** [结论](../r37/science_review.md) · [消融](../r37/review_results.md) · [证据](../r37/review_evidence.md) · [研究判据](../r37/review_design.md)。99 份权重及主要模拟结果已生成，最终汇总 1 项报错、3 项受阻。未恢复开发、训练、实验、外检或实物。

## R36 及更早记录，状态按原日期理解

**AS-R36P1Z · 2026-12-24 · 本轮全部完成，研究暂停，等待用户审查。** [总审查](p1_final_review/README.md) · [A 信息](p1_final_review/A.md) · [B 预测与消融](p1_final_review/B.md) · [C 收益和风险](p1_final_review/C.md) · [核验与数据](p1_final_review/evidence.md)。63/63 份权重、75/75 份预报、33/33 份两阶段决策已签收。禁止自动续训、开启新批次、外检或实物。

## P1 从给定命令向前预报

[统一检索](p1_joint.md) · [S 结果及不支持的条件](p1s_first.md) · [同输入决策](p1s_eval.md) · [T 机理对照](p1t_validation.md) · [T 多分支实验](p1t_acquisition.md) · [U 采样和时钟反例](p1u_diagnosis.md) · [U 新根核验](p1u_eval.md) · [早期连续运行](p1r_review.md)

## 按原事件追溯的历史入口

**AS-R36P1I · 2026-12-22 · 多机理 P1 已完成本批离线复核。** [研究结果和图](p1i_summary.md) · [统一证据图算法](p1h_method.md) · [时钟边界](p1h_review.md)。已完成 45 份训练和 12 个主评估根，冻结复核未稳定超过同输入普通网络。只读 50 Hz 合成报文，不推断已获真实台架增量。实物、外检和 P2 继续关闭。

**AS-R36P1HR**　[证据图结果、时钟条件下界与耗时](p1h_review.md) · [冻结拓宽对照](p1i_plan.md)。

**AS-R36P1H1**　[怎样用十组机理证据形成一份可推演的物理状态分布](p1h_method.md)。

**AS-R36P1GR**　[P1G 结果及特权诊断](p1g_review.md) · [P1H 登记](p1h_plan.md)。直接有符号传递没有稳定优于强对照。

**AS-R36P1G2**　[连续双惯量与时钟](p1g_method.md) · [按机理分歧传递历史证据](p1g_model.md)。仅合成 P1。

**AS-R36P1GQ · 2026-12-22 · D57 继续离线 P1。** [未知负载、弹性与回差、摩擦记忆、时延联合研究](p1g_plan.md)。只用 50 Hz 合成可见报文和已发指令建立状态。P1F 结束指上一批标量松弛题。以下原结论保留。实物、正式外检和 P2 继续关闭。

**AS-R36P1F · 2026-12-22 · D57 离线 P1 本批已结束。** [69 份权重、16 个开发根和 200 ms 曲线](p1_final.md) · [原登记](p1_plan.md)。保留增强物理为强对照，GRU 校正为预测候选。专用 Transformer 未通过稳定优胜判据。没有接入硬件、开封外检或进入 P2。

**AS-R36P1D**　[冻结读出复核、负担边界、排列诊断与 P1F 登记](p1d_review.md)。四根各 4,096 父，区分原物理和事后增强物理对照。

**AS-R36P1C**　[先验修正和 50 Hz 前史采样对照](p1c_review.md)。专用版本未胜出，物理加 GRU 进入冻结开发复核。

**AS-R36P1R**　[27 个模型的同条件结果与物理分布修正登记](p1_results.md)。第一批未通过专用结构比较。

**AS-R36P1A**　[50 Hz 带载换向的解析传播、强物理估计器与神经对照](p1_method.md)。D57 合成开发，未接入实物。

**AS-R36P1Q · 已恢复 D57 离线 P1。** [50 Hz 带载换向、预载和静置松弛的开发登记](p1_plan.md)。仅开展给定命令的前向验证。旧设计页的暂停状态按原日期理解。实物和正式外检保持关闭。

**AS-R36ABC3I · 2026-12-22 · 原暂停阶段。** 当时完成的训练与闭环模拟为 ABC2，之后是设计与既有数据复核。新方法未训练，未开放外检与实物。旧“允许”和“下一步”只对原阶段有意义。[ABC1 启动登记](abc_start.md)受历史签名约束，原文保留，当时的授权已结束。

**本轮只做理论设计与交接。** [50 Hz 能辨识什么](abc3_sampling.md) · [带载换向推导](abc3_memory.md) · [联合算法](abc3_joint.md) · [开发前清单](abc3_ready.md)

[研究主线](../../RESEARCH.md) · [历史结果按 A/B/C 排列](abc3_map.md) · [同历史反例和两种标签](abc3_audit.md) · [下一轮先查什么](../../docs/09_研究主线与执行计划.md) · [交接权限](../../AGENTS.md)

## 如何读下面的设计稿

先看 [P1–P4](abc3_protocol.md)。B 先从已有证据生成下一步机电响应。完整动作后果差 G 在预报之后才出现。旧稿里的 GΔp 单列对账和结构对照。与执行规则不同的作用标签要分开保存。

## 历史方案与逐项回执

**[AS-R36ABC3B1　从 0.09 A 报文走到下一次制动](abc3_b_case.md)** · [三类 Q/K/V、机电耦合与自主推演](abc3_b_algorithm.md) · [创新及撤回条件](abc3_b_evaluation.md) · [项目规则](../../AGENTS.md)

仅设计与教学推导。下列 ABC3D 文件描述总体研究路径，本次进一步规定 B 的读写、分支和训练边界。

**[AS-R36ABC3D　怎样预测和控制](abc3_loop.md)** · [方案总览](abc3_design.md) · [已有证据](abc3_evidence.md) · [B 的生成与更新](abc3_worlds.md) · [A 与 C 怎样使用 B](abc3_control.md) · [验证顺序](abc3_protocol.md)

2026-12-22 研究讨论稿。未开始开发或新实验。先验证给定指令的自主预测，再验证未见控制律的闭环预报，最后验证同一外层控制器下的净增量。以下为原阶段报告。

**[AS-R36ABC2 本轮检查页](abc2_review.md)** · [配对结果 CSV](abc2_comparisons.csv) · [整机分布及消融](b4_posterior.md) · [控制交叉比较](b4_interval.md) · [原始事件日志](../../logs/daily/2026-12-22.md)

本轮已暂停。以下保留此前各阶段和本轮分项索引，独立复核和已见模拟池分别标记。

**[AS-R36ABC1 阶段结论与复核](abc_conclusion.md)** · [闭环](abc_closed.md) · [世界覆盖](abc_lattice.md) · [控制信息分解](abc_orthogonal.md) · [初始学习器](abc_finite.md)

**[AS-R36ABC1 · 下一阶段联合研究方案](abc_design.md)** · [算法推导](abc_worlds.md) · [实验与判定](abc_protocol.md)。原设计与各项实跑分列。

[固定研究入口](../../RESEARCH.md) · [实验定义与迁移对照](../../docs/58_AK60-6到PiPER-H迁移验证.md) · [逐日工作](../../logs/daily/)

**[2026-12-22 阶段审查与复算](science_review.md)** · [E26J 十秒牵引与双退出](e26_reserve.md) · [E26B 六轴联合辨识](e26_model.md) · [E26D 动作差与 E26J 控制归因](review_effects.json)。主问题、技术验证与任务结果分别列示。建议与原登记分列。

**前一阶段 [E20–E25 接续](e20_summary.md)**。独立复核见 [E20F 和 E25R](e20_recheck.md)，另看[等数量对照](e25_recheck.md)、[连续幅度](e20_continuous.md)和[卸载网格通道更正](e20_phase.md)。固定研究总纲不变。

[前期 E0–E19](e_summary.md)。优先核对 [物理辨识](e_retest.md)、[AK 迁移](e_holdfamily.md)、[外力反馈](e_feedback.md) 和 [峰值反例](e_grid.md)。E5 随 E4 发布。E10、E11 已在恢复后复算。

[第二轮判决与复算](revision.md)。旧 M 队列和第二轮开发对照都已结束。分开看 [峰值训练](peakloss.md)、[AK 源端](wave.md)、[H 目标端](samehorizon.md)、[独立读出](tworeads.md) 和 [物理选案](corrector.md)。D7 收在 D5，D8 收在 D6。事件编号与阶段编号分开。

## AS-R36L · 离线开发登记

锁定来源 S 为新生成的异构开发仿真，P 为经校验的非 AK 公开数据，K 为单台 AK60-6 既有实录，H 仅取 PiPER-H v2 的原 train 和 validation 指令节拍，96/12 条。旧 test、外检和视频均不作为训练输入。H 先查时钟、重复和目标角强对照。跨平台按训练折估计尺度，分组以完整轨迹、任务族及仿真父为单位。旧 P29、32、33 仅作历史回归。

首批允许并行核对计量与输入、重演单轴解析解、预设控制器余量和机械臂几何。登记日曾允许自动继续开发仿真、初步迁移与消融，此项已结束。各项技术验证只表明实现可用。没有独立测点的外力、动力学实机上限、带载及未见闭环均保留未测状态。阶段结果按独立事件和日志追加，禁止把旧回放升级为实物确认。

## AS-R36A0 · [测量、来源及首批单轴仿真](stage0.md)

## AS-R36A1 · [单轴归因、构型与神经先导](stage1.md)

## AS-R36A2 · [240 项 H 迁移开发筛查](pilot.md)

## AS-R36A3 · [完整分支、交叉损失与六轴反例](stage3.md)

## AS-R36A4 · [16 步实录回放与 18432 个新模拟父](stage4.md)

## AS-R36Q · [自动队列、四步训练、错配对照与恢复](queue.md)

## AS-R36A5 · [独立 RK4 交叉仿真](stage5.md)

## AS-R36M1 · [四步训练，标定 12 条](long1.json)

12 条标定，16 步有符号版 T5 减 T6 角度 MAE -0.003902 mrad、电流 MAE +1.7058 mA、峰值 MAE +6.5890 mA。错配减 T6 峰值 MAE +0.9068 mA。正号有利于 T6。

## AS-R36A6 · [四因素信息归因](stage6.md)

## AS-R36M8 · [四步训练，标定 96 条](long8.json)

96 条标定，16 步有符号版 T5 减 T6 角度 MAE -0.001292 mrad、电流 MAE +1.2175 mA、峰值 MAE +8.4172 mA。错配减 T6 峰值 MAE +0.4704 mA。正号有利于 T6。

## AS-R36M2 · [四步训练，标定 24 条](long2.json)

24 条标定，16 步有符号版 T5 减 T6 角度 MAE -0.000483 mrad、电流 MAE +1.1669 mA、峰值 MAE +8.1318 mA。错配减 T6 峰值 MAE -0.5810 mA。正号有利于 T6。

## AS-R36M4 · [四步训练，标定 48 条](long4.json)

48 条标定，16 步有符号版 T5 减 T6 角度 MAE -0.000485 mrad、电流 MAE +1.1354 mA、峰值 MAE +6.2665 mA。错配减 T6 峰值 MAE -1.9549 mA。正号有利于 T6。

## AS-R36Z · [四档 96 项多步适配汇总](multistep.md)

## AS-R36D0 · [第二轮结构与数据来源的开发对照登记](design2.md)

## AS-R36D1 · [核查四档模型的峰值反例、事件读取与世界覆盖](evidence.md)

## AS-R36D2 · [复原历史均值并配平时间反转与符号对照](contrast.md)

## AS-R36D4 · [五种事件读出重训与120个目标适配的峰值反例](bypass.md)

## AS-R36D5 · [扩展物理候选、随机替换及校准分层复核](support.md)

## AS-R36D6 · [按轴复核峰值迁移并冻结历史通道做反例诊断](axes.md)

## AS-R36D3 · [48份时序负对照与跨设备电流知识归因](current.md)

## AS-R36D9 · [整类运动留出与相同峰值读出检验](probe.md)

## AS-R36D10 · [定位未激励关节的外推并配平随机主干](ood.md)

## AS-R36D11Q · [锁定四步峰值损失的配对试验](peakplan.md)

## AS-R36D12 · [用本轴电流幅值建立无需预训练的峰值对照](simple.md)

## AS-R36D13 · [分开检验AK跨波形预测与跨设备条件增量](innovation.md)

## AS-R36D14 · [在本机强对照上配平主干与预训练来源](increment.md)

## AS-R36D15 · [分离物理状态校正与选案遗憾](corrector.md)

## AS-R36D16 · [整种AK波形留出后复核时序信息是否进入主干](wave.md)

## AS-R36D11 · [72个峰值辅助头及144个逐轴配对复算](peakloss.md)

## AS-R36D18 · [拆解峰值高估与时刻偏移并复核计算差异](overshoot.md)

## AS-R36D17 · [修正验证索引并按同一时距检验跨设备电流迁移](samehorizon.md)

## AS-R36D19 · [拆分轨迹与峰值读出并复算四档基线](tworeads.md)

## AS-R36R1 · [固化第二轮判决、双输出基线和接续核验](revision.md)

## AS-R36E0 · [登记机电方程残差和五组权重迁移对照](e_plan.md)

## AS-R36E2 · [生成四组独立双惯量父和三案连续参照](e_plant.md)

## AS-R36E1 · [枚举五组跨源替换并重训目标读出](e_layers.md)

## AS-R36E3 · [把驱动与阻尼残差写入可微双惯量状态转移](e_dynamics.md)

## AS-R36E4 · [训练33个方程内残差模型并核对普通与随机主干](e_coupled.md)

## AS-R36E6 · [细分首个因果块及标定量并登记新种子复核](e_graft.md)

## AS-R36E9Q · [登记按时间和测点加权的可微物理更新](e_reliability_plan.md)

## AS-R36E7 · [六个新源种子复核首块及V和输出投影的移交](e_repeat.md)

## AS-R36E8 · [配对拆开时间队列与不可预知外力](e_queue.md)

## AS-R36E9 · [验证测点加权进入物理求解及三次非线性强对照](e_reliability.md)

## AS-R36E10 · [恢复后核对冻结网络的新根与迭代预算](e_fresh.md)

## AS-R36E11 · [补完断电前的MLP与GRU对照评分](e_architecture.md)

## AS-R36E12 · [交叉检验初始估计和后续用权并登记新根](e_release.md)

## AS-R36E13 · [两组新仿真复核首次用权及迭代后释放](e_retest.md)

## AS-R36E14 · [核对单父与批量推理耗时及后端选择一致性](e_time.md)

## AS-R36E15 · [等标定量复核AK首块对未标定运动族的增量](e_holdfamily.md)

## AS-R36E16 · [分开评价未知方向、错误脉冲假设与选案风险](e_pulses.md)

## AS-R36E17 · [验证延后反馈、提前卸载及相同历史下的反例](e_feedback.md)

## AS-R36E18 · [用两种受力时长共同判别动作及峰值负担](e_duration.md)

## AS-R36E19 · [跨十二种持续时间复核并定位第6518号父的反例](e_grid.md)

## AS-R36R2 · [固定阶段2和3的证据边界及断电恢复后的复核入口](e_summary.md)

## AS-R36E20Q · [登记外力幅度、持续时间、机电偏差与六轴分支](e20_plan.md)

## AS-R36E20A · [独立标定外力矩幅度与驱动、传动修正误差](e20_calibration.md)

## AS-R36E21 · [连接六组电驱、弹性传动和完整六轴质量矩阵](e21_arm.md)

## AS-R36E20B · [配平动作预算并重演幅度、时间和机电区间](e20_decisions.md)

## AS-R36E22 · [比较六轴协同换姿、对角近似及提前释放](e22_choice.md)

## AS-R36E23 · [用相同半量前史核对六轴反馈与提前撤回](e23_feedback.md)

## AS-R36E20C · [联合估计受力起点与幅度并配平严格可选动作](e20_onset.md)

## AS-R36E24 · [检验六轴全局峰值、逐轴负担与严格否决](e24_guard.md)

## AS-R36E20D · [连续幅度验证和相同十七案的反馈增量](e20_continuous.md)

## AS-R36E25 · [用六维局部优化生成协同姿态并逐情景核验](e25_allocation.md)

## AS-R36E25V · [固定改动数量与候选复核六轴积分精度](e25_recheck.md)

## AS-R36E20E · [复核四十五个卸载时间并修正追加否决通道](e20_phase.md)

## AS-R36E20FQ · [冻结修正后版本并登记两条新根复核](e20_recheck_plan.md)

## AS-R36E20F · [冻结单轴和六轴策略后换新仿真根复核](e20_recheck.md)

## AS-R36R3 · [固定E20至E25判决与六轴接续及回归核验](e20_summary.md)

## AS-R36E26Q · [登记六轴学习型机电辨识与持续牵引独立对照](e26_plan.md)

## AS-R36E26A · [生成六轴耦合辨识历史和全机参数灵敏度](e26_history.md)

## AS-R36E26B · [训练六轴联合估计器并复核独立轨迹和物理强对照](e26_model.md)

## AS-R36E26C · [锁定被动弹性测力、两秒持续指标和配对动作预算](e26_protocol.md)

## AS-R36E26EQ · [登记十秒保持、突然松脱及独立时序压力复核](e26_extended_plan.md)

## AS-R36E26D · [分离六轴换姿和模型辨识的两秒持续张力收益](e26_pull.md)

## AS-R36E26E · [复核十秒张力和联合覆盖并记录突然松脱失败](e26_long.md)

## AS-R36E26F · [新旧值根配平求解预算并检查控制差异来源](e26_stale.md)

## AS-R36E26G · [冻结原选案核对突然松脱与测力触发后的退出](e26_drop.md)

## AS-R36E26V · [复核积分步长、长时反例与实际选案耗时](e26_runtime.md)

## AS-R36E26H · [在同一动作上双路径筛选并复核十秒，两种退出均须通过](e26_dual.md)

## AS-R36E26L · [在共同轴向力与握点位置下复核力臂及瓶颈变化](e26_lever.md)

## AS-R36E26J · [独立根复核退出余量、十秒牵引和模型增量](e26_reserve.md)

## AS-R36REV1 · [科学问题、创新假设与闭环证据审查](science_review.md)

## AS-R36ABC1V · [单轴信息、点估计和分支反馈的第一次复核](abc_value.md)

## AS-R36ABC1B · [完成 24 份有限支撑联合学习与复核前签收](abc_finite.md)

## AS-R36ABC1R · [同族与库外的固定版本复核](abc_frozen.md)

## AS-R36ABC1LQ · [登记十拍反馈的实际执行分支对照](abc_loop_plan.md)

## AS-R36ABC1S · [配对连续条件下的世界覆盖与学习抽样](abc_lattice.md)

## AS-R36ABC1L · [连续十拍控制与反馈来源独立复演](abc_closed.md)

## AS-R36ABC1A · [按历史分配世界范围及五组机电信息价值分解](abc_adaptation.md)

## AS-R36ABC1O · [分离惯量和限幅的七变量信息试验](abc_orthogonal.md)

## AS-R36ABC1Z · [独立复位标定、完整对照回查与单轴阶段结论](abc_conclusion.md)

## AS-R36ABC2Q · [连续机电世界与零增负担控制开发登记](b2_protocol.md)

## AS-R36ABC2V · [连续机电模拟与同等负担下的跟踪余量](b2_space.md)

## AS-R36ABC2D · [连续隐量、干预配对与学习前核验](b2_learning.md)

## AS-R36ABC2P · [稳健物理点估计与八项负担反例](b2_points.md)

## AS-R36ABC2A · [主动激励的全段负担与信息动作上限](b2_probe.md)

## AS-R36ABC2B · [连续物理提议、联合训练和首批开发选择](b2_worlds.md)

## AS-R36ABC2U · [连续后验更新和任务内主动辨识](b2_online.md)

## AS-R36ABC2H · [未触发限幅时的物理相容区间](b2_censoring.md)

## AS-R36ABC2I · [连续限幅信息与逐点负担限制的差异](b2_bound.md)

## AS-R36ABC2C · [反馈数值更正与控制器强对照](b2_stable.md)

## AS-R36ABC2F · [登记相同强控制器的两根独立复核](b2_confirmation.md)

## AS-R36ABC2K · [完成第二组 24 份作用读出并锁定复核版本](b2_registry.md)

## AS-R36ABC2R · [同控制预算的独立双根与两拍反向案例](b2_results.md)

## AS-R36ABC2G · [十二拍更新与替换一拍的余量](b2_live.md)

## AS-R36ABC2J · [机制与首动作双干预、真实后续反馈控制标签](b2_suffix.md)

## AS-R36ABC2W · [相容机电世界内的虚拟闭环与首次干预](b2_virtual.md)

## AS-R36ABC2T · [控制时机与真实续策学习入口](b2_timing.md)

## AS-R36ABC2Y · [相对强物理首次改案的等待价值](b2_wait_room.md)

## AS-R36ABC2M · [已到观测下的时机学习与同父检验](b2_clock.md)

## AS-R36ABC2L0 · [多次真实反馈与联合机电相容区域的试验协议](b3_protocol.md)

## AS-R36ABC2L1 · [逐拍真实反馈重新执行与三种子八版读出核验](b3_closed.md)

## AS-R36ABC2L2 · [联合限幅与漂移的连续相容区域和误诊](b3_geometry.md)

## AS-R36ABC2L3 · [联合分布的硬截面控制与连续软证据训练](b3_law.md)

## AS-R36ABC2A2 · [回摆期间的付费主动辨识与全条件重建](b3_recovery.md)

## AS-R36ABC2L4 · [定位控制分歧与后续反馈造成的损失](b3_disagreement.md)

## AS-R36ABC2L5 · [完成连续分布 24 模型的截断识别核验](b3_calibration.md)

## AS-R36ABC2L6 · [真值权限分解与逐拍改进恒等式](b3_privileged.md)

## AS-R36ABC2N0 · [六种机制条件下 16 维连续世界生成和更新](b4_model.md)

## AS-R36ABC2S0 · [登记未知换载时刻与漂移起点的配对扩展](b5_plan.md)

## AS-R36ABC2S1 · [相同前缀下未来事件的信息差与本轮暂停边界](b5_pairs.md)

## AS-R36ABC2A3 · [主动动作的完整控制效果与交互量](b3_paid.md)

## AS-R36ABC2C2 · [一次干预后交还原策略的全部分支复核](b4_recourse.md)

## AS-R36ABC2L7 · [分离限幅水平和漂移率分布更新的控制效果](b3_refresh.md)

## AS-R36ABC2N1 · [整机后验均值的同控制器比较](b4_point.md)

## AS-R36ABC2N2 · [相关整机世界执行的同预算负例](b4_cloud.md)

## AS-R36ABC2N3 · [固定估计器与固定区间的交叉核验](b4_interval.md)

## AS-R36ABC2N4 · [核验整机六版三种子和十四份分布结果](b4_posterior.md)

## AS-R36ABC2END · [完成已排队实验并暂停，交付单轴检查页](abc2_review.md)
