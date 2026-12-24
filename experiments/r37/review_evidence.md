# 审查记录｜范围、分母与复核路径

**AS-R37REV1 · 2026-12-24 · [结论](science_review.md) · [结果](review_results.md) · [下一步研究判据](review_design.md)。** 本次只分析在 D57 已生成的合成结果。未改实验或队列程序，没有重启训练、模拟、外检或任何设备。一次技术审查，含不同计算路径的复核。它没有增加独立数据或独立评审人数。

## 交付物完整性与科学结论分别判断

- 版本 [b102935](https://github.com/kaiwen123-yang/ActuatorScope/tree/b102935b68e50201032b66bc899e302b59be458e)。wave0–102 共 103 波、1,749 任务、6,103 依赖、3,979 个登记输出。当前 1,745 个成功、1 个报错、3 个受阻。逐项查成功回执的参数、退出码、日志、来源波次、时间和文件清单。核对 6,048 条已执行依赖顺序，3,975 个登记文件（774,328,003 字节）与其摘要相符。登记文件可能是更大数据的索引，字节数不代表服务器数据总量。
- [wave74](wave74.json) 的最后汇总在 [reconcile37.py 第 59–108 行](../../tools/r37/reconcile37.py#L59-L108) 中使用只覆盖 wave0–71 的目录，却遍历全目录旧失败回执。7 份历史失败中，primary_review.prior1 属 wave72，在该目录外触发断言。7 份旧记录的对应任务现均成功。未改动旧记录，也没有绕开该断言伪造签收。
- 缺少的是 wave74 的 audit/final.json、wave84 的 audit/delivery.json、wave98 的 audit/all.json、wave102 的 audit/ledger.json。因此全图最终核验仍未签收。恢复时先处理核验范围及旧回执归属，按依赖只核对仍缺的报告，不应重训。此处不给启动命令。
- 另见[历史复算与版本说明](validation.md)。部分任务使用旧版入口。源码差异集中在先前的反馈、迁移、时序、核验及在线接口，当前源码哈希不等于所有早期运行入口。单例按 [wave78](wave78.json) 修订和 [wave83](wave83.json) 的有效名单取值，保留曾作废记录。
- 回执核对到 99 份权重、239,616 次更新。B1 为 [36 份](b1_weights.csv) 和 [864 条轮次记录](b1_epochs.csv)，B2 为 [24 份](b2_weights.csv) 和 [192 条](b2_epochs.csv)，B4 [12 份](b4_weights.csv)，B6 [15 份](b6_weights.csv) 和 [180 条](b6_epochs.csv)，C15 [12 份](c15_weights.csv)。B1/B2/B4/B6/C15 各模型分别训练 24/8/16/12/20 轮。此前的 core 是 B1 主模型子集。不能把 192 条、240 条跨模型轮记录写成单模型训练轮数。

## 数值核对

原主判统计单位为模拟父。每个父的两条历史、控制器、时间点和种子嵌套。每对方法在同一个父内先按规定平均，改善为正。配对差 d 的单侧下界使用均值减 t 分位数乘样本标准误，自由度 n−1，尾概率 0.025/m，m 为每个登记家族的比较数。对称上界小于零用于标记反方向。不同家族共享根、权重和方法，未做跨所有家族的统一推断。下界不为正不能证明等价。三种子不能确定未来训练的方差。无实机抽样推断。

|数据|本次核对|结果及限制|
|---|---|---|
|B1 主判|回看 [原 108 项](primary_paired.csv)和[此前逐父复算](check_primary.json)|已存复核最大差约 3.56e−15 mrad，先前严格正号计数有浮点平局问题|
|新根 P1、P2|读取 14 种方法各根保存分数及模型预测索引，按 192、96、48 三族复核 [336 项](held_checks.csv)|均值、上下界、最差 5% 平均与表最大差低于 5e−13|
|新四组连续控制|从 588 份执行组合的已存轨迹读取两臂，共 602,112 回合。重新以原参考计算采样跟踪 RMS、任务和含前史采样电流与轴矩峰值和 RMS、帧内负担。逐父对照已存收益、任一负担增加，另比 [212 行控制表](endpoints_control.csv)|逐父跟踪差小于 1e−9 mrad，负担事件一致。2,048 个独立父，与留出律预报共用|
|连续执行比较|从已存父级分数核对 [C12 的 1,200 项](endpoints_primary.csv)、[C14 的 525 项](suffix_joint_primary.csv)和 [C17 的 256 项](forcecontrol_primary.csv)，含关联轨迹摘要|共 1,981 项均值、上下界、最差 5% 的最大差小于 2e−12。与上一行的逐轨迹检查有重叠|
|P2 选律|另读 full 与 GRU 四根三种子的锁定预报、独立反馈结果和帧内统计|重算改选、采样、帧内三项，与保存的逐父指示均值逐项一致|

### 本次四张核对表

这些分解均在读过结果后提出。即使在分解内部作了多重比较校正，仍然只用来设计后续检验。没有改动原登记的主判。

1. [review_b1.csv](review_b1.csv)。在 results/report_full/metrics.csv 中按原 [primary_paired](primary_paired.csv) 出现的组和指标取唯一 25 个键。每个方法 25 行，19 种方法共 475 行。以同键均值严格比较 port 和消融，计数只描述方向。
2. [review_forks.csv](review_forks.csv)。在 moments/fresh/control 中读取 full、gru37、port、composed 的 retain_dense 和 restart_dense，种子 6101–6103。每臂收益 g 为 dev 与该方法在原参考前 20 拍上的跟踪 RMS 差，单位 mrad。两方法差 d=g₁−g₂。以实际命令绝对差超过 1e−7 rad 的最早时刻分为首拍、之后、从未分开。每类贡献为指示量乘 d 再对全部记录平均，三项之和还原原差。按两臂和三种子平均得到父差，超过 ±1e−7 mrad 才记方向，worst5 取最差的向上取整 5%。在同父计算继承和重置规则下的 d 之差。三对、四根、两种对比共 24 项，各根 n=512，给出按 m=24 对称区间，all 只列等权汇总。分歧是执行后分组，贡献不是因果归因。
3. [review_change.csv](review_change.csv)。只看 unannounced、retain_dense。每父两臂的已发指令、报文、目标和传感噪声逐值对齐。核对各方法在切换当拍及以前，同一父两臂指令差在 1e−6 rad 内。按臂算两方法跟踪增益差，再按变化臂减未变化臂，种子在父内平均。七对探索区间 m=7，512 父。与 cloud 比较时沿用同一物理结果。模型与规则的额外投入未配平。composed 对 full 的交互下界只有 0.000016 mrad，预定直接比较没有通过，不据此升级结构。
4. [review_laws.csv](review_laws.csv)。按 [score37](../../tools/r37/score37.py#L34-L94) 先算每条虚拟轨迹的性能，再按解释质量聚合。相对 L1，要求预测采样四项增量都不超过 1e−7，选预测跟踪 RMS 最小者。按真实反馈执行的 L1–L3 轨迹计算采样或帧内任一负担增加。L1 自比增量为零，故以改选次数作条件分母。记录数为历史臂与种子组合，parents 后缀为跨两臂与种子去重的父数，per_seed 按 6101–6103 顺序。dense_above_001 为绝对增量超过 0.01 A 或 0.01 N·m 的敏感性计数，未重新选择动作，也不表示实机可接受阈值。

## 公开数据和受控来源

已有环境下只需核对，不能用历史命令授权新作业。公开表来自 [report37.py](../../tools/r37/report37.py) 的既有汇总接口。各 index 内 original 指受控汇总的原始摘要，parts 对应公开 CSV 的 LF 版本，不能拿换行方式不同的两个字节串直接比较。公开表足以复查各组均值和原判方向，精确的跨方法配对与首次分歧复核还需要受控数组。

|内容|索引与复核文件|
|---|---|
|给定输入与长静置|[原分组](primary_index.json) · [交叉](preloads_index.json) · [时长配对](preloads_paired.csv)|
|B2 反馈监督与新任务|[原根](credit_index.json) · [四个新根](transfer_index.json)|
|B6 与组合模型|[新根](held_index.json) · [数值检查](held_numerical.csv) · [种子](held_seeds.csv) · [误差分解](held_components.csv) · [同史分解](common_index.json)|
|连续闭环|[已见任务](suffix_index.json) · [新任务](endpoints_index.json) · [种子](endpoints_seeds.csv) · [尾部](endpoints_tails.csv)|
|负担模型|[单次](force_index.json) · [连续](forcecontrol_index.json)|
|计时与实例|[单次](live_index.json) · [独立回放](solo_index.json) · [等待](delay_index.json) · [交换耗时](service_index.json)|

复核时先核查 RUN 的基点、波次回执和 summary 文件。B1 对应 table_full 和原 table_primary，B2 对应 credit_report、summary_all，B6 对应 compare_new_dynamics，连续控制对应 new_control_totals、suffix_table_all、effort_control_report。P2 选律使用 moments/fresh/pred 和同目录上级的反馈真值。此处没有重新训练或模拟。任何复算前保留原失败、旧签名、唯一权重、受控输入与原始输出。
