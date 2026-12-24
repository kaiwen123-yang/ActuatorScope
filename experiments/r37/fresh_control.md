# AS-R37C12 · 两种机电转移、两种观察状态和连续反馈的实际代价

2026-12-24。先登记四个 [B8 新开发根](fresh.md)，共 4 × 512 = 2048 个独立父。同一批设备上的 L1–L3 只检验预报。实际控制全部用共同 dev，同样的目标、初态、外生切换和未来传感噪声，各自执行 20 拍。未把先验模型的虚拟发令当作实际测量。在未通知切换的根上，切换之前的可见前缀相同，必须给出相同首动作。按同一物理时刻切断，评价负载跟踪 RMS 及各项负担。

[逐拍独立执行](../../tools/r37/fresh_control37.py)。每个外环只发本回合第一条，得到自己发令后的报文，再继续更新。保留 dev、[17 个单拍候选与 17 个反馈曲线候选](control.md)、[帧内负担](interval.md)、[反馈方案后续继承](suffix.md)。每个方法只读自己已有的历史和虚拟未来。B6 各转移版本吸收实际报文时用原 B1，同一切点的自主预演使用相应区间转移。composed 与 full 用相同 B4 双组状态。参数、积分与修正都不进入真实设备。

## 交叉设计与主对比

- 物理 cloud、旧 equal、gru37、port、两套接续闭环监督、full、moment、同大小直接修正 direct、composed 共十种估计，各对 pulse、shape、restart_dense、retain_dense。配对比较中修正权限和候选数相同，解释数、滚动预报步数和计算时间分别列示。
- 附加 mid 和 both 对 cloud、equal、port、gru37、moment。常量、无额外教师、去交互只执行 retain_dense。以上共 147 个模型种子规则组合 × 4 根，每根两臂各 512 父，合计 602112 个模拟回合。新增的控制任务不会增加 2048 这个独立分母。
- **只换估计器。** 各在 shape 和 retain_dense 下，moment 对 port、direct、gru37、equal、portclosed、gruclosed，composed 对 full 与 moment。共 2 × 8 = 16 项方法组合。
- **只换控制器。** port、full、moment、composed 各自比较 retain_dense 与 restart_dense，共 4 项。先前观察到的跟踪和负担相反方向都要保留。
- 每组比较跟踪收益、任务与含历史采样各四项负担、帧内四项负担、发生任一负担增加的父比例和有跟踪退步的父比例。20 组 × 4 根 × 15 = 1200 项。按独立父配对，方向统一为正数更好，给出单侧 0.025/1200 校正下界。另列实际发令比例、首拍不同、仅规划后续、最差尾部和个体反例。仍为开发结果。

[wave69](wave69.json)生成各任务 dev 的真实执行，[wave70](wave70.json)在相应预报签收后自动运行该模型的反馈实验。先运行 `R37_SLOTS=1 python -Bu tools/r37/queue37.py run wave69`，再运行 `R37_SLOTS=2 python -Bu tools/r37/queue37.py run wave70`。依赖和已有会话先按 [交接](handoff.md)核对，不设运行时限。

[wave71](wave71.json) 依赖全部 147 组闭环执行。使用 `R37_SLOTS=1 python -Bu tools/r37/queue37.py run wave71` 接续 [成对统计](../../tools/r37/fresh_control_table37.py)。同一任务每个方法的 dev 回放代价应逐值一致。所有首次偏离时刻的历史数之和应等于总回合数，0 表示整段未偏离。任务表的风险取父内任一臂、跨种子平均，affected 为跨种子的并集，逐臂改善比例另算。控制操作均在离线模拟器中执行。
