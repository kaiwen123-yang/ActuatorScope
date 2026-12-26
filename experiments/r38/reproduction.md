# 查证本轮结果

AS-R38H5 · [研究范围](close_scope.md) · [所有事件](README.md) · [历史与发布附件](history.md) · [12 月 26 日工作记录](../../logs/daily/2026-12-26.md)

本页供查证，不构成启动新实验的指令。用户要求本轮结束后暂停。新会话先看根目录 [AGENTS.md](../../AGENTS.md)、[研究主线](../../RESEARCH.md)和[本轮入口](README.md)。不要按较早的“下一步”自行开队列。

## 1　不需要服务器数据的检查

在完整仓库中，以想查的提交为准。以下命令只读 Git 或在内存重建旧结果。

```bash
python -B tools/r38/public_audit38.py HEAD
python -B tools/r38/public_audit38.py HEAD --all-objects
python -B tools/r38/legacy38.py
git log --oneline --grep=AS-R38U15
```

- [公开检查](../../tools/r38/public_audit38.py)针对 R38 这一段的提交。若当前主线已经继续演化，请将 HEAD 换成待审的本轮完整提交号。需要保留从 a830f4f 起的主线历史。--all-objects 还要求 [H1](inventory.json) 列出的分支和标签所指对象都在本地。按每个对象的类型、长度和内容重算 Git 摘要，覆盖未展开路径。同时查实验入口、日志事件、仓库链接、图表输入、Python 语法及 JSON 和 CSV 结构。不会把仓库路径存在当成数值正确。
- [旧结果复原](legacy.md)在内存核对 48 份早期导出。未给 --restore 时不写旧结果。六个 GitHub Release 附件要分别按 [release 清单](releases.json) 的 tag、name、bytes、sha256 查证。P15 与 D54 是原有单项结果，S/T 的 38 项是回执摘要，不包含全部逐父轨迹。复查元数据不需要反复下载原包。
- 九张图由 [绘图程序](../../tools/r38/evidence_figures38.py) 从公开汇总重建，另见[读图顺序](figures.md)。执行会重写图和说明，应在允许生成图的环境中运行。此处不需要专用字体文件、原始记录或 GPU。

## 2　D57 现有工作区先看什么

先在原受控环境加载 RUN，并确认 CODE 是对应研究检出。D57 使用独立索引、局部工作文件和共享 Git 对象目录，发布头记录于 RUN 的 base。工作目录未展开的文件不代表有意删除。不要通过整树暂存、硬重置或覆盖同名工作区来处理这种状态。服务器直连 GitHub 使用 AutoDL 官方学术加速。

```bash
cd "$CODE"
export CODEX_HOOK=0
base=$(cat "$RUN/base")
git diff --cached --stat "$base"
git ls-files -o --exclude-standard
git ls-remote --exit-code https://github.com/kaiwen123-yang/ActuatorScope.git refs/heads/main
python -B tools/r38/public_audit38.py "$base" --all-objects
python -B tools/r38/receipt_audit38.py --status
tmux list-sessions
nvidia-smi
df -h "$RUN"
```

这些命令不启动训练。tmux 会话存在仅说明进程仍在，退出仅说明进程不在。核对 RUN 下 r38/logs 与 r38/state 的实际退出码、签收及文件。M 图的任务收据另在 r38/memory/state。按脚本的 [依赖检查](../../tools/r38/receipt_audit38.py) 不带 --status 时会读取每一件已登记产物并核对摘要，存在尚未完成的任务即返回非零。--json 可打印完整结构。--status 跳过大文件内容摘要，仍检查源码、输入回执、依赖顺序及文件存在。脚本本身不修改任何输入或任务，不补写旧收据。

这个检查只覆盖 19 张使用 queue38 格式的作业图。专用的闭环、风险、因子、补充记录、前缀勘误等还有自己的锁、核算脚本和表。不能用 19 张图上的作业数冒充全项目实验数。观察到最早的 106 个数据任务和 8 个训练前置项没有 dispatcher 摘要。保留 not_recorded，不拿现行调度程序倒填。已有任务的代码、命令、输出和输入仍按原回执验证。调度器的 CPU 余量修正见 [原日志](../../logs/daily/2026-12-26.md)。

## 3　具备原始输入时的依赖顺序

这些是本轮的复算说明。单独下载公开代码无法还原私有 CAN 记录、PiPER-H 控制记录或所有历史权重。D57 的原 RUN、旧条目、训练续点、仿真分组、真实输入和失败收据须保留。运行程序须启用 Python 断言。使用原 PyTorch CUDA、NumPy、SciPy、g++、nvcc 和系统共享库。旧 R36 的七份冻结源先用 `PYTHONPATH=tools/r36 python -B -c 'import common; common.verify()'` 核对，尤其不要重写 RESEARCH.R36B.md。

|顺序|原入口及依赖|从什么证据判断|
|---|---|---|
|历史|[H1](history.md)、[D1](signals.md)、[R37 回执](r37_ledger.json)|所有分支和附件的覆盖。R37 的 1 项误报、3 项受阻与实际轨迹完整性分开|
|最初开发与理论|[开发分组](data.md)、[修订](revision.md)、[预报](forecast.md)、[信息](information_plan.md)、[主动](active_plan.md)|data → training → forecast。先锁输入、后锁预测，最后才计算真实反馈，主动辨识要扣除激励代价|
|第一套控制|[原控制](loop.md)、[方向](direction_plan.md)、[分离](separation_plan.md)、[实际时钟](service_result.md)|沿原控制脚本、初始与实际决策分开。不同等待不合并|
|N、J|[N 数据](latent_plan.md)、[状态教师](latent_teacher.md)、[训练](latent_train.md)、[预报](latent_forecast_plan.md)、[控制](latent_control_plan.md)、[风险选择](latent_risk_plan.md)|latent_data → latent_targets → latent_train → latent_forecast。J 的训练、校准和复核需分根；登记与入选策略看 [J7](policy_result.md)|
|程序变化和时域|[X](firmware_plan.md)、[轻量耗时](light_plan.md)、[修订程序](adaptation_plan.md)、[时间对照](horizon_plan.md)、[三处作用](factor_plan.md)|firmware_forecast 和独立控制，horizon_data → horizon_train → horizon_prediction。与程序变化的试验区分。T 的等时域结论优先于 N 的初次跨时域比较|
|原有自采与公开记录|[来源](records_plan.md)、[适配](response_plan.md)、[跨波形](transfer.md)、[额外实测](real_extension.md)|先核对原件和整条分组，再建训练输入。U 与 M 的自采读出依赖已签收的 160 拍输入和另一波形的标签|
|U|[程序物理与数据](program_joint_plan.md)、[拟合](program_training.md)、[预报和控制](program_eval.md)、[实例](program_cpu.md)、[更正](prefix_u.md)|program_data → program_training → program_forecast → program_control → program_cpu。旧对照需要 T 的两种 long 版本；guard 沿用 J7 冻结权重。数值复核保留原始表|
|M|[M1](memory_plan.md)、[实现](memory_implementation.md)、[更正约束](prefix.md)|U 的 drive、neural、nodiff 作为初始化，memory_training 与单独的 memory_data38 输入均完成后接 memory_forecast → memory_control。原版和数值复核分别留档|
|外测接触|[来源](contact_source.md)、[可见信号](contact_pilot.md)、[跨日协议](contact_plan.md)、[训练日](contact_fit.md)|先按数字编号核对包，3 日拟合、4 日先锁预报后评分。保留原时钟和重复区间。不能加入原公式没有的外测输入|

各文档中的实验命令是原执行方式。已经完成的图直接用 verify，不重新运行。原 U 的 queue38.py 与 M 的 memory_queue38.py 使用不同的调度锁。上游完成条件由真实退出码、任务图及输出内容共同确定。没有用时限宣告后台成功。任何再运行都需要核对用户当前是否要求恢复、现行版本和已有状态。没有需求时不清理训练所需唯一文件，不重复归档。

## 4　不能从非零退出码或重跑成功反推科学结论

|最初失败|处置和证据|
|---|---|
|structural、pilotg、training|GRU 取错维数属性，修正后有 structural2 和 pilotg2。CPU 拥塞时 21 个正式拟合均未开始，只中断空闲分发器，退出码 130。调度留余量后 train2 接续，保留原退出记录|
|timing_real、forceoffset|TMotor 源列数不一致，按真实字段读取。OMX 历史斜率分母相差 1e−8，按两种原始定义对账，原验证容差不改，见 [R11](offset.md)|
|value1、nprobe0、nprobe1|候选延迟张量复制及两次低精度检查未过，改正维度，评估用 FP32，训练与评价精度分开，见 [A](active_result.md) 和 [N](latent_train.md)|
|riskaudit、factorpilot、factor|复核数组的 13 项与 4 项列数不匹配，推断态遗漏、模块别名未加。修正和先导后完成 [风险核对](policy_result.md) 与 [全因子](factor_result.md)|
|xfcpilot、xfforecast、xfcontrol|主机与 CUDA 数组转换重复及推断模式遗漏。保留 [33 个原失败与 20 个受阻](firmware_plan.md)，恢复前核对未产生预测与控制得分。原判据不变|
|pressprobe、pressdata|外部数据分段中断使上游非零，原依赖随之停止。改用可续读实现，按同一字节范围和 CRC 校验，不清除失败记录|
|U 的普通递归方向菜单|这一次原进程本身成功，但不能把相同首命令的数值误差解释成力矩变化。必须用 [U15](prefix_u.md) 复核并保留原值。这是为什么还要单独做科学自审|

失败重试不增加研究分母。报告数字必须区分父、重复臂、模型种子、窗口、动作、预报与实际执行。若只有一条实际记录，增加滑动窗口不能增加设备数或实测次数。

## AS-R38H6　不用规划器的计分函数，再核对一次

[算术核验](../../tools/r38/review_math38.py)可按指定提交读公开结果，或在受控环境核对已锁原始记录。这里只是数值复核。参与开发的同一会话不能因此称为独立同行评审。

- 以 0260ab8e397dc85e4aba10232d63e0139abd1df4 为阶段提交，用 `python -B tools/r38/review_math38.py 0260ab8e397dc85e4aba10232d63e0139abd1df4 --public --program-only` 检查 J7 校准与复核各 76 行、U 交互误差恒等式、校正族、原表及修正表。用 60 位十进制乘积验算条件风险证据，按两类最差合格收益和校准准入重新确定两个方案。不需要受控波形、Python 科学计算包或 GPU。
- 在 D57 原环境去掉 --public 会再读锁定输入、偏移、已执行波形及各自回执。从原初态只用双精度物理对象重建 dev，分别由已到报文和有效计划重建每一拍发送值。另算 12 个负担、受损、触发、改令后事件、最坏与尾均值，使用 Student t 区间函数复核原表及更正后的比较。使用相同的物理对象，不能排除公共模型失配。程序不拟合任何模型，不改变控制决策，不覆盖结果。
- [当前阶段结果](program_arithmetic.json)中 52,656 个标量数值对账最大差 1.54e−12 以内。U 原执行和更正展开 491,520 条路径、9,830,400 次发令逐值一致。核验原始 1,920 项和更正的 160 项，实际发布判读只替换相应 160 行，不能算 2,080 个研究比较。独立样本仍为 2,048 个父。
- M 对应表和同前缀更正全部签收后，使用该结果提交号并去掉 --program-only，检查两条完整证据。若另有新的提交，继续以审查时冻结的提交为准。

## AS-R38H7　19 张作业图与两套控制复算

[任务图和原始退出记录](graph_check.json) · [给定提交上的算术复核](model_arithmetic.json) · [脚本](../../tools/r38/review_math38.py)

D57 执行 `python -B tools/r38/receipt_audit38.py --json`。当前 19 张图上 987/987 个任务、5,643 个不同输出位置逐字节复核，总计 54,501,579,988 字节，依赖顺序及摘要 1,955 条。没有把旧版 33 个失败和 20 个受阻重记为成功。外层进程码按图核对当时的阶段记录，公开接触数据下载等独立流程不在这些图内，也不在此宣布完成。

|任务图|作业|输出件数|职责|
|---|---:|---:|---|
|data、training、forecast|180|662|第一轮持续修订和分布外外环预报|
|latent_data、latent_targets、latent_train、latent_forecast|273|1,080|N 的信号、内部监督及机电传播|
|firmware_forecast|53|602|X 未知程序与时钟|
|horizon_data、horizon_train、horizon_prediction|158|675|T 的等时域更正|
|program_data、program_training、program_forecast、program_control、program_cpu|226|1,697|U 的命令、力、真实反馈仿真及单实例|
|memory_training、memory_forecast、memory_control|97|927|M 的持续状态、未见预报和闭环|

在 [b6e83a7](https://github.com/kaiwen123-yang/ActuatorScope/tree/b6e83a76336c114f9dcbed091359e3ed71e034d3) 的 28 张指定表上运行 `python -B tools/r38/review_math38.py b6e83a76336c114f9dcbed091359e3ed71e034d3`。U 与 M 分别 9,830,400 和 5,570,560 个发令按当时收到的报文、当前参考、上一指令、限幅与承诺前缀重建，逐值相同。含数值复算共 770,048 条记录、15,400,960 个时刻，不是 770,048 个独立父。共 87,184 个数值核查，最大差小于 1.54e−12。原 3,040 项配对比较中重算替换了 240 项，均保留原始结果。以上只说明申报的数量、选择、时序和计算可以核对。共同的模拟器假设、统计功效、能否跨程序和跨实机仍需要科学审查。
