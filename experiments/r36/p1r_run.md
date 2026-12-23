# P1R　决策、可辨识性和在线接续

**AS-R36P1R3 · 2026-12-23 · P1 离线仿真。** [数据与主判](p1r_plan.md) · [共同转移](p1r_train.md) · [A 的信息比较](../../tools/r36/p1r_probe.py) · [B 的单例入口](../../tools/r36/p1r_online.py) · [C 的作用与预算](../../tools/r36/p1r_actions.py)

## A 如何决定是否试探

在独立的 398002 根，第 112 拍时点锁定同一套惯量假设、权重、B 的先验和记忆。候选在四拍后进入相同的十拍任务。先预测等时等待后的四种任务动作。将预测相对物理均值的增量共同施加于八个可能惯量的模拟任务运动，得出各自偏好的动作。这样得到行动分歧的代理量，不是严格的神经后验。若两次独立抽取的权重质量中，动作偏好不同的概率小于 0.02，选择等待。否则以两者误用对方动作的损失、质量乘积和四拍传感响应的白化分离度，比较等待与正负两种探测。没有超过等待时也选择等待。正向为 0.045、0.045、−0.022、0 rad，反向取负。

所有分支先行生成，模型不能依据其他分支的实测报文挑选。读反馈时只使用所选择探测的四个有效包，屏蔽时 A 先验质量保持，B 仅按同一命令运行。四拍前置时间和电流、轴矩均计费。每种模型按自身的选择与同探测屏蔽、等时等待、相同触发机会随机方向、全体等幅随机方向比较。四个对照各自包括无约束和负担约束两版，按八项单侧 0.025/8 分别报告完整 14 拍跟踪 RMS 增益。先导物理规则触发率约 1.7%，为避免将未触发看成信息无用，另列所有对象固定随机方向及等待的读或屏蔽对照，单独按四项校正。不是新的模型选择条件。

## B 使用同一机电状态

Online 用最初 48 个指令和三通道已到报文校准。predict_step 在输入新反馈前给出预测，consume 随后接收一次报文，缺失时传 None。没有待消费预测时再次写入会被拒绝。forecast 和 compare 只读当前状态，候选互不共享未来结果。suggest 在实际探测报文到达之前比较潜在计划。初始标定仍依赖 GPU 固定布局，标定后的单例推演使用 CPU 双精度物理轨迹。与批量 CUDA 物理参考做数值差异报告。

## C 从给定动作中选择

open 最小化预测的十拍负载角相对零位 RMS，guard 还要求预测的任务段及全段电流、轴矩的采样峰值及 RMS 分别不超过同一前置输入下的回零案。可接受集合始终含回零。实测代价仅在分支选择锁定后读仿真未来，另对等时等待加回零核算越界。普通 10 拍任务无前置探测，两段相同。代价、错选、最差 5% 与个体退步分开。采样峰值不代表帧间峰值。未执行反馈外环。

## 复算和失败处理

从仓库根在 D57 导出独立 RUN，沿用 P1P 的 Python 3.11 以上、NumPy、SciPy、PyTorch CUDA、g++ 和 nvcc。先用 python -B tools/r36/p1r.py status，检查 RUN/p1r/state、logs 和已存在的 tmux。空 RUN 在已配置环境中使用 python -Bu tools/r36/p1r.py all。主训练子程序每轮断点，按模型权重和数据摘要继续，不设完成时间。已经签收的实验用 verify 从预测复算，report 生成表格。

本次实际按阶段 tmux 执行。p1r_data.py、p1r_fit.py 的 base 和 bend、p1r_world.py、p1r_filter.py 后进行 smoke 及 p1r_queue.py。p1r_score.py 随权重签收运行，p1r_evidence.py 仅在 A 已定义后回顾等效惯量。p1r_online.py、p1r_probe.py、p1r_verify.py、p1r_report.py 分别使用其依赖的已签收对象。脚本均在 tools/r36/ 下，以 python -Bu 运行。

首次主队列的统一登记错误引用了未定义的路径常量，导致第一份评分的汇总回执失败，权重生成本身及其逐项记录不依赖此常量。修复后的评分重算首个 GRU 预报，摘要完全一致。旧调度进程内存中仍保留原定义，因而另接 as-p1rrecover，待其退出后使用 p1r_queue.py finalize 逐项核验 17 份退出码、训练输入、先导和权重，不调用训练。实际接续核对 as-p1rscore2、as-p1rlive2、as-p1rprobe、as-p1raudit2、as-p1rreport2。失败日志必须保留，不用旧非零回执直接判定重训。

## P1R4 补充入口

独立运行 full 在 all 结束后追加静置中换载，先执行 p1r_opportunity.py，再执行 p1r_value.py 和 p1r_value_verify.py。实际分阶段 tmux 名为 as-p1ropp、as-p1rvalue、as-p1rsecondary。其 16 拍加 10 拍的任务与四拍加十拍的原 A 机会不同，不能拼接。p1r_first.py 读取前六份主预测形成同一批 38 项，主表结束后逐项核对。

## P1R5 数值与补充入口

以本节更正先前的阶段名。首次 TF32 评分的分段对账失败后，所有正式推理禁用 TF32，重新计算原始网络，保留权重与校验标准。查看 as-p1rscore3、as-p1rlive3、as-p1rfirst2、as-p1raudit3、as-p1rreport3、as-p1rsecondary2、as-p1rplots2。支持度补充以 as-p1rgtrain、as-p1rgtestset2、as-p1rgscore2 和 as-p1rgcheck 的回执为准。人工分阶段执行时，在 support 子目录建立 tmp 供编译，统一入口自动建立。

python -Bu tools/r36/p1r.py support 可对完成前置输入和原主权重的 RUN 执行独立支持度复核。完整 full 按依赖运行主组、附加机会、向量检查和支持度对照。单独复算可用 verify、value_verify、support_verify 或 plot。p1r_online.Online 构造时传入 p1r_simd.libraries() 的返回值作为 libs 参数，可在支持 AVX-512 的单机计算同一设备的八个分支。实际记录按分阶段顺序执行，未为验证完整入口重新训练。

## P1R6 信息与代价

[原幅度上限、弱探测](p1r_decision.md)和[交叉控制](p1r_cross.md)均为离线预报后读取的配对分支。主组有四拍信息期，追加两批为 16 拍。复算在 value 之后依次运行 p1r_oracle.py、p1r_weakdata.py、p1r_weak.py、p1r_decision.py、p1r_cross.py。full 包含该顺序，交叉实验复用决策档案而不训练。主 A 的七种探测条件另见[全量记录](p1r_probe.json)。不把模拟查表写成真实控制。

## P1R7 已签收，从这里核对

先在已导出的受控环境下执行 python -B tools/r36/p1r.py status。主队列的训练和评分、主动对照与汇总均完成。旧调度器在汇总时再次遇到旧路径常量，as-p1rrecover 使用 finalize 从 17 份已完成权重重建总回执。直接复算无需再运行旧调度器。主组从预报重算 verify、value_verify、report 和 decision 已分别复核。p1r_consistency.py、p1r_margin.py 在结果之后执行，不改变原预报。后者只用验证根估计统一裕量，不能当作独立的风险校准。full 顺序已覆盖全部本批阶段。

附加六份权重的 8 组预报首次生成后，汇总中方法变量与文件名函数重名，首次修复在版本兼容检查中匹配到检查代码本身，后续发现字典解析式仍引用同名局部变量。修正评分器和旧回执检查后，核实训练函数字节与原版一致、所有训练输入及权重摘要均吻合。只重做评分，原 8 组预报字节未改变。有效回执为 as-p1rgscore5 和 as-p1rgcheck4。旧版权重源签名来自 91ade23，评分器保留针对该签名和原训练段摘要的显式读取。用 python -Bu tools/r36/p1r.py support_verify 复核，详细内容见[额外 36 项](p1r_support_table.md)。历史失败日志保留。

单独执行阶段时使用 tools/r36 下同名 Python 文件。P1R3、P1R4 的临时脚本名只用于追溯。新的空 RUN 用 python -Bu tools/r36/p1r.py full 在 tmux 中运行，若只核对当前结果无需重训。现有 all、full 整程未为测试入口重跑一次。使用系统 g++、nvcc、SciPy、Matplotlib、NumPy、PyTorch CUDA。图表由 p1r_plot.py 从已核验的结果生成。无实物、正式外检、P2 和实际控制任务。
