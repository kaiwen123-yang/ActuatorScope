# P1P　怎样从头运行，怎样从回执接续

**AS-R36P1P3 · 2026-12-23 · D57 合成研究。** [计划](p1p_plan.md) · [模型与训练](p1p_train.md) · [自动入口](../../tools/r36/p1p.py) · [统计](../../tools/r36/p1p_score.py) · [配对复算](../../tools/r36/p1p_verify.py) · [连续推进](../../tools/r36/p1p_stream.py)

## 运行条件

仓库根和私有运行目录分开。使用 P1J–O 的 Python 3.11 以上环境、NumPy、SciPy、PyTorch CUDA、g++ 与 nvcc，运行前设置 RUN 为独立的受控可写路径。保留既有 config/r36.json 和七份受校验文档。终端先核对 tmux、活动进程和 RUN/p1p/state。执行 python -B tools/r36/p1p.py status 不触发训练。

对干净工作副本和全新 RUN，在项目环境已导出的 tmux 中运行下列入口。命令使用当前已配置的环境和工作目录。训练任务结束、失败或用户停止才退出，无完成时刻。禁止对已有运行的同一 RUN 重复启动。

~~~bash
python -Bu tools/r36/p1p.py all
~~~

已完成后可以用 verify 复核，report 从复核回执生成表格。previous 单独读取历史 P1O 受控权重，复算旧算法在 P1P 数据上的结果。它不参与调参，不是干净运行的必要条件。实际离线计算按以下依赖分阶段执行，没有为了测试 all 重复训练。

1. p1p_data.py 生成 CPU 教师。两路 p1p_fit.py base 和 bend 分别做双时段标定。p1p_pack.py 用其回执自动建立输入。只有实际分路 tmux 使用 follow 等待。分支名见下文。
2. p1p_train.py smoke 只验证训练输入。p1p_queue.py 执行 28 份训练。每四轮保存优化器与参数，轮内采样按种子与轮号重新构造。未完成的轮从前一个完整保存点续算。先验和代码签名不匹配时停止并保留旧数据。
3. p1p_score.py 在完整模型权重签收后逐个评分。训练进程不读评估输出。p1p_stream.py generate 先形成在线输入，然后 score 在三类主模型各三个种子齐备后单独评分。p1p_verify.py 使用另一种差分写法复核主指标、预压短长干预和校正下界。p1p_report.py 需要 audit.json，写出 tables.md 和修正分解。
4. 本轮阶段对应 tmux 的 as-p1ptrain、as-p1pscore、as-p1pstream、as-p1paudit、as-p1preport。逐个读 RUN/p1p/logs、state 下的 rc 与 JSON，不要从 tmux 是否仍存在推断成功。没有专用会话时先核对分阶段签名。旧作业不删除。

## 连续换载单列

独立 128 条、每条 288 拍。按 8 拍间隔从第 48 拍至 288 拍锁定 31 个切点。第一段历史辨识后，一条路径固定初始机理，另一条把这个状态复制给初始惯量与十个惯量候选，范围 0.0038–0.0195 kg·m²。每收到一个报文，候选先用已发命令推进，随后用新到报文计算稳健创新。代价按 0.84 遗忘，离开起始惯量加固定 0.2 代价。取当前代价最小者作为当拍共同物理状态，保留其他候选的运动状态供后续使用。各网络独立预测。

每次预测使用最近 48 帧。早期参考由最初 28 拍标定并一直向前推进，最近 20 拍留出报文和重演量对齐。物理、B、GRU 和普通 Transformer 分别使用同一固定或同一更新参考。每个切点供给相同的四个候选指令，在各自状态副本上推进。仅评分才读取换载时间。切换后第 1–8 拍、9–40 拍和 40 拍后分别在对象内平均，不能把每个切点当成独立设备。比较中的时间指预热后 CPU 单线程的单例完整更新及四案推演，含十一种惯量候选，初始化 CUDA 拟合和通信另计。该附加诊断不替代主组。

## 输出分层

- RUN/p1p/raw、base、bend、pack 是合成轨迹、两套拟合与匹配输入。models、resume、pred、scores 为受控权重、恢复点、逐对象预报及配对统计。公开仓库仅含方法与受控汇总。
- state/trained.json 是全体模型目录签收，scored.json 对应完整主评估，stream.json 对应持续运行，audit.json 对应独立算术复核，reported.json 对应最终表格。缺少任一结果时不能将目标量写成完成量。
- 复算命令所列 python 文件均在 tools/r36/，在仓库根通过 python -Bu 执行。硬件、P2 及外检均未授权。

## AS-R36P1P6 本批结束后的核验入口

[最终报告](p1p_review.md)记录完成与纠错。签收后的独立复核可以分别执行 python -Bu tools/r36/p1p.py verify 和 python -Bu tools/r36/p1p.py check-extra。两者已实际执行。full 还包括 p1p_refresh.py 和 p1p_supplement.py。实际执行采用分阶段 tmux，没有用全新 RUN 重训第二遍。补充评分对前缀检查固定相同的 32 行和 128 行布局。先前失败和修正后的两份启动回执均保留，核对时查看 as-p1pmscore2、as-p1pextra2 对应 rc 和 JSON。最终跑完后不依赖 tmux 仍存活。

## AS-R36P1P4 的独立补充

主组另用 p1p_primary.py 读取最先齐备的九个主模型在十组工况中的预报，用同一方案计算 21 项。p1p_plot.py 在主报告以后生成图。补充方案见[区间速度假设](p1p_moment.md)。主组 all 完成后，可单独运行 python -Bu tools/r36/p1p.py supplement。新 RUN 的 full 依次包含两批，旧权重回放仍需 previous。分阶段实际运行中，as-p1pmtrain 最多两路，as-p1pmscore 等待三种子和新根齐备。在 RUN/p1p/moment 中独立保存，不占用主训练的 28 份计数。无设备操作。

- p1p_clock.py prepare 和 score 仅诊断固定机理的时钟条件方差。两组静置在同一父内共用时钟，计算长静置下预压差，不能按四条独立抽样。含中途换载的根不作这个计算。
- p1p_switch.py 仅从前 28 拍拟合的两族各取一个起始解，假设在报文来源时间线上第 22、24 至 44 拍之一换载，后段有效惯量从 10 个固定值中选择。若全段历史稳健代价加 0.02 低于原十选一才使用新解。给每个兼容的时延分配推进到实际时刻，按权重求平均。所有工况使用同一规则，不暴露真实切换点。该后加的物理对照与主判分开。
