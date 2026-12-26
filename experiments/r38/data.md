# 数据生成与机电核对

AS-R38A0 · D57 单轴仿真 · [协议](protocol.md) · [参考对象](../../tools/r38/plant38.py) · [先导记录](reference.json) · [清单](data.json)。

原 R37 的负载方程增加 −τext。正的外部力矩阻碍正向加速。阶跃切换保持两侧位置、速度、电流、驱动内部状态与三种摩擦记忆连续，惯量跳变是参数切换试验，没有模拟实际安装过程中产生的碰撞。其余物理方程不变。帧内用 0.25 ms 的网格积分与峰值，源时刻和帧末分开。空隙内无接触，电磁作用仍可能非零。

两个先导根各 64 父、两条臂。244 条无新增外力矩历史的轨迹、终态、帧内负担与 R37 完全相同，256 条拆分与一次性推进完全相同。对静止中分别施加 −0.1 和 +0.1 N·m，首拍负载角为 +1.3854、−1.3854 mrad。主步长减半的两个根上，未来八案负载角差 RMS 最大 0.00152 mrad，轴矩差 RMS 最大 0.000256 N·m。报告仅适用于这两组与这套假设，未进行实物校准。先导校验覆盖初标一致、不可提前分叉、同命令前缀、后段报文变更不改变此前参考和逐组证据。

## 执行

在具备原 R37 受控数据、原 R36 哈希锁定材料、PyTorch CUDA、SciPy、g++ 与 CUDA 工具链的 D57 工作环境进入仓库根，设置原 RUN 和 CODEX_HOOK=0。只允许合成开发。历史脚本需要 [config/r36.json](../../config/r36.json) 中的七份冻结资料，包含 [RESEARCH.R36B.md](../../RESEARCH.R36B.md)，禁止改写该快照。当前状态看[本轮入口](README.md)。

1. 首次构造图用 `python -B tools/r38/queue38.py plan data`，代码库已有冻结清单。先导单独复算命令依次为 `python -B tools/r38/plant38.py check`、`python -B tools/r38/plant38.py pilot pilot_shift`、`python -B tools/r38/prepare38.py pilot pilot_shift`。正式执行图已包含先导，已有回执后无需单独运行。
2. 在已经加载环境的 tmux 内用 `python -Bu tools/r38/queue38.py run data --slots 6`。106 个任务登记 262 个文件。每个数据块生成后只用公开接口做八路物理估计。最后对所有根和 R37 既有参考做初标指纹去重。无后台完成截止，单工作队列锁，按 CPU、显存、主存与磁盘余量限并行，低优先级执行。其他项目作业照常运行。每个进程的源码、输入回执、日志及输出摘要留在 RUN 下的 r38。
3. `python -B tools/r38/queue38.py status data` 只读状态。`python -B tools/r38/queue38.py verify data` 检查清单、源码、产物、依赖时序。失败先看日志，按原因修正，确认没有活进程后原命令追加 `--retry`，保留历史回执。已成功任务的代码或内容变化会阻止盲目复用。不可根据 tmux 会话退出判断通过。
