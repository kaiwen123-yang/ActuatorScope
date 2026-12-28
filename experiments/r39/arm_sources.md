# 哪些公开机械臂数据能回答当前控制问题

AS-R39B15 · 2026-12-28 · [本轮实测分析](arm_stop_results.md) · [项目早期数据索引](../../docs/15_机械臂数据.md)

优先要能记录真实输入、反馈、方向和时钟的多关节数据。要证明控制收益，还需要相同任务条件下改变指令或反馈律的实测。传感器位置、力矩标尺与载荷标签分别审查。以下不把静态校准、动态辨识、独立测力和闭环试验混为一组样本。

## 已读到文件并复算

|来源与范围|可用证据|本轮用途与缺口|
|---|---|---|
|[NIST UR5](https://www.nist.gov/el/intelligent-systems-division-73500/degradation-measurement-robot-arm-position-accuracy) 125 Hz，18 份控制器记录|1.6 lb 与 4.5 lb 两种载荷，半速、全速、部分冷启动，有目标和实测关节角|用六个完整工况验证停靠。独立偏差工作簿本次访问返回 403，未与原始关节时钟配对。数据来源顺序见 [P11](../phase1/p11_public.md)|
|[NAD Franka](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/main/NeuralActuator/docs/dataset.md) 7 轴举升，5 种载荷|关节角、电机侧角、关节矩、质量标签。只读取原 train 30 条|分阶段检验可辨性。不是随意变化控制指令的输入真值。重量换算的力不能当独立力传感器|
|[UR5 与 Barrett WAM 激光数据](https://github.com/pauljac7700/serial_robots_datasets) 已核网格和列说明|真实的三维位置误差，目标末端坐标和机器人关节目标|新增读取网格 1,000 与 216 行。独立位置标尺，无连续指令、采样时刻和姿态真值。每个网格的目标位置按 0.001 mm 取整后仍各自唯一。不能反推同一位置的动态滞回|
|[NAD OMX](https://huggingface.co/datasets/frankzydou/NAD) 的独立施力与对应无接触参考|项目 [B6](real_evidence.md) 已读 48 对开发、另 6 对验证|用于接触方向、进入退出和误报。无接触参考没有独立的零力标签。该部分没有本次重训|
|[KUKA KR300](https://tulaut.github.io/ds_IndustrialRobot) 与[原始数据](https://fdm-fallback.uni-kl.de/TUK/FB/MV/WSKL/0001/)|项目 P11 已取 12 份 4 ms 原始 MAT，前三轴有次级编码器|可按 PACE 双观测口径查负载角和电机角，不用由电流换算的量给独立轴矩签收。不是本次新增分母|

### 新增激光标尺

[逐设备统计与文件 SHA-256](arm_laser.csv)。作者在 [README](https://github.com/pauljac7700/serial_robots_datasets/blob/cbfbcb35c0257297bb479ff371fc110b95f3ef3e/README.md) 说明网格用于校准/开发，随机姿态为独立测试。本次只下载并核对固定版本的两个网格，在受控目录分别命名 UR5.csv、WAM.csv。保留原作者资料与许可入口，仅公布统计。使用三轴误差向量的欧氏长度，单位 mm。

|网格|样本数|平均|中位数|P95|
|---|---:|---:|---:|---:|
|[UR5](https://github.com/pauljac7700/serial_robots_datasets/blob/cbfbcb35c0257297bb479ff371fc110b95f3ef3e/UR5/3D_UR5_uncalibrated_grid_cleaned.csv)|1,000|2.635|2.548|3.394|
|[Barrett WAM](https://github.com/pauljac7700/serial_robots_datasets/blob/cbfbcb35c0257297bb479ff371fc110b95f3ef3e/WAM/3D_WAM_uncalibrated_grid_cleaned.csv)|216|17.114|17.471|22.495|

这两个统计用于说明外部测点可以检验什么。不能与另一台 PiPER 的名义 TCP 误差作倍率比较，也不能把所有误差归给摩擦。几何标定应单独设置基准。

## 已核说明、还不能计入实测对照

- [Strathclyde KUKA KR5](https://pureportal.strath.ac.uk/en/datasets/dataset-for-pose-accuracy-and-repeatability-study-of-a-kuka-kr5-r/) 列出编码器、Leica、Vicon 的原始 XYZ 和坐标变换文件以及程序路径。DOI [10.15129/8b4f29a0-4985-4281-9677-8bf73991ab6f](https://doi.org/10.15129/8b4f29a0-4985-4281-9677-8bf73991ab6f)，说明为 CC BY 4.0。元数据已核对，数据门户本次返回 403，尚未验证时间同步或对应动作分配。这是优先核实的动态外部测量候选。
- [Franka 摩擦辨识资料](https://github.com/taraknezevic/franka-friction-identification-dataset) 有七轴的 315 个辨识条件、420 条参考轨迹、初始构型及对称和非对称摩擦参数。可用来设计跨姿态与方向的激励。文件说明中辨识轨迹为参考位置与速度，不能当成已测量的力矩和真实停靠运动。
- [Panda 负载惯性数据](https://data.mendeley.com/datasets/df4kfzrbrg/1) 列出载荷、运动类型、速度变化和接触条件，真实与仿真需要分开。发布说明不能替代命令与传感器时序核查。
- [MPI 不同控制来源的真实运动](https://github.com/rr-learning/transferable_dynamics_dataset)可检验控制律切换，设备为三自由度。用于输入分布变化试验，不替代六轴实测。

后续组合优先顺序为 PiPER-H 的命令与应用接口、NIST 的多工况运动、Franka 的质量与关节矩、KR300 的双编码器。独立末端位置与力需在同一任务和同一设备内对齐，跨库分别评分。
