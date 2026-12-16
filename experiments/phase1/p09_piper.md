# 新增复算 · 从 PiPER-L 公开历史文件验证命令条件预测

**换向时，给定后续目标的收益在不同日志间变化很大。** B 训练、C 核验时，23 个目标换向窗的六轴轨迹 RMSE 从 47.586 降至 13.549 mrad。C 训练、A 核验时，21 个换向窗从 50.790 降至 46.508 mrad。前者的两个文件重复了很相似的指令模式。后者同时改变了参考范围、记录质量、控制增益等因素。这个试算支持把「未来指令能否在切点预知」和「换控制条件后的迁移」分开测试。仅有三份记录，无法对架构优势、已限幅换向、真实执行时延或 PiPER-H 的效果作出推断。

### 找回的记录及核验

在 [DLS Lab 公开仓库](https://github.com/iit-DLSLab/sim2real-robot-identification) 检查到的 [main 快照](https://github.com/iit-DLSLab/sim2real-robot-identification/tree/253bf7ca53ca3519c20b58c27a8676a014441448/datasets) 没有机械臂数据，沿路径提交史找回下表五个文件。全部以 Git blob、SHA-256 和 ZIP CRC 校验，仅读取固定哈希的张量原始存储与序列化元数据，未执行第三方 pickle 或控制脚本。仓库根目录为 [BSD-3-Clause](https://github.com/iit-DLSLab/sim2real-robot-identification/blob/ec7760836b8e81a6e76f9a557728f448fea8ca5d/LICENSE)，未见单独数据授权。本次交付包含下载与复算代码及派生统计，原始数据留在上游。

| 文件代号及固定版本 | 行数 | 七维位置与速度同时逐点不变的相邻行对 | 数据内写入的前三轴 Kp | 用途 |
|---|---:|---:|---|---|
| [A · PiPER-L 72288db](https://github.com/iit-DLSLab/sim2real-robot-identification/blob/72288dbef3f13ad9d9be2931643ae5e6b344830e/datasets/piper_l/traj_0.pt) | 4704 | 739 | 0.625 / 1.25 / 1.25 | 跨文件压力测试。重复行可能含静止、量化或重复读回 |
| [B · PiPER-L ea7477b](https://github.com/iit-DLSLab/sim2real-robot-identification/blob/ea7477bf3fa25a826e155f267030178face5a5bd/datasets/piper_l/traj_0.pt) | 4697 | 16 | 75 / 75 / 75 | 与 C 的目标范围接近。同期配置前三轴写 150，说明不可用默认配置覆盖文件内增益 |
| [C · PiPER-L ec77608](https://github.com/iit-DLSLab/sim2real-robot-identification/blob/ec7760836b8e81a6e76f9a557728f448fea8ca5d/datasets/piper_l/trajectory_1.pt) | 4701 | 20 | 125 / 125 / 125 | 接口已变化，保留 B ↔ C 两向 |
| [D · PiPER-L 633890c](https://github.com/iit-DLSLab/sim2real-robot-identification/blob/633890c4f05cdbbe450f50bc238f3aebac105c66/datasets/piper_l/traj_0.pt) | 4702 | 301 | 10 / 10 / 10 | 同提交脚本的仿真开关为真，来源无法消歧，排除 |
| [Z · Unitree Z1](https://github.com/iit-DLSLab/sim2real-robot-identification/blob/ec7760836b8e81a6e76f9a557728f448fea8ca5d/datasets/z1/traj_0.pt) | 4700 | 375 | 80 / 120 / 120 | 平台不同，PD 反算最大差约 0.127，排除 |

A、B、C 同期采集脚本默认实机接口，关节轨迹呈量化，文件中未包含设备序列号、固件版本、实际运行开关或独立采集证明。统一称为「上游 PiPER-L 记录」。进一步检查发现三项限制。

1. [A/B 记录方法](https://github.com/iit-DLSLab/sim2real-robot-identification/blob/ea7477bf3fa25a826e155f267030178face5a5bd/run_collection_manipulator_ros2.py#L250-L281)把 N 行等距铺到 0 至 N/200 秒，[C 记录方法](https://github.com/iit-DLSLab/sim2real-robot-identification/blob/ec7760836b8e81a6e76f9a557728f448fea8ca5d/run_collection_manipulator_ros2.py#L341-L377)按行号除以 200。两种时间轴均由程序生成，40 个行间隔约定为 200 ms，真实时间偏差未知。脚本先记录状态及目标，再发布控制消息。严格历史定义为本行状态和待发目标都可见，未把本行状态当作本行命令的响应。
2. [力矩列生成](https://github.com/iit-DLSLab/sim2real-robot-identification/blob/ec7760836b8e81a6e76f9a557728f448fea8ca5d/run_collection_manipulator_ros2.py#L290-L312)采用 Kp(g−q)−Kd·v，[下发消息](https://github.com/iit-DLSLab/sim2real-robot-identification/blob/ec7760836b8e81a6e76f9a557728f448fea8ca5d/run_collection_manipulator_ros2.py#L486-L496)中的前馈力矩为零。A、B、C 文件内该列与重建值最大绝对差不超过 1.51×10⁻⁵。禁止把该列当作独立扭矩标签、摩擦真值、饱和状态，尤其禁止将未来该列当作预先已知的控制输入。
3. 每份记录都只有 50 个不同的六轴目标向量，中心化矩阵的第二奇异值与第一奇异值之比低于 4.2×10⁻⁸。六轴基本沿同一方向同步往复。B→C、C→B 两个方向的 116 个评估窗中，分别有 32、34 个九帧目标历史在训练切点精确出现，合并实际 q 检查时六个方向均无完全相同的历史。完全匹配数为零仍可能高度相似，六轴不可当六个独立实验。后续应错开各轴相位、速度和换向点，并将同一指令生成种子整组留出。

### 复算协议与结果

只取 J1–J6。每次整文件训练，另一整文件评估，切点从第 33 行起。训练隔 4 行取窗，每文件 1157 或 1158 个相互重叠的训练窗。评估隔 40 行取窗，每文件 116 窗。历史按 4 行抽取九点，跨度名义 160 ms。输出为相对切点的关节位移，评估未来 4、8、…、40 行，即名义 20 至 200 ms 共十点。表内为对文件所有评估窗、十个时刻和六轴共同取均方根，单位均为 mrad。每个方向单独报告，六个方向复用三个文件。

| 训练 → 评估 | 保持 | 匀速 | 严格差分 D | 严格加状态 S | 实录目标平移 | D + 实录目标 DG | S + 实录目标 SG | 换向窗数 | 换向 D → DG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B → C | 117.965 | 84.257 | 28.657 | 35.863 | 63.724 | 10.831 | 12.540 | 23 | 47.586 → 13.549 |
| C → B | 120.130 | 86.777 | 29.905 | 43.272 | 68.821 | 12.665 | 12.775 | 21 | 47.837 → 17.852 |
| A → B | 120.130 | 86.777 | 32.386 | 29.341 | 68.821 | 19.699 | 17.081 | 21 | 53.216 → 26.055 |
| B → A | 136.307 | 90.650 | 39.201 | 59.696 | 93.972 | 29.101 | 31.079 | 21 | 42.785 → 32.613 |
| A → C | 117.965 | 84.257 | 33.967 | 32.475 | 63.724 | 22.619 | 21.632 | 23 | 52.636 → 28.662 |
| C → A | 136.307 | 90.650 | 49.548 | 99.115 | 93.972 | 42.752 | 42.874 | 21 | 50.790 → 46.508 |

- D 每轴使用八次 Δq 和 Δg。S 加入当前姿态、跟踪偏差和九次速度读数。匀速根据最近 16 行间隔的位置割线外推。两类学习模型均按轴、按预测时间分别拟合岭回归，特征仅用训练文件标准化，均方损失加 0.001 倍权重平方和。不存在训练测试共用全局标准化，也没有搜索最优超参数。
- DG、SG 允许额外看到未来实录 g 的前缀。预测第 h 个 20 ms 点时只看至第 h−1 个 20 ms 点的目标，目标平移用这个点的目标减 gₜ。没有未来实际 q、v、电流、力矩或文件 ID。对三个评估文件的 348 个切点 × 10 个时间点按权限截断数据后重算全部输入，均与完整文件一致。该检查不能证明目标在实际部署时预先可得。在本任务，未来目标的可用性属于需要单独核验的控制接口条件。
- 「换向」是看完主表后追加的描述性子集，仅按未来 40 行间隔内 J1 指令同时存在正、负增量判定，未用于训练或选择切点。未核实电流或扭矩饱和。在 B→C，DG 在全轨迹上比 SG 低 1.710 mrad，换向窗中则为 13.549 对 13.425 mrad，差距很小。只能说特征效益依工况和评分口径变化。
- 这是单条已执行记录上的线性预测试验。切点历史与未来仅各观察一次，不存在同一物理状态的多指令实测真值。不能直接声称反事实差预测成立，也无法将匀速、D 或 DG 的数值与仓库中另一种采样率、轴数、任务和指令权限的绝对值按高低排名。

### 可重复执行

在本仓库根目录、可访问 GitHub Raw 的环境中运行。依赖 Python 3.10+ 和 NumPy。本次用 GitHub 接口取得版本固定的二进制文件，再以 Python 3.12.16、NumPy 2.3.5 离线复算两次，分数表及重复检查表逐字节相同。脚本自带的网络下载路径供异机使用，本次未实测该路径。表中源文件 URL 和 SHA-256 均写入审计结果。

```bash
OPENBLAS_NUM_THREADS=1 python3 -B tools/p09_external/piper_crosscheck.py --fetch --include-aux --data ./local/piper --out ./local/recomputed
```

已有对应原始文件时按脚本 SOURCES 中的本地名放在 local/piper，省略 --fetch 即可。省略 --include-aux 会跳过 D 和 Z，不改变分数。审计表含原始字节 SHA-256、行数、Kp/Kd、重复、证据缺口及地址。分数表列出 42 组轨迹、末点、换向、其余窗和窗误差 P95。文件名分别为 piper_audit.csv、piper_overlap.csv 和 piper_scores.csv。

[程序](../../tools/p09_external/piper_crosscheck.py) · [来源和字段](../../results/p09_external/piper_audit.csv) · [历史重叠](../../results/p09_external/piper_overlap.csv) · [逐项成绩](../../results/p09_external/piper_scores.csv)
