# AS-P11I　单轴计量回放与 PiPER-H 动力学仿真

**六轴同时预测时，加入相邻关节信息对动作差有帮助，跟踪收益仍未确定。** 在 32 个载荷留出仿真父上，邻接岭回归比逐轴岭回归少 0.1214 mrad 动作差误差。姿态留出时绝对轨迹误差反而多 0.3434 mrad。单轴合成重复试验也有反例，微小动作收益会被复位和读数波动淹没。本页属于[并行开发](p11_protocol.md)，留出组已供诊断。没有设备运动、独立实测参照或硬件 B/C/E 判决。

## L3　从接收日志到重复性

[42 个字段核对](../../results/p11_bench_channels.csv) · [报文回放](../../results/p11_bench_replay.csv) · [重复性和功效](../../results/p11_bench_repeat.csv)

只读枚举中，实验服务器没有可见的 CAN 网口、USB 串口、视频或专用 CAN 设备节点，开发电脑没有按名称匹配到指定适配器。只枚举到 4 个串口名，未打开。未取得设备标签、固件、SDK 配置证据或标定证书。设备连接、位置和增益模式、角度侧、转矩参照及实测带宽均未核实。本轮无使能、发帧、控制模式切换或设备授权入口。

[接收导入](../../tools/bench/replay.py)按[厂商 V3 手册第 32–33 页](https://www.cubemars.com/data/cms/202609/ak-series-motor-module-v3-driver-software-user-manual.pdf#page=32)核对，SHA-256 与[原核验记录](../../docs/11_AK60到货前核对.md)一致。扩展反馈帧按源通道保留，0x29 按协议高字节在前解有符号角度、ERPM、Iq 和板温、无符号原故障码。0x2A 需单独提供字节序，未核实则拒绝。未知角度侧不产生统一角和差分。相同数值不判同源包。没有采样时刻时只计算接收龄。状态、丢失和缓存溢出分别报告。

- 使用 `--rx` 输入被动 CSV，列为 `direction,extended,frame_type,frame_id,dlc,payload_hex,t_rx,t_available,buffer_overrun,clock_id`，方向 RX、扩展标志 1、类型 DATA。总线接收时刻和缓存计数缺测填 NA。另传 `--node` 匿名节点号与 `--cutoff` 主机单调钟秒。仅有已核实的换算和字节序才传 `--rad-per-deg`、`--order-2a`。可选 `--sync` 每行 `clock_id,sync_event,local_s,host_s,t_available`，每个不回绕的时钟段独立拟合。仿真设适配器同步残差上限 0.5 ms，摄像头 2 ms。两者在现场须重估。
- 合成 10 s 切点，按可用时刻截取，0x29 到达 10,000 帧、0x2A 1,000 帧。8 个无效输入全拒绝。触发 40 个，仿真漂移 73 ppm，拟合 73.072 ppm，最大残差 18.64 μs。改动切点后的记录和校时事件不影响输出。0x29 到达间隔 P99 为 1.171 ms。保留 1 次故障帧和缓存计数最大值 1，丢失和同源重复数未知。

[重复脚本](../../tools/bench/repeat.py)可读 `--records` 的无对象 NPZ，须另给 `--tolerance` 三项复位容差。块顺序跨日固定，日序和完整事件留受控存储。数组 `order` 和布尔 `complete` 维度为日 × 工况块 × 4 轮 × 3 槽。每轮恰含 0/1/2 各一次。附加末维后，`before` 为切点前位置 mrad、速度 rad/s、温度 °C，`q_mrad` 为每试次同坐标同步后 1–200 ms 轨迹。`ref_mrad` 为块 × 200。另需唯一的 `day_id`、`block_id`。设备、固件、时钟段和测点不可混装。脚本不会将实时读数补成独立负载角。

合成小批 4 日、2 负载条件，每日 96 次。扩大到 64 日、4 负载条件、2 方向、2 预载、3 计划各 4 次，每日 192 次。首三轮随机起始循环平衡，第四轮随机轮换。两种效应共用随机流，整块按切点前最大差 0.6 mrad、0.03 rad/s、0.8 °C 匹配。仿真 0.1 mrad 量化，日共享时钟偏差标准差 0.12 ms，单次抖动 0.05 ms。试次失败后保留记录，不另配对。每条件 12,288 次中止 55 次，1,024 块中复位匹配 885 块，另有 49 个已匹配块不完整。可用 836 块，前 32 日选固定方案，后 32 日有 422 个完整块。块内前两轮选方案，后两轮独立评分。后两轮的计划 0 轨迹差 RMS 为 A/A，计划 0 与 1 分别平均后的轨迹差 RMS 为 A/B。

| 合成条件 | A/A 中位 mrad | A/B 中位 mrad | 比值 | MDD mrad | MDD 处模拟功效 | 固定减选后 mrad，95% 日区间 |
|---|---:|---:|---:|---:|---:|---|
| 明显差异 | 0.1161 | 2.8137 | 0.0413 | 0.01243 | 81.26% | 2.15064 [2.11509, 2.18898] |
| 弱差异 | 0.1152 | 0.0824 | 1.3985 | 0.01740 | 81.59% | −0.00118 [−0.00737, 0.00466] |

两次 A 的跟踪 RMS 之差先按日平均。以 32 个独立模拟日的配对标准差乘 2.80 除以 √32 近似双侧 5%、80% 功效 MDD。整日同步重抽 10,000 次，中心化经验零分布绝对值 95 分位作临界值，平移 MDD 后计算拒绝率。小批只有 2 个评分日，功效估计不可推广。弱差异同时未达到 1/3 和 5 MDD 的演练阈值。另保留无一匹配、零响应差两个缺失分母测试，硬件 B 始终为 NA。合成测量模型只检验统计流程。

## L4　接口、版本及联合运动

[六轴接收与视频](../../tools/piper/replay.py) · [对时试算](../../results/p11_arm_replay.csv) · [PiPER-L 复核](../../results/p11_arm_L.csv)

- `--record` 读取离线目录，`meta.json` 要求 `model` 为 PiPER-H、`order` 为 joint1 至 joint6 顺序列表、`units` 为 rad、`host_clock` 为 monotonic，提供实际 `sdk,firmware,config_id,reference_side,load_id,mode,documented_modes`。位置或可设增益须与该版本能力清单对应。该检查只验证声明一致，不能证明底层固件已知。`feedback.csv` 含 `joint,config_id,kind,t_available,source_seq,q_rad`，只接受 q_feedback，序号未知填 NA，回绕另分段。按主机 `--cutoff` 和 `--max-age` 秒取每轴已到且有效的最后包。过龄轴掩掉。
- 可选 `frames.csv` 含 `clock_id,frame_id,pts_s,t_available`，`sync.csv` 格式同上。合成 1,260 个单轴到达包，60 个可核同源重复。1,000 次取样中 999 次六轴齐，首次仍缺包。1 s 切点前可用 59/64 个模拟视频帧、24 个触发，最大残差 0.796 ms。8/8 个错误用例被拒，含 L/H 混装、关节乱序、未证模式、缺固件、重复冲突、序号倒退、时钟异常和视频域错配。无实物录像对时结论。
- [PiPER-L 与辅助记录](p09_piper.md)重新取得 5 份固定版本上游快照，原始 SHA-256、ZIP CRC 全通过。A/B/C 复算 6 个有向组合，各 116 个名义评估窗，4 种历史方法与 3 种事后录制目标方法。42 行分数、12 行重叠与 P09 逐字节相同。审计表的 5 个奇异值比最大相差 1.06×10⁻¹⁹。D 和 Z 仅核验。三份记录没有独立反事实真值。

### H 型自由空间模型

[生成器](../../tools/p11_arm_sim.py) · [几何核验](../../results/p11_arm_geometry.csv) · [逐父摘要](../../results/p11_arm_parents.csv)

直接校验 AgileX 固定版本 [H 本体](https://github.com/agilexrobotics/agx_arm_urdf/blob/680fa925cd00db7e2628563d2edc5540963045de/piper_h/urdf/piper_h_description.urdf)和[夹爪](https://github.com/agilexrobotics/agx_arm_urdf/blob/680fa925cd00db7e2628563d2edc5540963045de/piper_h/urdf/piper_h_with_gripper_description.xacro)。两文件 SHA-256 分别为 `e4a25bf410c2ec9529abeeb11df7e2e95fccf6e52d3224bf318c6c5763a409a8` 和 `b8b6a18a99d0991c78164a6c587a59c22012354828107e1af1bdc42d684429ec`。只解析静态关节、质量和惯量，固定底座与闭合夹爪，移除视觉及碰撞项，不执行 Xacro。无接触。叠加 0、0.15、0.30 或 0.55 kg 合成球载荷。名义 TCP 为 link6 沿局部 z 偏移 142.5 mm。独立 URDF 旋转矩阵连乘对照 MuJoCo，4 × 32 姿态最大差 2.92×10⁻¹⁶ m 以内，含合成反射惯量的质量矩阵均正定。几何一致性仅对应指定模型。真机装配、驱动传动及负载待核。

合成位置 PID 用 1 ms 递推、1–4 ms 延迟队列、目标低通、积分反算、有限力矩、关节阻尼与摩擦、部分偏置力补偿。所有数值仅用于自由空间仿真。共 384 个波形父，各生成同随机机制的单轴、邻轴错相、全臂错相三段。600 ms 历史，反馈每 5 ms 一包，晚 2 ms 到达，叠加 0.1 mrad 标准差测量噪声和 0.1 mrad 分度。复制 MuJoCo 完整积分状态、滤波、积分、队列和随机流。每段保持同一目标，用 0、−30、−15、15、30、45、60 ms 乘参考导数作位置修正。7 案各 200 ms。1,152/1,152 段逐元素重放原案一致，命令延迟及第 110 ms 后扰动的生效前不变性均通过。8,064 条中 94 条曾限幅，联合留出占 89 条，保留全部响应。

### 同任务线性对照

[评分代码](../../tools/piper/score.py) · [三种运动分表](../../results/p11_arm_ridge_scores.csv) · [整父区间](../../results/p11_arm_ridge_paired.csv) · [逐段评分](../../results/p11_arm_ridge_trajectories.csv)

192 个训练父，余下同分布、载荷、姿态、频率、波形和联合留出各 32 父。各轴在 20–200 ms 每 20 ms 预测相对切点最后接收角的位移。输入为已收到角及差分、已发指令与角之差、计划从 0 起每 20 ms 的前缀，末点严格早于评分点。输出用绝对轨迹监督，不提供载荷、真实内部状态或延迟标签。仅训练折标准化，均方损失加 0.001 倍权重平方。比较保持、匀速、逐轴、邻轴、全连接和置乱邻接，各拓扑参数量不同。按十点六轴 RMS 选案，另报 200 个积分步的全程跟踪和计算 TCP 末点误差。动作差误差按六个非原案相对原案的差求 RMS。先取父内三种上下文均值，再按整父配对重抽 10,000 次。

| 开发留出 | 逐轴 → 相邻动作差误差 mrad | 相邻减逐轴全程跟踪 mrad，95% 区间 |
|---|---|---|
| 同分布 | 1.0280 → 0.9500 | +0.00079 [−0.00355, 0.00552] |
| 载荷 | 1.3283 → 1.2069 | −0.00684 [−0.01590, 0] |
| 姿态 | 0.8842 → 0.8899 | +0.00725 [0, 0.02175] |
| 频率 | 1.9689 → 1.7750 | −0.02240 [−0.06257, 0] |
| 波形 | 1.3618 → 1.2753 | +0.00311 [−0.02733, 0.03515] |
| 联合 | 3.9300 → 3.6433 | −0.04858 [−0.17900, 0.07104] |

全程跟踪差区间全部触及或跨过零。该结果检验六轴输入和同史动作分叉。尚未比较单轴预训练迁移、用户实际机械臂上的新模型、短标定或真实反馈控制。

## 复算

在仓库根目录使用 Python 3.12.3、NumPy 2.5.5、SciPy 1.18.1、MuJoCo 3.3.0。单轴和合成接口也在另一台主机复算，四张表逐字节相同。默认输出放在已忽略的 local 下。原始许可与时间权限沿用 [P09](p09_piper.md)。本轮 GitHub 连接器和加速通路部分请求失败，另从固定官方 URL 取得并传输校验。D/Z 首次请求超时或 TLS 断开，最初仅三份可评分文件就绪，五份合并复算缺文件失败，重取后全量核验。下面有网络时用 `--fetch`，已有相同文件可省略，子命令不进行硬件通信。

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B tools/p11_inputs.py joint
python -B tools/p11_inputs.py arm
python -B -m tools.bench.replay
python -B -m tools.bench.repeat
python -B tools/p09_external/piper_crosscheck.py --fetch --include-aux --data local/piper_L --out local/piper_L_recomputed
python -B -m tools.piper.replay --piper-l local/piper_L_recomputed
python -B -m tools.p11_arm_sim --fetch --parents 8
python -B -m tools.p11_arm_sim --parents 384 --jobs 2 --resume
python -B -m tools.piper.score
~~~

先完成 8 父再按同缓存扩展，训练和评分按完整 384 父运行。可在 tmux 中重复倒数两条命令恢复。缓存目录按父保留 NPZ、签名、完成摘要和心跳。版本、代码或结果摘要不一致须换独立的 `--cache` 后复算，生成器和评分器都要给同一路径。保留各次失败现场。个人信息、原始数据和第三方资产不上传。
