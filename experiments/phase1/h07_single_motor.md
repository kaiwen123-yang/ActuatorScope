# AS-H07　只有一台 AK60 时的替代实验方案

**建议先用现有数据做运动响应预测，把新增硬件留给确实需要独立计量的结论。** 下面是简化方案。没有启动电机、购置设备或改变训练和封存安排。

## 先做一项主试验

固定同一批已发指令、可用反馈与预测时刻，在现有 AK60 上比较简单指令模型、带历史的低阶模型、GRU 与待测方法的未来 200 ms 角度和 Iq 误差。先完成扫频训练到多正弦评价，再反向做一次。把位置跟踪与 Iq 分开计分。给入未来参考时须证明切点前已知，不能用事后收到的命令或反馈。已有[跨波形对照](p24_wave.md)和[速度误差复查](p24_velocity.md)属于开发证据。

若只补一次实物采集，优先在原空载台架做两种后续指令的对照。用相同方式重复准备，记录每次切点前至少 240 ms 的位置、速度、Iq、已发指令和板温。预先选定两个已验证范围内的后续计划 A、B，每次只执行一个，第一小批做 A、B 各两遍，随机平衡先后顺序。先根据切点前的误差和状态决定能否配对，再看 200 ms 内的角度、速度和 Iq。分别计算同计划重复差和换计划差。若同计划波动已经盖过换计划差，先检查时序和测量。若明显可区分，再用不同日期、相位和指令组合做新的整组留出。四次只检验流程，不能建立统计结论。每次只有一个真实后续，只能比较可匹配条件下的平均效果。

## 公开数据分工

|问题|能直接复用的记录|能检验什么|
|---|---|---|
|换负载|[ETH PACE](https://doi.org/10.3929/ethz-c-000783505) 的[单驱动设计](https://arxiv.org/html/2509.06342v2#S3.SS2.SSS1)。P11 读取到 15 条轨迹，五种负载配置各三档增益|主补充。按负载整组留出，另测增益留出。最高负载只有 3 条，P11 已查看。不同固件不能逐条配回这 15 条记录。|
|双侧角度和关节转矩|[Neural Actuation Dataset 的 Franka 子集](https://huggingface.co/datasets/frankzydou/NAD/blob/main/README.md)，P11 已使用 200 至 600 g 五档各 6 条。另有 [KR300](https://tulaut.github.io/ds_IndustrialRobot) 原始双侧角数据|Franka 区分指令 tau_d、连杆侧传感器 tau 和估计外力矩 tau_ext。做新扭矩目标时另锁任务，防止当时测量泄漏。KR300 仅前三轴有次级编码器。不能给 AK60 生成转矩标签。|
|温度或冷启动|[NIST UR5](https://www.nist.gov/el/intelligent-systems-division-73500/degradation-measurement-robot-arm-position-accuracy)，P11 读取 18 份，在 4.5 lb 内有冷启动组。下述 DaRUS 另有连续热过程|可检验其他设备上的冷启动、热状态与摩擦变化。不能替代本机跨天或温升试验。|

这些平台分开拆分、训练与报告。复用方法和信息条件时，历史预测、给入计划的预测、跨平台零样本迁移和实机换动作效应分别命名。P11 的已查看拆分只作开发比较，未验证同型号 AK60 的加载能力。P11 的 PACE 最高负载历史预测中，GRU 和普通 Transformer 的三种子均值分别为 59.49、67.18 mrad。保留 GRU 和简单模型对照。详见 [P11 数据清单、原始划分和局限](p11_public.md)。

## 新核实的公开温度记录

来源为 Christian Johannes Eugen Bauer、Markus Neher 等，2025，[Lubricant Temperature Observer for Gearboxes in Industrial Robots 复现实验数据](https://doi.org/10.18419/DARUS-5015)，DaRUS v1.0，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。使用 [identification 原始 CSV，381731](https://darus.uni-stuttgart.de/api/access/datafile/381731?format=original) 一条，未下载验证折。[论文装置说明](https://arxiv.org/html/2610.23881v1)为工业减速器台架。原始文件 26,914,578 字节，MD5 为 554e8ac5b301a6521844bb8407cfb31b，六列、443,670 行，时间间隔 2.5 ms。由原始记录计算以下描述性中位数，每窗 24,000 行，左闭右开。

|时间 s|润滑剂 °C|机壳 °C|环境 °C|速度 rad/s|摩擦转矩字段 N·m|
|---|---:|---:|---:|---:|---:|
|60–120|24.75|19.13|19.56|1.57065|6.2854|
|520–580|38.90|28.99|19.90|1.57116|4.2113|
|1030–1090|49.10|38.55|20.98|1.57123|2.8992|

一条轨迹内温度与时间共同变化。三个窗口不是三个独立试验，也不能把摩擦字段当成动态输出轴矩。数据缺少本研究使用的逐时位置目标和位置响应，不纳入 200 ms 角度主表。

## 复查方法

从干净仓库根目录运行，需 Python 和 NumPy。只复查已发布表格用前两条。第三条传入上面的原始 CSV，脚本核实 SHA-256、字段、形状和时戳再计算，不使用平台转换的 TAB 文件。

~~~sh
python -B tools/p11_public.py
python -B -m tools.bench.h07_public --panels-only
python -B -m tools.bench.h07_public --source "$CSV"
~~~
