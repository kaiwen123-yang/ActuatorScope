# AS-008NB　NeuralActuator 发布模型、架构与任务覆盖

2026-12-16，北京时间。沿用 [AS-008NA 版本](omx.md)，本机补跑 8 组公开模型，覆盖 52 个模型与测试轨迹组合，共 41,704 次时间推进。**原版在执行过的轨迹上用逐步遥测推进，能复核作者的多项发布结果。尚无依据将这些分数当作未知未来电流条件下的自主预测能力。**

[权重和参数](../../results/release_assets.csv) · [逐轨验证](../../results/release_tasks.csv) · [整轨结果](../../results/release_summary.csv) · [工况分类](../../results/release_motor.csv) · [程序](../../tools/release_panel.py)

## 本机结果与发布值

参考 [官方 OMX 发布表](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/README.md#L371-L435)、[SO-101 与 Franka 发布表](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/README.md#L790-L855)。各轨先按时间算 MAE，再等权平均任务。最差关节取各关节跨任务均值的最大值，最差单格取任一任务、任一关节的最大值。OMX 按 J1–J4 角度和单指滑移分列，SO-101 的第六个角度包括钳口。F 为程序对三个外力分量取的绝对误差均值，单位 N。

| 发布配置 | 整轨条数 / 更新数 | 本机读数 | 作者发布口径 |
|---|---:|---|---|
| OMX 空载，无夹爪动作 | 8 / 9,928 | J1–J4 为 0.129、0.388、0.305、0.385° | 0.13、0.39、0.31、0.39° |
| OMX 空载，有夹爪动作 | 2 / 2,353 | 0.264、0.399、0.481、0.612°，单指 0.283 mm | 0.26、0.40、0.48、0.61°，0.28 mm |
| OMX 力传感 | 12 / 7,798 | 接触 6 项 F 在 0.444–0.565，均值 0.494。参考 6 项均值 0.00031 | 接触 0.44–0.57，均值 0.49。参考接近零 |
| OMX 关节 3 机械限制 | 4 / 5,062 | 逐步正确 5,062/5,062，ROC AUC 为 1 | 准确率 100%，ROC AUC 为 1 |
| OMX 抓放专用 | 5 / 3,850 | 角度单格 0.778–1.999°，F 0.00003–0.22466 | 0.78–2.00°，F 0.000–0.225 |
| SO-101 直接力矩，300–500 g | 6 / 4,070 | 最差关节 **1.558°**，最差单格 **2.452°**，F 0.221 | **1.52°、2.50°**，F 0.22 |
| SO-101 扩展数据 | 10 / 6,549 | 最差关节 1.095°，最差单格 1.979°，F 0.261 | 1.10°、1.98°，F 0.26 |
| Franka 离线提放 | 5 / 2,094 | F 0.41466，单格 0.33463–0.46657，z 轴 0.46514 | F 0.41，单格 0.34–0.47 |

SO-101 六项的角度未对齐，Franka 单格最小值按两位小数为 0.33，对照值为 0.34。单独复跑 SO-101 六项，CPU 输出 JSON 逐字节相同。此前留存的同版本 GPU 结果中，六项最差关节 1.51799°、最差单格 2.44876°。本次没有使用 GPU，不能从两份记录确定偏差原因。保留本次全部结果。论文不同于发布权重版本，本文只对照发布页。

## 如何解读分母和标签

- 8 组内共 52 个模型与轨迹组合，按测试 CSV 内容去重有 45 份。扩展 SO-101 复用六项数据，OMX 空载抓放与工况分类中的同一条空载记录也有重复。与 [AS-008NA](omx.md) 合看，覆盖固定发布树中 50/50 个测试 CSV 路径、49 份不同文件内容。OMX 抓放专用 5 项也属于上次的 9 项。重复使用轨迹不会增加硬件数或独立试验数。
- [OMX 评估程序](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/evaluate_actuator.py#L146-L158)和其他平台将外力缺失标记 −999 代入零。OMX 接触组 3,899 步均有完整三轴标签，参考组 3,899 步三轴都缺失。以 0.5 观察接触门，前者 3,889 步、后者 2 步达到该值。这只是按记录类型分组的输出诊断，不能当作逐帧接触检测准确率。无夹爪、带夹爪空载及机械限制配置的外力和门控损失权重均为零，逐轨保留输出诊断，汇总不评价其力精度。
- [SO-101 评估](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/evaluate_actuator_so101.py#L105-L158)给入记录的有符号负载、温度、电压等。六项和十项 z 轴有效标签为 2,976/4,070、3,960/6,549，x/y 均无标签。载荷标签来自已知重量，训练配置的缺失掩码不能代替评分程序的缺失处理。关节误差按 100、300、500 步及整轨复核。
- [Franka 配置](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/configs/franka_lift_hold.yaml)的 30 个验证路径全部复用训练路径。训练 200_007.csv 与测试 200_006.csv 具有同一 Git blob `699814736e609192b00311f6b319292ad35b5e3e`。保留五项主表，再剔除 200 g 复算四项 1,677 步，F 为 0.40237 N，z 轴为 0.49224 N。原始记录按行数裁掉前 30%、末 25%。[程序](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/evaluate_actuator_franka.py#L105-L157)把未来第 5 帧的实测位置乘 1.03 代替命令，末端按最后一帧截断，名义前视 80 ms。夹爪读取记录，外力仅 z 轴有载荷标签。该结果不支持在线控制或独立泛化结论。
- OMX 关节 3 机械限制有 2,113 个受限步和 2,949 个普通步。按 [官方对照脚本](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/eval_motor_condition_baselines.py#L304-L334)重跑，阈值、SVM、随机森林的准确率依次为 58.55%、59.87%、67.11%，ROC AUC 为 0.451、0.621、0.721。三者只使用 16 条训练轨迹提取的 601 个窗口，评价 4 条轨迹的 152 个窗口，每窗 64 帧、步距 32。神经法配置列出 32 条训练轨迹，按 5,062 次时间推进评分。训练数据量、输入和统计单位都不同，四条测试轨迹也无法证明普遍的故障诊断能力。

## 原版结构核对

[官方 TransformerActuator](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/models/transformer.py)使用 8 个历史向量和当前向量，输入映射宽度 192，可学习位置表 16 × 192。4 层编码器每层 334,080 个参数，包括 185,280 个门控注意力参数。每层 4 头、每头 48 维，前置归一化，前馈隐层 384 维、GELU，训练 dropout 为 0.1。每次调用只处理当前可用的 9 槽，全槽注意力后做末端归一化与均值池化。每层每头的注意力矩阵是 9 × 9。当前类不直接由传入的 ts 调整位置编码，因果性依赖逐步构造窗口。

三个容易混淆的量需要分开。注意力用查询产生的逐元素 sigmoid 门调制各维输出。接触门由外力分支产生一个 sigmoid 标量，与原三维力相乘。工况分支输出每个电机的独立分数。用于运动传播的是等效力矩头，瓶颈 96 维。官方发布网络的等效力矩不提供独立轴端转矩测量。

| 平台 | 输入维数 | 力矩与工况各自输出维数 | 完整单套参数 | 配置步长 / 积分子步数 |
|---|---:|---:|---:|---|
| OMX | 36 | 5 | 1,441,838 | 17 ms / 4 |
| SO-101 | 42 | 6 | 1,443,280 | 16.05 ms / 5 |
| Franka | 52 | 7 | 1,445,490 | 16 ms / 8 |

程序逐一加载 SHA-256 相符的 11 份[发布资产](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/releases)，用固定 9 槽数值输入实际调用原类，检查 85 个参数数组、形状、有限性、注意力及外力门乘积。表中只计 `params` 单套参数，未将 `ema_params` 或标准化统计重复计数。默认读取字段沿用上游评估。每个平台的模型分别训练，未验证一套权重跨硬件迁移。

**仍缺的配置。** 11 份中 10 份完成公开任务评估，包含 AS-008NA 的两份。剩余 `so101_weight_residual.pkl` 已通过文件与网络前向检查。[六项配置](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/configs/so101_weight.yaml)关闭残差且未给满量程负载对应的转矩系数。[评估器](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/evaluate_actuator_so101.py#L232-L291)缺省系数为零。权重包没有该标定值。[AS-008NR](so101_sensitivity.md) 后续实跑了默认错配和一个预设假设，未按测试值反选系数。原配置评分仍待确认。

## 本机复算

固定 [541a93a](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator) 的 data、三个 robot 目录、models、configs 和四份评估程序。611 个文件中包括 485 个数据路径。逐文件读出 Git blob 标识，按 AS-008NA 的清单算法计算 SHA-256，匹配 `5ba9231c0fa968d5d4ad336bc62ce5af90ab5cc8faeedb26aa78c43591d94ae8`。使用既有外部副本和同版评估文件，不修改源码、数据、环境及其他项目结果。环境沿用 [AS-008NA](omx.md)，另有 scikit-learn 1.7.2。仅运行 4 个 CPU 逻辑核，使用 JAX CPU 后端和原版 MJX。分类对照固定 NumPy 种子 882，官方随机森林固定 42。

在仓库根目录执行。NA 指向可信上游 NeuralActuator 目录，权重按原名置于其 checkpoints，分开存放可加 `--extras` 指向另一个权重目录。按本机可用 CPU 编号选择四个核。

```bash
export PYTHONNOUSERSITE=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
taskset -c 16-19 python -B tools/release_panel.py "$NA" --run
taskset -c 16-19 python -B tools/release_panel.py "$NA"
```

第一条运行外部评估，第二条只复查落盘结果及网络结构。原始记录、逐轨模拟输出和日志留在本机 `local/release_panel/` 或原有受控存储。程序从源 CSV 重新对齐位置和外力、用官方逐步输出复算可用窗口，检查共 336 个窗口与整轨组合，数值绝对容差 2e−5。汇总表使用整轨口径。跨硬件误差可能超过该同环境容差。`--write` 仅用于有意重建四张派生表。

首次核对统一查询 10 步时 SO-101 缺少 J1@10，改按各平台实际窗口复核。OMX 和 Franka 使用 10、100、200、300、400、500、600 步中不超过轨迹长度的窗口及整轨。隐藏显卡引起 CUDA 插件不可见告警，主程序断言 JAX 实际后端为 CPU。可选 Warp 和部分网格提示不改变本轮评分配置。

下一步对照应在相同历史权限和标签下评估单轴适配，分开报告完整原版和缩小网络，依次比较遥测回放、驱动反馈保持与可学习的自主驱动预测。
