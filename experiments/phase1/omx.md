# AS-008NA　NeuralActuator 官方负载基线复算

2026-12-15，北京时间。**本机在公开的 OpenManipulator-X（OMX）遥测上运行官方评估程序，九项全部完成。** 对照作者发布页，整轨四个转动关节与单指的五项 MAE 均在显示精度内一致。论文另有七个带载任务的分窗结果，本次没有复现那些数值。该实验检验了原方法的读取、推进和评分流程。尚需在同一套单轴数据上验证未来驱动信号未知时的预测能力。

[主基线协议](../../docs/08_主基线与三项研究假设.md) · [逐任务和实际时长](../../results/omx_tasks.csv) · [按任务等权汇总](../../results/omx_summary.csv) · [本机复核程序](../../tools/verify_omx.py)

## 读哪张表

[论文 v2 表 V](https://arxiv.org/html/2607.11734v2#S4.T5)中是 7 项带载任务，按起点后的 100、300、600 步分别汇总。[作者发布说明表 3](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/README.md#L405-L419)把 2 项空载参考也计入角度与夹爪的整轨均值。本次对相同的 9 条轨迹做两种汇总，按任务等权，不按记录长度加权。下列本机列均采用发布的 `omx_weight_all_ema.pkl` 和未经修改的 `weight_all.yaml`。

| 对象与指标 | 论文 v2 表 V | 发布说明表 3 | 本机官方程序 |
|---|---|---|---|
| 9 项整轨 J1 / J2 / J3 / J4 MAE，° | 未列此分母 | 0.41 / 0.49 / 0.59 / 0.63 | 0.40840 / 0.48780 / 0.58581 / 0.62687 |
| 9 项整轨单指 MAE，mm | 未列此分母 | 0.12 | 0.11801 |
| 7 项带载整轨三分量 MAE 范围，N | 未列此分母 | 0.005–0.231 | 0.00468–0.23068 |
| 7 项带载整轨 z 轴 MAE 均值，N | 未列此分母 | 0.310 | 0.30988 |
| 7 项带载前 100 / 300 / 600 步，F 的 MAE，N | 0.12 / 0.08 / 0.11 | 未列此分窗 | 0.03216 / 0.12027 / 0.09176 |

最后一行用论文 F 列与发布程序的 `Force` 对照。两者标签掩码、训练版本和模型选择是否完全一致，现有证据不足。同名任务的差异不能归为本项目方法改进。论文表 III 另有轨迹精度评估，与发布说明表 3 编号相似，须按任务和指标辨认。

## 输入、时间和标签

- [权重配置](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/configs/weight_all.yaml)有 72 个独立训练 CSV、9 个验证、9 个测试。`train_eval_datasets` 的 5 个路径都重复引用训练文件。将全部 train 字样计为 77 条独立训练轨迹会高估分母。本轮只核验前两折文件身份，推断只使用 9 个 test 文件。
- [官方 MJX 单步逻辑](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/evaluate_actuator.py#L276-L384)从首帧关节位置、单指位置、零速度和补零历史起步。每次将模拟位置、速度、夹爪及重算误差写回当前特征，继续读取记录中的目标、电流、电压与温度。模型用 8 帧历史加当前 36 维输入预测等效驱动力矩。MJX 每步积分 4 次，每次 4.25 ms，关闭接触求解。运动状态会自主推进，驱动遥测仍来自执行过的轨迹。故这张表无法回答从切点起只给未来指令能预测多准。
- [评分实现](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/evaluate_actuator.py#L637-L741)比较第 k+1 帧运动与第 k 帧外力。各窗口从第一个更新起累计，彼此重叠。角误差用度，夹爪用一个手指的滑移坐标，J6 重复 J5，汇总只保留一次。每条有 696–1,020 个有效更新，共 7,239 个，录制时长为 11.913–17.444 s。JSON 的 [AVERAGE.n_steps 固定为 1000](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/evaluate_actuator.py#L1114)，本表以各任务实际长度为准。`nominal_ms` 是配置步长乘更新数，`recorded_ms` 是对应 CSV 首尾时间戳之差。100 步名义时长为 1.7 s。
- [官方数据读取](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/evaluate_actuator.py#L145-L158)将缺失标记 −999 代入零。9 项共 7,239 步，x、y 轴均无有效标签，z 轴只有 3,914 步带标签。`xyz_N` 按替零后的三分量绝对误差平均，`z_N` 同样含替零帧。`z_tagged` 只计原 z 通道带标签帧数。7 项带载的前 100、300、600 步分别只有 300/700、993/2,100、3,027/4,200 帧带标签。不能将三分量均值当作实测三轴外力精度，更不能用它验证执行器轴端转矩。

## 文件名与实际参数分开核验

[官方加载函数](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/evaluate_actuator.py#L48-L67)默认取 `params`。配置给出 `ema_decay`，没有启用 `use_ema_params`。同一份带 EMA 后缀的文件中，`params` 与 `ema_params` 共有 85 个对应数组，其中 83 个数值不同。为区分读取路径，在默认复算后增加两组诊断，沿用同一组测试轨迹，不按分数切换主结果。

| CSV 标识 | 文件与字段 | J1 / J2 / J3 / J4，° | 单指，mm |
|---|---|---|---:|
| ema_file_default | omx_weight_all_ema.pkl，默认 params | 0.40840 / 0.48780 / 0.58581 / 0.62687 | 0.11801 |
| ema_field | 同文件，配置副本单独启用 use_ema_params，读取 ema_params | 0.40600 / 0.48196 / 0.59304 / 0.62338 | 0.11810 |
| raw_file_default | omx_weight_all.pkl，默认 params | 0.40844 / 0.49016 / 0.59303 / 0.60985 | 0.11866 |

文件名和字段选择都可以验证。发布时每个字段的训练履历未独立重建。[上游训练脚本](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/train_actuator_diffsim.py#L2233-L2267)还包含按测试表现保存最佳模型的逻辑，不能仅凭文件名推断本次权重的筛选方式。将这些任务用于复算，ActuatorScope 的 AS-010 另设独立冻结外检。

## 复算与审计

本机复用已有外部代码与数据，未修改旧工程或安装包。旧副本提交为 `3926da3d8631fbe7d7f42ac6f6d116608a001d03`。逐文件对照 [541a93a 发布树](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator)，评估脚本、配置、7 个网络文件、11 个机器人文件与 90 个 CSV 共 110/110 个 Git blob 逐一相符。两棵完整仓库树有差异，发布说明单独使用 541a93a 版。复核程序按相对路径排序，逐行以“路径、一个空格、Git blob SHA-1、LF”构造清单，其 SHA-256 为 `dc67f09e309cf52303b567aa3979475553e792c7e3a2223f4e9ba6928a9b57b4`。

两份[官方发布权重](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/releases)均为 11,567,807 字节。[镜像](https://huggingface.co/frankzydou/NeuralActuator/tree/cd58d48d465450ffb734ed8ba22e48266ccdb2f2)列有同名文件。按 GitHub 发布资产摘要校验。

| 文件 | SHA-256 |
|---|---|
| omx_weight_all_ema.pkl | `e77c3c0cd9df65038be0037719037a33e1715c37c5950a24bddb572f6db2c62b` |
| omx_weight_all.pkl | `851befafe0b33e330914eb6c1ad98a8bf26cab75778d7afc4a76ef2c725e12f3` |

环境为 Linux x86-64（WSL），Python 3.10.22、JAX 和 jaxlib 0.6.2、Flax 0.10.7、MuJoCo 和 mujoco-mjx 3.17.0、NumPy 2.2.6、pandas 2.3.3、PyYAML 6.0.4。使用 JAX CPU 后端和官方默认 MJX 路径。归一化检查点会被[单独的 --use_cpu 分支拒绝](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/evaluate_actuator.py#L1037-L1042)。本机未隔离用户包时 NumPy 1.26.4 引起 JAX 扩展 ABI 错误，设置 `PYTHONNOUSERSITE=1` 后使用既有环境。首次隐藏 GPU 产生 CUDA 插件初始化告警，复跑只指定 CPU 后端。可选 Warp 缺失及网格共面告警保留在本机运行日志。此次未运行 Warp 或接触评估。

在 ActuatorScope 根目录执行，`NA` 指向外部可信的 NeuralActuator 目录，权重默认放在其 checkpoints 子目录，也可用 `--ema` 和 `--raw` 指定保留原文件名的本机位置。

```bash
export PYTHONNOUSERSITE=1 JAX_PLATFORMS=cpu
python -B tools/verify_omx.py "$NA" --run
python -B tools/verify_omx.py "$NA"
```

第一条先核验输入，再调用外部评估程序。第二条复用本机 `local/omx/` 的日志、JSON 和逐轨输出。两条均从原 CSV 重建下一帧运动与当前外力标签，独立计算 MAE，按绝对容差 1e−6 对照官方结果与已发布的表格。跨硬件数值差异可能超过这一同环境复查容差。`--write` 可重新生成两张派生表。重复执行三种配置共两轮，3 × 9 × 8 = 216 条逐任务记录和 3 × 2 × 8 = 48 条汇总均通过核对。与本机先前同一默认协议的 GPU 记录相比，四关节各任务整轨 MAE 的最大绝对差为 0.000603°。重复执行和多窗口均未增加独立轨迹数。

下一项实验在单轴上区分遥测回放和未执行指令预测。先锁定相同历史、标签与动力学先验，再比较原帧数与等物理时长的适配。跨平台角度 MAE、外力 MAE 与单轴 200 ms 轨迹 RMSE 各自报告。
