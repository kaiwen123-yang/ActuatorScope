# NeuralActuator 与本项目四关节估力读出，同一批公开测力记录

AS-R39JX3 · [完整均值](jx_omx_summary.csv) · [逐方向](jx_omx_by_record.csv) · [种子](jx_omx_trials.csv) · [差值及留一敏感性](jx_omx_pairs.csv) · [数据](jx_omx_data.json) · [发布权重](jx_omx_official.json) · [训练](jx_omx_fit.json) · [复核](jx_omx_result.json)

**同一台 OpenManipulator-X 的六条有标签验证记录上，官方默认权重的三维力向量 RMSE 为 1.08786 N，本项目四轴 linked 适配为 0.90400 N，六条均较低。只看力的大小，官方为 0.63681 N，linked 为 0.66924 N，官方更准。** 同信息 GRU 为 0.90250 N，与 linked 接近。不能把这批结果表述成六轴 ABC、网络结构或跨设备性能已经优于 NeuralActuator。

## 比较了哪一种官方能力

- [作者论文](https://arxiv.org/abs/2607.11734)、[固定版本](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator)、[官方发布权重](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/releases/tag/neuralactuator-weights-v1.0)。D57 运行作者未改动的 [infer_actuator.py](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/infer_actuator.py) 的 force_only 分支。使用 omx_force_sensor.pkl 和同版本 configs/force_sensor.yaml。使用当前实测报文估当前力，不用下一拍电流，不作动力学滚动，不用真实力作输入。旧项目的带载位置推进结果属于其他权重和分母。
- 与作者 [NAD 数据](https://huggingface.co/datasets/frankzydou/NAD) 固定版本逐文件核对。96 条训练，12 条验证，训练 48 条有测力、48 条未测力参照。验证六个正负方向各一条有标签和相应参考。记录均来自同一平台，方向名不代表基座系某一分量。沿用原验证折，曾用于本项目开发，有些公开权重也可能用过验证表现选型。未读取 test 或任何项目正式留出。
- 主口径为作者推断入口按文件从第 0 行到倒数第二行，历史初始填零，8 个已到行加当前行。36 个通道使用作者原始单位与顺序，两个读取路径逐值相同。六条有标签共 3634 个时刻，参考另 3634 行。缺测参考的 −999 只在自研训练中使用低权重零力先验，验证只报输出大小，不作为测量真值。
- 采用同一测力时刻、相同三分量和坐标系。向量误差为每条记录 $\sqrt{\sum_t\|\hat F_t-F_t\|^2/N}$，分量 MAE 为绝对分量误差之和除以 $3N$。先对每个种子单独计分，再按种子、记录等权。六条记录不等于 3634 个独立样本。本文与论文发表的测试协议不同。

## 结果

|读出|三维力 RMSE N|分量 MAE N|力大小 RMSE N|未测力空载输出 RMS N|
|---|---:|---:|---:|---:|
|NeuralActuator 原版默认|1.08786|0.49111|**0.63681**|0.00981|
|同一权重文件的 EMA|1.08502|0.48974|0.63832|0.00976|
|线性岭回归|1.15526|0.51211|0.72594|0.67339|
|仅原遥测 GRU|0.92324|0.41820|0.68736|0.00303|
|同物理输入 GRU，informed|0.90250|0.40754|0.66854|0.00391|
|仅从广义力矩做逆解，project|0.89217|0.40440|0.66820|0.00249|
|直接读出与逆解结合，linked|0.90400|0.40934|0.66924|0.00392|
|linked 去电压和温度|0.89367|0.40490|0.67461|0.05147|

|记录|计分时刻|官方默认 N|linked N|
|---|---:|---:|---:|
|X 正|470|1.16452|0.93196|
|X 负|502|1.07365|0.86537|
|Y 正|772|1.06320|0.86231|
|Y 负|719|1.19232|0.91705|
|Z 正|649|1.01252|0.94017|
|Z 负|522|1.02095|0.90716|

linked 的向量误差相对官方默认低 0.18386 N，约 16.9%。逐次去掉一条记录再按其余五条平均，降低量范围为 0.16558 至 0.20616 N。相对 informed 高 0.00151 N，仅两个方向更准。project 比 informed 平均低 0.01033 N，但仅两个方向改善，不能据此选定全局最佳。用 [R39 早期估力](omx.md)的共同 3538 个时刻，官方 1.09327 N，linked 0.90602 N。早期按施力轴互留的 1.4888 N 不可直接当作同训练信息下的差值。

## 低在哪里，哪些条件会使它消失

[误差分解与未见轴](jx_axis_summary.csv) · [未见轴逐条](jx_axis_records.csv) · [全部初始化](jx_axis_seeds.csv) · [训练分母](jx_axis_result.json) · [温度和电压](jx_na_summary.csv) · [逐方向交换](jx_na_directions.csv) · [入口复核](jx_na_result.json) · [EMA 记录](jx_ema.csv) · [EMA 复核](jx_ema_result.json)

用 $\|F-\hat F\|^2=(\|F\|-\|\hat F\|)^2+2(\|F\|\|\hat F\|-F^T\hat F)$，逐时刻核对恒等式。先算每个记录的均方再等权，不能直接对上表平均后的 RMSE 平方。官方的大小项为 0.40656 N²，方向相关项为 0.78151 N²。linked 分别为 0.45024、0.36874 N²。这项优势主要来自方向相关项，其中包含力幅值加权。需要审查是否靠已覆盖方向的重复模式预测。

**移除一个施力轴的训练资料。** 同时移除正负方向和对应参考。每折用 64 条训练，三个种子，合计另训 45 个网络，保留相同验证记录。linked 误差升至 2.71303 N，project 2.61313 N，informed 2.53954 N，仅原遥测 GRU 2.33004 N。未按此折重训官方模型，不能拿它的全方向结果宣布此协议输赢。说明当前的四轴投影和融合都依赖方向覆盖。

**通道压力测试。** 在接触和参考记录中交换同序号的温度，官方向量误差从 1.08786 到 2.4891 N，linked 从 0.90400 到 1.1361 N。去掉电压和温度的版本输出不变。此项人为改变输入分布，只说明敏感性，不证明真实温升因果或数据泄漏。官方命令行抽查三条、EMA 入口一条，预测与封装结果最大差均为 0。

## 复算与界限

[输入](../../tools/r39/jx_omx.py) · [数据入口](../../tools/r39/mx_jxomxdata.py) · [官方调用](../../tools/r39/mx_jxofficial.py) · [自研读出](../../tools/r39/mx_jxomxfit.py) · [修订入口](../../tools/r39/mx_jxomxfit2.py) · [评分](../../tools/r39/mx_jxomxscore.py) · [轴互留](../../tools/r39/mx_jxomxaxis.py) · [官方入口核对](../../tools/r39/mx_jxna_audit.py) · [EMA](../../tools/r39/mx_jxema.py)

自研适配用四个转动关节的名义平移雅可比，由已到位置计算。输入相同的两层 96 宽 GRU 可读原 36 项和 $J$ 与阻尼逆解系数。投影从四个网络力矩通道按 $(JJ^T+0.035^2 I)^{-1}J\hat\tau$ 得到基座力。linked 学习混合投影与三分量直接输出，保留接触门。各版本 137001 参数、记录等概率抽样、批 384、3200 次更新，种子 42201 至 42203。投影力矩监督来自同一测力的 $J^TF$。这是一项当前力单任务适配，未把六轴权重跨平台加载。官方模型为已发布的多任务模型，训练目标、次数与参数量并未对齐。

在 D57 受控输入中，按上述固定版本将作者目录放到 RUN/r39/jx/official，使用 GitHub 递归树中 NeuralActuator 目录下的文件路径、字节数、blob SHA 三列制表符清单 pin.tsv。配置和 9 个程序文件由校验入口确认。官方权重内容摘要见上方记录。依赖使用隔离 CPU JAX、Flax、MJX 与 pandas。原始 CSV 沿用 R38 受控路径。不向本仓库拷入权重或上游实现。

最初训练 jxomxfit 在保存常量特征的无穷尺度时被有限性检查阻断。新入口对常量明确写零并屏蔽，重新训练，训练及验证特征逐值相等，15 份网络参数与原输出最大差 0。旧失败保留。jxomxdata 1、jxofficial 1、jxomxfit2 21、jxomxscore 1、jxomxaxis 61、jxna_audit 1、jxema 1 全部通过，包装 0。

```bash
bash tools/r39/mx_tmux.sh jxomxdata --workers 1 --gpus 0
python -B tools/r39/dx_after.py start jxomxdata jxofficial 3 0
python -B tools/r39/dx_after.py start jxomxdata jxomxfit2 4 4
python -B tools/r39/dx_after.py start jxofficial,jxomxfit2 jxomxscore 1 0
python -B tools/r39/dx_after.py start jxomxscore jxomxaxis 4 4
python -B tools/r39/dx_after.py start jxomxscore jxna_audit 3 0
python -B tools/r39/dx_after.py start jxna_audit jxema 2 0
```
